"""Uninterrupted V4 pick, camera-guided scanning, return and post-scan placement."""
import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from mj_station.station import Stop
from vial_stock_center_v1.station import central_order
from vial_stock_center_v4.station import Center

from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.evaluate import policy
from vial_ppo_stock_v1.reader import Reader,identity
from vial_ppo_stock_v1.scan_route import ScanEpisode
from vial_ppo_stock_v1.scan_setup import AtReader

from .policy import Search,InvalidView,N
from .place import travel_fraction
from .simulation import ScanViews,CodePort,TransferViews


def transaction(e,views,port,actor,expected,out):
    """Settle, predict from both images, then ask the device whether to finish."""
    trace,issued = [],[]
    e.result["scan"] = dict(samples=trace,success=False)
    search = Search(actor)
    states = []
    for i in range(N):
        elapsed = (e.s.ticks-e.result["reader_entry"])/e.s.hz
        if elapsed>=90.:
            raise Stop("reader_timeout")
        wrist,top = views.pair(e.s.data.qpos)
        for view,frame in (("wrist",wrist),("top",top)):
            if not cv2.imwrite(str(out/f"{view}_{i:02d}.png"),frame[:,:,::-1]):
                raise OSError(f"Cannot save {view} exposure")
        try:
            pose,target = search.observe(wrist,top)
        except InvalidView as exc:
            raise Stop(str(exc)) from exc
        # The actor has already returned. The supervisor gets only text or None.
        code = port.poll(e.s.data.qpos)
        states.append(e.s.data.qpos.copy())
        row = dict(step=e.s.ticks,elapsed_s=elapsed,observed_offset_deg=pose,
                   proposed_offset_deg=target,decoded=code)
        trace.append(row)
        if code is not None or target is None:
            np.savez_compressed(out/"audit_states.npz",qpos=states)
            if code is None:
                raise Stop("scan_no_decode")
            if code!=expected:
                raise Stop("wrong_payload")
            e.result["scan"].update(success=True,decoded=code,moves=i,elapsed_s=elapsed,
                                   step=e.s.ticks)
            return issued
        row["commanded_offset_deg"] = target
        issued.append(target)
        e.turn(target)


class ScanEvaluation(AtReader):
    def __init__(self,pick,place,scanner):
        self.env = ScanEpisode(Center())
        self.pick = policy("pick",pick,"cpu",42)
        self.after_scan = torch.jit.load(str(place),map_location="cpu").eval()
        self.actor = torch.jit.load(str(scanner),map_location="cpu").eval()
        self.device = "cpu"
        self.reader = None
        self.weights = {str(p):sha256(p.read_bytes()).hexdigest() for p in (pick,place,scanner)}

    def run_order(self,pair,angle,out,record=False,printed=None,scan_only=False):
        start = perf_counter()
        out.mkdir(parents=True)
        e = self.env
        code = identity(pair[0])
        if self.reader is None:
            self.reader = Reader(printed or code)
        else:
            self.reader.reprint(printed or code)
        eye = self.reader
        try:
            eye.install(angle)
            self.cameras = TransferViews(eye.model)
            try:
                self.approach_reader(pair,record)
                views = ScanViews(eye.model)
                try:
                    issued = transaction(e,views,CodePort(eye),self.actor,code,out)
                finally:
                    views.close()
                if not scan_only:
                    e.depart()
                    arc = travel_fraction(issued)
                    e.result["command_arc"] = arc
                    self.place = partial(self.after_scan,arc=torch.tensor([[arc]],dtype=torch.float32))
                    self.rollout("place")
                e.result["completed"] = True
            except Stop as exc:
                e.result.update(completed=False,failure=str(exc),sample=e.sample())
                if len(e.frames)>len(e.trace):
                    e.trace.append(e.sample())
            finally:
                self.cameras.close()
        finally:
            eye.close()
        if record:
            e.save(out)
        for task,rows in self.logs.items():
            if rows:
                np.savez_compressed(out/(task+".npz"),**{k:[r[k] for r in rows] for k in rows[0]})
        result = e.summary()
        result.update(angle_deg=angle,expected=code,printed=printed or code,actors=self.weights,
                      scan_only=scan_only,wall_s=perf_counter()-start)
        save_json(out/"report.json",result)
        stats = result.get("scan",{})
        print(pair,angle,result["phase"],result.get("failure","pass"),
              "code",stats.get("decoded"),"offsets",[s["observed_offset_deg"] for s in stats.get("samples",[])],
              "drift",round(result["max_grip_drift_mm"],4),"divider",result["divider_ticks"],
              "final",result.get("destination_xy_error_mm"),"wall",round(result["wall_s"],1),flush=True)
        return result


def arguments(p):
    p.add_argument("--tips",required=True,choices=["stock"])
    for name in ("pick","place","scanner","out"):
        p.add_argument("--"+name,type=Path,required=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--source",default="AF5")
    p.add_argument("--destination",default="BF6")
    p.add_argument("--angle",type=float,required=True)
    p.add_argument("--printed")
    p.add_argument("--record",action="store_true")
    p.add_argument("--scan-only",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    ev = ScanEvaluation(args.pick,args.place,args.scanner)
    row = ev.run_order(central_order(args.source,args.destination),args.angle,args.out,
                       args.record,args.printed,args.scan_only)
    raise SystemExit(int(not row["completed"]))
