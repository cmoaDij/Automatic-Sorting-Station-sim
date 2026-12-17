"""Uninterrupted V4 pick, camera-guided scanning, return and post-scan placement."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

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

from .registered import plan
from .vision import InvalidView
from .top_route import inspect,deliver
from .simulation import ScanViews,CodePort,TransferViews


class InspectionEpisode(ScanEpisode):
    def position(self,phase,height,feed):
        # Leave the read plane at the same feed used for the loaded approach.
        super().position(phase,height,.04 if phase=="depart" else feed)


class Inspection(AtReader):
    def __init__(self,pick,scanner):
        self.env = InspectionEpisode(Center())
        self.pick = policy("pick",pick,"cpu",42)
        self.actor = torch.jit.load(str(scanner),map_location="cpu").eval()
        self.device = "cpu"

    def prefix(self,pair,views,port,expected,out,record,planner):
        e = self.env
        self.logs = {}
        e.begin(pair,record=record)
        e.approach(self.cameras.frames(e.s.data.qpos)[0])
        self.rollout("pick")
        self.confirm_lift()
        wrist,top = inspect(e,views,out)
        try:
            candidates = planner(self.actor,wrist,top)
        except InvalidView as exc:
            raise Stop(str(exc)) from exc
        # Compute the entire plan before moving to the device or polling for a code.
        states,trace = [],[]
        e.result["scan"] = dict(samples=trace,success=False,proposals=candidates)
        deliver(e,candidates[0])
        for i,cmd in enumerate(candidates):
            if i:
                e.turn(cmd)
            elapsed = (e.s.ticks-e.result["reader_entry"])/e.s.hz
            if elapsed>=90.:
                raise Stop("reader_timeout")
            code = port.poll(e.s.data.qpos)
            states.append(e.s.data.qpos.copy())
            trace.append(dict(step=e.s.ticks,elapsed_s=elapsed,relative_j6_deg=cmd,decoded=code))
            if code is not None:
                np.savez_compressed(out/"audit_states.npz",qpos=states)
                if code!=expected:
                    raise Stop("wrong_payload")
                e.result["scan"].update(success=True,decoded=code,moves=i,elapsed_s=elapsed,
                    step=e.s.ticks,first=i==0,inspection_to_read_s=(e.s.ticks-e.result["inspect_step"])/e.s.hz)
                return
        np.savez_compressed(out/"audit_states.npz",qpos=states)
        raise Stop("scan_no_decode")


class ScanEvaluation(Inspection):
    def __init__(self,pick,place,scanner):
        super().__init__(pick,scanner)
        self.place = torch.jit.load(str(place),map_location="cpu").eval()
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
                views = ScanViews(eye.model)
                try:
                    self.prefix(pair,views,CodePort(eye),code,out,record,plan)
                finally:
                    views.close()
                if not scan_only:
                    e.depart()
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
              "code",stats.get("decoded"),"offsets",[s["relative_j6_deg"] for s in stats.get("samples",[])],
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
