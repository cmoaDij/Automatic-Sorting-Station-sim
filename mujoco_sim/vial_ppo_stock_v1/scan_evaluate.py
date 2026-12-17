"""Continuous physical execution with an isolated RGB scanner and an independent identity check."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import mujoco as mj
import numpy as np
import torch

from mj_station.station import Stop
from vial_stock_center_v1.station import central_order
from vial_stock_center_v4.station import Center

from .episode import save_json
from .evaluate import policy
from .reader import Reader,identity
from .scan_pixels import read_rgb,profile
from .scan_policy import Search,HORIZON
from .scan_route import ScanEpisode
from .scan_setup import AtReader
from .sensor import Cameras


class PrintedCameras(Cameras):
    """All three sensors see the same mesh, orientation and ink during a scan trial."""
    def __init__(self,eye):
        self.model = eye.model
        self.data = mj.MjData(self.model)
        self.wrist = mj.Renderer(self.model,480,640,max_geom=3500)
        self.side = mj.Renderer(self.model,360,640,max_geom=3500)


def verify_code(decoded,expected):
    if decoded != expected:
        raise Stop("wrong_payload")


def scan(e,eye,actor,expected,out):
    trace = []
    e.result["scan"] = dict(samples=trace,success=False)
    detector = cv2.QRCodeDetector()
    policy = Search(actor)
    for i in range(HORIZON+1):
        rgb = eye.frame(e.s.data.qpos)
        result = read_rgb(rgb,detector)
        if not cv2.imwrite(str(out/f"reader_{i:02d}.png"),rgb[:,:,::-1]):
            raise OSError("Cannot save the reading frame")
        row = dict(step=e.s.ticks,elapsed_s=(e.s.ticks-e.result["reader_entry"])/e.s.hz,
                   relative_j6_deg=policy.issued[-1],j6_command_rad=e.plan.q[5],
                   j6_measured_rad=e.s.data.qpos[5],**result)
        trace.append(row)
        if row["elapsed_s"]>=90:
            raise Stop("reader_timeout")
        if result["decoded"]:
            verify_code(result["decoded"],expected)
            e.result["scan"].update(success=True,decoded=result["decoded"],moves=i,
                                    elapsed_s=row["elapsed_s"],step=e.s.ticks)
            return
        if i==HORIZON:
            raise Stop("scan_no_decode")
        rgb_features = profile(rgb)
        target = policy.choose(rgb_features)
        row.update(features=rgb_features,commanded_offset_deg=target)
        e.turn(target)


class ScanEvaluation(AtReader):
    def __init__(self,pick,place,scanner):
        self.env = ScanEpisode(Center())
        self.pick = policy("pick",pick,"cpu",42)
        self.place = policy("place",place,"cpu",42)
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
            self.cameras = PrintedCameras(eye)
            try:
                self.approach_reader(pair,record)
                scan(e,eye,self.actor,code,out)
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
