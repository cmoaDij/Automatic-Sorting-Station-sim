"""Prepare genuine loaded reader poses for training, without editing any live pose."""
import argparse
from pathlib import Path

import numpy as np
import torch

from vial_stock_center_v1.station import central_order
from vial_stock_center_v4.station import Center

from .episode import save_json
from .evaluate import Evaluation, policy
from .scan_route import ScanEpisode
from .sensor import Cameras

POSES = (0,-60,-126,64,128,210)


class AtReader(Evaluation):
    def __init__(self,pick,place=None,cameras=None):
        self.env = ScanEpisode(Center())
        self.pick = policy("pick",pick,"cpu",42)
        self.place = policy("place",place,"cpu",42) if place else None
        self.cameras = cameras if cameras is not None else Cameras()
        self.device = "cpu"

    def approach_reader(self,pair,record=False):
        e = self.env
        self.logs = {}
        e.begin(pair,record=record)
        e.approach(self.cameras.frames(e.s.data.qpos)[0])
        self.rollout("pick")
        self.confirm_lift()
        e.present()


def poses(pick,pair,out):
    v = AtReader(pick)
    out.mkdir()
    try:
        v.approach_reader(pair)
        e = v.env
        samples,frames = [],[]
        for angle in POSES:
            if angle:
                e.turn(angle)
            row = dict(offset_deg=angle,q=e.plan.q,sample=e.sample(),drift_mm=e.checks.max_drift*1e3)
            samples.append(row)
            frames.append(e.s.data.qpos.copy())
            print(angle,row["sample"]["step"],row["drift_mm"],flush=True)
        e.result.update(poses=samples)
        save_json(out/"record.json",e.summary())
        np.savez_compressed(out/"optics.npz",angles=POSES,qpos=frames)
    finally:
        v.close()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--pick",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("source")
    p.add_argument("destination")
    args=p.parse_args()
    torch.set_num_threads(1)
    poses(args.pick,central_order(args.source,args.destination),args.out)
