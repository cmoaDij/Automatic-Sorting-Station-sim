"""Collect overhead RGB references at issued wrist stops after a real simulated lift."""
import argparse
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
import torch

from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.scan_setup import AtReader
from vial_stock_center_v1.station import central_order

from .vision import overhead_crop, OFFSETS


def collect(args):
    args.out.mkdir()
    arm = AtReader(args.pick)
    try:
        arm.approach_reader(central_order(args.source,args.destination))
        e = arm.env
        print("J6 neutral and limits in degrees",np.rad2deg(e.neutral[5]),
              np.rad2deg(e.plan.arm.limits[:,5]))
        bank,states = [],[]
        for a in OFFSETS:
            e.turn(a)
            camera = arm.cameras
            camera.data.qpos[:] = e.s.data.qpos
            mj.mj_fwdKinematics(camera.model,camera.data)
            camera.wrist.update_scene(camera.data,camera="Overhead")
            top = camera.wrist.render()
            if not cv2.imwrite(str(args.out/f"top_{a}.png"),top[:,:,::-1]):
                raise OSError("Cannot write the overhead reference")
            states.append(e.s.data.qpos.copy())
            bank.append(overhead_crop(top))
            print(a,e.s.ticks,round(e.checks.max_drift*1000,5),flush=True)
        np.savez_compressed(args.out/"top.npz",offsets=OFFSETS,templates=bank)
        np.savez_compressed(args.out/"poses.npz",offsets=OFFSETS,qpos=states)
        save_json(args.out/"report.json", e.summary())
    finally:
        arm.close()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",required=True,choices=["stock"])
    p.add_argument("--pick",required=True,type=Path)
    p.add_argument("--source",default="AF5")
    p.add_argument("--destination",default="BF6")
    p.add_argument("--out",required=True,type=Path)
    torch.set_num_threads(1)
    collect(p.parse_args())
