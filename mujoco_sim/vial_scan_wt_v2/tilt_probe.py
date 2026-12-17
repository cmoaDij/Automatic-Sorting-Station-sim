"""Single fresh loaded inspection under the fixed overhead camera."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from mj_station.station import Stop
from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.reader import Reader,identity
from vial_ppo_stock_v1.scan_route import ScanEpisode,CLEARANCE
from vial_ppo_stock_v1.scan_setup import AtReader
from vial_stock_center_v1.station import central_order
from vial_stock_center_v4.station import Center
from .simulation import ScanViews,TransferViews
from .top_route import go,target


def run(args):
    args.out.mkdir()
    src,dst = central_order(args.source,args.destination)
    reader = Reader(identity(src))
    reader.install(args.angle)
    views = ScanViews(reader.model)
    v = AtReader(args.pick,cameras=TransferViews(reader.model))
    v.env = e = ScanEpisode(Center())
    def shot(key):
        w,t = views.pair(e.s.data.qpos)
        for name,image in (("top",t),("wrist",w)):
            if not cv2.imwrite(str(args.out/f"{key}_{name}.png"),image[:,:,::-1]):
                raise OSError(f"Could not write {name}")
        print(key,"drift",round(e.checks.max_drift*1000,5),"axis",e.sample()["axis"].round(3),
              "loads",e.s.contacts.loads.round(3),flush=True)
    try:
        v.logs = {}
        e.begin((src,dst),record=True)
        e.approach(v.cameras.frames(e.s.data.qpos)[0])
        v.rollout("pick")
        v.confirm_lift()
        e.route = e.plan.travel()
        phase,cmd = next(e.route)
        e.drive(phase,cmd)
        e.wait("brake",16)
        e.position("present",CLEARANCE,.18)
        ready = e.plan.q.copy()
        shot("ready")
        goal = target(e.plan.arm,e.plan.tip,ready,np.array(args.xyz),args.pitch,args.yaw)
        print("Start and inspection joints",np.rad2deg(ready).round(2),np.rad2deg(goal).round(2),flush=True)
        e.neutral = ready
        if args.pre:
            e.turn(args.pre)
            shot("preturn")
            goal[5] += np.deg2rad(args.pre)
        vertical = e.plan.q.copy()
        go(e,goal,args.rate)
        e.neutral = goal
        shot("inspect")
        np.save(args.out/"reached.npy",e.s.data.qpos)
        for i,offset in enumerate(args.turns):
            e.turn(offset)
            shot(f"step{i}")
        go(e,vertical,args.rate)
        shot("vertical")
        e.neutral = ready
        if args.pre:
            e.turn(0.)
        shot("return")
        e.result["completed"] = True
    except Stop as exc:
        e.result.update(completed=False,failure=str(exc),sample=e.sample())
        print(str(exc),flush=True)
        shot("failure")
        if len(e.frames)>len(e.trace):
            e.trace.append(e.sample())
    finally:
        v.close()
        views.close()
        reader.close()
    e.save(args.out)
    save_json(args.out/"report.json",e.summary())
    return e.result["completed"]


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--pick",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--pitch",type=float,default=90.)
    p.add_argument("--xyz",nargs=3,type=float,default=[.52,-.12,1.26])
    p.add_argument("--rate",type=float,default=1.5)
    p.add_argument("--yaw",type=float,default=0.)
    p.add_argument("--source",default="AF5")
    p.add_argument("--destination",default="BF6")
    p.add_argument("--angle",type=float,default=0.)
    p.add_argument("--pre",type=float,default=0.)
    p.add_argument("--turns",nargs="*",type=float,default=[])
    torch.set_num_threads(1)
    raise SystemExit(int(not run(p.parse_args())))
