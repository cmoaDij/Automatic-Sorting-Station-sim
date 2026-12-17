"""Measure the physical label normal after execution. No actor imports or actions."""
import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.reader import Reader


def unit(x):
    return x/np.linalg.norm(x)


def angle(a,b):
    return np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1.,1.)))


def pose(eye,q):
    eye.data.qpos[:] = q
    mj.mj_fwdKinematics(eye.model,eye.data)
    label = eye.data.geom(eye.tag.id).xpos
    tube = eye.data.body(eye.tag.bodyid[0])
    axis = tube.xmat.reshape(3,3)[:,2]
    delta = label-tube.xpos
    # The center of the curved print lies radially outward from the tube axis.
    normal = unit(delta-axis*(delta@axis))
    return normal,label.copy(),axis.copy()


def compare(eye,folder):
    r = json.loads((folder/"report.json").read_text())
    eye.install(r["angle_deg"])
    top,pos,axis = pose(eye,np.load(folder/"inspection.npy"))
    tilt = angle(axis,[0.,0.,1.])
    overhead = angle(top,eye.data.cam("Overhead").xpos-pos)
    wrist = angle(top,eye.data.cam("wrist").xpos-pos)
    with np.load(folder/"audit_states.npz") as d:
        q = d["qpos"]
    n,p,_ = pose(eye,q[0])
    ray = eye.data.cam("ReadingView").xpos-p
    err = angle(n,ray)
    final,p,_ = pose(eye,q[-1])
    row = dict(order=folder.name,tilt_deg=tilt,inspection_wrist_deg=wrist,inspection_top_deg=overhead,
               first_device_deg=err,accepted_deg=angle(final,eye.data.cam("ReadingView").xpos-p),
               first_read=r["scan"]["first"],heading_deg=r["scan"]["proposals"][0])
    if (folder/"states.npz").exists():
        trace = json.loads((folder/"trace.json").read_text())
        with np.load(folder/"states.npz") as d:
            states = d["qpos"]
        start = next(j for j,x in enumerate(trace) if x["step"]>=r["aligned_step"])
        aligned,before,_ = pose(eye,states[start])
        row.update(turn_during_approach_deg=angle(n,aligned),vertical_travel_mm=1000*(before[2]-p[2]))
    return row


def stats(a):
    return dict(min=min(a),median=np.median(a),max=max(a))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    with (args.suite/"orders.csv").open() as csvfile:
        folders = [args.suite/(s["source"]+"_"+s["destination"]) for s in csv.DictReader(csvfile)]
    eye = Reader("A0202")
    try:
        rows = [compare(eye,f) for f in folders]
    finally:
        eye.close()
    recorded = [x for x in rows if "turn_during_approach_deg" in x]
    result = dict(count=len(rows),recorded=len(recorded),tilt_deg=stats([r["tilt_deg"] for r in rows]),
                  first_device_deg=stats([r["first_device_deg"] for r in rows]),
                  accepted_deg=stats([r["accepted_deg"] for r in rows]),
                  back_to_wrist=sum(x["inspection_wrist_deg"]>90 for x in rows),
                  approach_change_deg=stats([r["turn_during_approach_deg"] for r in recorded]),
                  vertical_travel_mm=stats([r["vertical_travel_mm"] for r in recorded]))
    save_json(args.out,dict(summary=result,rows=rows))
    print(result)
