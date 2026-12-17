"""Counterfactual D415 handoff checks on recorded development rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from .episode import save_json
from .sensor import Cameras, shaft_profile, held_in_view


def check(cameras, folder):
    report = json.loads((folder/"report.json").read_text())
    states = np.load(folder/"states.npz")["qpos"]
    xy = report["registration_mm"][report["source"]]
    # Match a frame by its physics tick, even when approach duration varies.
    trace = json.loads((folder/"trace.json").read_text())
    ticks = np.array([r["step"] for r in trace])
    t = report["pick_start"] + 39*24
    start = cameras.frames(states[np.argmin(abs(ticks-t))])[1]
    t = report.get("pick_end",report["steps"])
    end = cameras.frames(states[np.argmin(abs(ticks-t))])[1]
    a,b = (shaft_profile(im,xy) for im in (start,end))
    return dict(folder=str(folder),held=bool(report.get("pick")),before=a,after=b,
                detected=held_in_view(a,b),freeze=held_in_view(a,a),
                blackout=held_in_view(a,shaft_profile(np.zeros_like(end),xy)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("folders",nargs="+",type=Path)
    args = p.parse_args()
    cameras = Cameras()
    try:
        results = [check(cameras,f) for f in args.folders]
    finally:
        cameras.close()
    save_json(args.out,results)
    for row in results:
        print(row)
    assert all(not r["freeze"] and not r["blackout"] and r["held"]==r["detected"] for r in results)
