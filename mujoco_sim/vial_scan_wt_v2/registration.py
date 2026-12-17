"""Measure the effects of a one-pixel top crop error at one development grasp."""
import argparse
from pathlib import Path

import numpy as np
import torch

from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.reader import Reader
from .bearing import MIN_DEG,proposals
from .simulation import ScanViews
from .train_bearing import DEV,optical


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    actor = torch.jit.load(str(args.scanner),map_location="cpu").eval()
    registered = torch.jit.load(str(args.registered),map_location="cpu").eval()
    read = optical(args.table)[2]
    with np.load(args.data/(DEV+".npz")) as data:
        a,b = data["wrist"],data["top"]
    q = np.load(args.pose)
    eye = Reader("A0905")
    try:
        views = ScanViews(eye.model)
        try:
            margins = []
            for deg in range(-180,180):
                eye.install(deg)
                w,t = views.pair(q)
                assert np.array_equal(a[deg+180],w[258:303,308:360])
                assert np.array_equal(b[deg+180],t[373:382,220:232])
                margins.append(t[358:393,210:242].copy())
        finally:
            views.close()
    finally:
        eye.close()
    extended = torch.from_numpy(np.stack(margins))
    wrist = torch.from_numpy(a)
    rows = []
    i = torch.arange(360)
    baseline = actor(wrist,torch.from_numpy(b)).argmax(1)
    moves = [(0,0),(-1,0),(1,0),(0,-1),(0,1),(-4,4),(4,-4),(-4,-4),(4,4)]
    for dx,dy in moves:
        context = extended[:,4+dy:31+dy,4+dx:28+dx]
        top = context[:,11:20,6:18]
        raw = actor(wrist,top).argmax(1)
        j = registered(wrist,context).argmax(1)
        first = read[i,j]
        seq = torch.tensor([proposals(v+MIN_DEG) for v in j.tolist()])-MIN_DEG
        within = read[i[:,None],seq].any(1)
        aligned = registered.patch(context)
        rows.append(dict(dx=dx,dy=dy,raw=int(read[i,raw].sum()),first=int(first.sum()),
                         planned=int(within.sum()),identical_prediction=int((j==baseline).sum()),
                         exact_patch=int((aligned==torch.from_numpy(b)).flatten(1).all(1).sum())))
    print(rows)
    save_json(args.out,dict(scope="AJ5 receipt table, 360 print angles, fixed simulated wrist",rows=rows))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("data","pose","scanner","registered","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--table",type=Path,nargs="+",required=True)
    run(p.parse_args())
