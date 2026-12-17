"""Build an inspection set from wrist and top views at physically reached poses."""
import argparse
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.reader import Reader,identity
from .simulation import ScanViews


def expose(item):
    folder,out = item
    code = identity(json.loads((folder/"report.json").read_text())["source"])
    pose = folder/"inspection.npy"
    qpos = np.load(pose)
    reader = Reader(code)
    try:
        views = ScanViews(reader.model)
        try:
            wr,top = [],[]
            for deg in range(-180,180):
                reader.install(deg)
                a,b = views.pair(qpos)
                wr.append(a[258:303,308:360].copy())
                top.append(b[373:382,220:232].copy())
        finally:
            views.close()
    finally:
        reader.close()
    w,t = np.stack(wr),np.stack(top)
    np.savez_compressed(out/(folder.name+".npz"),wrist=w,top=t)
    hidden = np.all(w==w[90],axis=(1,2,3))
    back = np.all(t==t[270],axis=(1,2,3))
    return dict(source=str(folder),code=code,pose_sha256=sha256(pose.read_bytes()).hexdigest(),
                identical_wrist=int(hidden.sum()),identical_top=int(back.sum()),
                both=int((hidden & back).sum()))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("folders",nargs="+",type=Path)
    args = p.parse_args()
    args.out.mkdir()
    with mp.get_context("fork").Pool(min(8,len(args.folders))) as pool:
        rows = pool.map(expose,[(f,args.out) for f in args.folders])
    save_json(args.out/"sources.json",rows)
    print(rows)
