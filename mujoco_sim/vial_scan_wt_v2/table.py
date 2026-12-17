"""Collect wrist pixels and scalar device responses at physically reached stops."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import numpy as np

from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.reader import Reader,identity
from .simulation import ScanViews,CodePort
from .vision import OFFSETS,wrist_crop,overhead_crop


def measure(job):
    folder,output,i = job
    q = np.load(folder/"poses.npz")["qpos"][i]
    slot = json.loads((folder/"report.json").read_text())["source"]
    code = identity(slot)
    optics = Reader(code)
    port = CodePort(optics)
    views = ScanViews(optics.model)
    tick = perf_counter()
    try:
        samples,receipts = [],[]
        for az in range(-180,180):
            optics.install(az)
            if az==-180:
                rgb,top = views.pair(q)
                ref = overhead_crop(top)
            elif az==90:
                rgb,top = views.pair(q)
                assert np.array_equal(overhead_crop(top),ref)
            else:
                rgb = views.wrist(q)
            samples.append(wrist_crop(rgb))
            payload = port.poll(q)
            if payload is not None and payload!=code:
                raise RuntimeError(f"Conflicting payload {payload}")
            receipts.append(payload==code)
        if not any(receipts):
            raise RuntimeError(f"No visible code at {slot}, stop {OFFSETS[i]}")
    finally:
        views.close()
        optics.close()
    print(slot,OFFSETS[i],sum(receipts),round(perf_counter()-tick,2),flush=True)
    np.savez_compressed(output/f"{slot}_{i:02d}.npz",wrist=samples,top=ref,read=receipts)
    return dict(folder=str(folder),slot=slot,index=i,offset=OFFSETS[i],
                valid=sum(receipts),elapsed=perf_counter()-tick)


def collect(args):
    args.out.mkdir()
    jobs = [(folder,args.out,i) for folder in args.calibration for i in args.indices]
    t = perf_counter()
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows = pool.map(measure,jobs,chunksize=1)
    save_json(args.out/"samples.json",dict(rows=rows,wall_s=perf_counter()-t))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",required=True,choices=["stock"])
    p.add_argument("--workers",type=int,default=6)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--indices",type=int,nargs="+",default=range(len(OFFSETS)))
    p.add_argument("--calibration",type=Path,nargs="+",required=True)
    collect(p.parse_args())
