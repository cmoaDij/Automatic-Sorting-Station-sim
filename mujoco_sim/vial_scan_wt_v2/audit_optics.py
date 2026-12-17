"""Re-render recorded inspection and polling poses without running the policy."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np

from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.reader import Reader
from .simulation import ScanViews,CodePort


def check(paths):
    reader = None
    results = []
    for path in paths:
        r = json.loads((path/"report.json").read_text())
        if reader is None:
            reader = Reader(r["printed"])
        else:
            reader.reprint(r["printed"])
        try:
            reader.install(r["angle_deg"])
            views = ScanViews(reader.model)
            try:
                a,b = views.pair(np.load(path/"inspection.npy"))
                for tag,image in (("wrist",a),("top",b)):
                    original = cv2.imread(str(path/f"{tag}.png"))[:,:,::-1]
                    assert np.array_equal(original,image),(path,tag)
            finally:
                views.close()
            port = CodePort(reader)
            with np.load(path/"audit_states.npz") as ar:
                codes = [port.poll(q) for q in ar["qpos"]]
            assert codes==[s["decoded"] for s in r["scan"]["samples"]],path
            assert (codes[-1]==r["expected"])==r["scan"]["success"]
            results.append(dict(order=path.name,exact_rgb=True,receipts=codes))
        finally:
            reader.close()
    return results


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--orders",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=6)
    args = p.parse_args()
    n = min(args.workers,len(args.orders))
    with mp.get_context("fork").Pool(n) as pool:
        groups = pool.map(check,[args.orders[i::n] for i in range(n)])
    rows = sorted((r for g in groups for r in g),key=lambda r:r["order"])
    save_json(args.out,rows)
    print(len(rows),"orders, both images reproduced,",sum(len(r["receipts"]) for r in rows),"device polls")
