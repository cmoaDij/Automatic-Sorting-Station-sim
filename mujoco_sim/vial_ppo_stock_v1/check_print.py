"""Compare every recorded camera pixel after changing both the source ID and print azimuth."""
import argparse
import json
from pathlib import Path
import resource

import numpy as np

from .reader import Reader
from .scan_evaluate import PrintedCameras


def compare(previous,folder):
    states = np.load(folder/"states.npz")["qpos"]
    prior,active = [json.loads((d/"report.json").read_text()) for d in (previous,folder)]
    assert prior["printed"]!=active["printed"]
    recycled = Reader(prior["printed"])
    fresh = Reader(active["printed"])
    try:
        recycled.install(prior["angle_deg"])
        recycled.frame(states[0])
        recycled.close()
        recycled.reprint(active["printed"])
        for eye in (recycled,fresh):
            eye.install(active["angle_deg"])
        a,b = PrintedCameras(recycled),PrintedCameras(fresh)
        try:
            for i,q in enumerate(states):
                original = (*b.frames(q),fresh.frame(q))
                reused = (*a.frames(q),recycled.frame(q))
                for name,x,y in zip(("wrist","D415","reader"),original,reused):
                    assert np.array_equal(x,y),(name,i)
        finally:
            a.close()
            b.close()
    finally:
        fresh.close()
        recycled.close()
    print(prior["printed"],active["printed"],len(states),"saved states",
          3*len(states),"identical frames",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,"MiB")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("previous",type=Path)
    p.add_argument("current",type=Path)
    args = p.parse_args()
    compare(args.previous,args.current)
