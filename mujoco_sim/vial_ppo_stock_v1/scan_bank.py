"""Generate the calibrated optical training table from real MuJoCo presentation poses."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .episode import save_json
from .reader import Reader,identity
from .scan_pixels import profile,read_rgb


def measure(item):
    folder,out,i = item
    start = perf_counter()
    states = np.load(folder/"optics.npz")
    q,a = states["qpos"][i],int(states["angles"][i])
    src = json.loads((folder/"record.json").read_text())["source"]
    code = identity(src)
    eye = Reader(code)
    detector = cv2.QRCodeDetector()
    descriptors,reads = [],[]
    try:
        for az in range(-180,180):
            # Change only print placement for each new optical example.
            eye.install(a+az)
            rgb = eye.frame(q)
            result = read_rgb(rgb,detector)
            descriptors.append(profile(rgb))
            reads.append(result["decoded"]==code)
            if result["decoded"] and not reads[-1]:
                raise ValueError(f"Unexpected optical decode {result}")
            if az in (-180,0,45) and i==0:
                if not cv2.imwrite(str(out/f"{src}_{az}.png"),rgb[:,:,::-1]):
                    raise OSError("Failed to save the reader example")
    finally:
        eye.close()
    record = dict(folder=str(folder),source=src,code=code,offset=a,valid=int(sum(reads)),
                  accepted_deg=np.flatnonzero(reads)-180,wall_s=perf_counter()-start)
    print(src,a,sum(reads),round(record["wall_s"],1),flush=True)
    return np.array(descriptors),np.array(reads),record


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=9)
    p.add_argument("poses",nargs="+",type=Path)
    args = p.parse_args()
    args.out.mkdir()
    angles = np.load(args.poses[0]/"optics.npz")["angles"]
    work = [(f,args.out,i) for f in args.poses for i in range(len(angles))]
    t0 = perf_counter()
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = pool.map(measure,work,chunksize=1)
    obs,success,logs = zip(*results)
    shape = (len(args.poses),len(angles),360)
    readings = np.stack(success).reshape(shape)
    assert all(z["valid"] for z in logs)
    np.savez_compressed(args.out/"bank.npz",command=angles,
        obs=np.stack(obs).reshape(*shape,-1),reads=readings)
    save_json(args.out/"bank.json",dict(poses=logs,shape=shape,wall_s=perf_counter()-t0))
    print(shape,round(perf_counter()-t0,1),"s")
