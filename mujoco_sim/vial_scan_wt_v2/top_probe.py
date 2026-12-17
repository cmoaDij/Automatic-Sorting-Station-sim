"""Physical controls with a fixed orientation. No policy credit."""
import argparse
from pathlib import Path

import numpy as np
import torch

from mj_station.station import Stop
from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.reader import Reader,identity
from vial_ppo_stock_v1.scan_setup import AtReader
from vial_stock_center_v1.station import central_order
from .simulation import ScanViews,TransferViews,CodePort
from .top_route import inspect,deliver


def run(args):
    args.out.mkdir()
    src,dst = central_order(args.source,args.destination)
    eye = Reader(identity(src))
    eye.install(args.angle)
    views = ScanViews(eye.model)
    v = AtReader(args.pick,args.place,TransferViews(eye.model))
    e = v.env
    try:
        v.logs = {}
        e.begin((src,dst),record=True)
        e.approach(v.cameras.frames(e.s.data.qpos)[0])
        v.rollout("pick")
        v.confirm_lift()
        inspect(e,views,args.out)
        print("inspected",e.checks.max_drift*1000,flush=True)
        deliver(e,args.fixed)
        np.save(args.out/"at_device.npy",e.s.data.qpos)
        code = CodePort(eye).poll(e.s.data.qpos)
        e.result.update(decoded=code,initial_deg=args.fixed,print_deg=args.angle)
        print("code",code,"drift",e.checks.max_drift*1000,flush=True)
        if code != identity(src):
            raise Stop("no_match")
        e.depart()
        print("arrived",e.checks.max_drift*1000,e.sample()["axis"],flush=True)
        v.rollout("place")
        e.result["completed"] = True
    except Stop as exc:
        e.result.update(completed=False,failure=str(exc),sample=e.sample())
        if len(e.frames)>len(e.trace):
            e.trace.append(e.sample())
        print(str(exc),flush=True)
    finally:
        v.close()
        views.close()
        eye.close()
    e.save(args.out)
    if v.logs.get("place"):
        rows = v.logs["place"]
        np.savez_compressed(args.out/"place.npz",**{k:[r[k] for r in rows] for k in rows[0]})
    save_json(args.out/"report.json",e.summary())
    print("support",e.result.get("unload_attempt"),"max drift",e.checks.max_drift*1000)
    return e.result["completed"]


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",required=True,choices=["stock"])
    for name in ("pick","place","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--source",default="AF5")
    p.add_argument("--destination",default="BF6")
    p.add_argument("--angle",type=float,required=True)
    p.add_argument("--fixed",type=float,required=True)
    torch.set_num_threads(1)
    raise SystemExit(int(not run(p.parse_args())))
