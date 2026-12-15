"""Run a single continuous order and retain the original checks."""
import argparse
from pathlib import Path
import numpy as np

from mj_station.run import save
from vial_task.transfer import STAGES
from vial_task.model import inputs
from .station import Center, StockTransfer, LID_DEG, central_order


def execute(job, src, dst, out, until="place", record=False):
    out.mkdir(parents=True)
    r = job.run(src,dst,until=until,record=record)
    r["inputs"] = inputs("stock")
    save(out/"report.json",r)
    save(out/"trace.json",job.trace)
    if job.frames:
        np.savez_compressed(out/"states.npz",qpos=job.frames,actions=job.actions)
    print(src,dst,r["phase"],r["steps"],r.get("failure","pass"),"hold",r["hold_ticks"],
          "drift",r.get("max_grip_drift_mm"),"side",r["divider_ticks"],"XY",r.get("destination_xy_error_mm"),
          "lids",r["lid_end_deg"],"seconds",round(r["episode_wall_s"],2),flush=True)
    return r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tips",choices=["stock"],default="stock")
    parser.add_argument("--source",default="A/F5")
    parser.add_argument("--destination",default="B/F6")
    parser.add_argument("--lid-deg",type=float,default=LID_DEG)
    parser.add_argument("--until",choices=STAGES,default="place")
    parser.add_argument("--record",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    try:
        src,dst = central_order(args.source,args.destination)
    except ValueError as e:
        parser.error(str(e))
    job = StockTransfer(Center(args.lid_deg))
    r = execute(job,src,dst,args.out,args.until,args.record)
    raise SystemExit(int(not r["success"]))


if __name__ == "__main__":
    main()
