"""Bounded subsets of the bidirectional inner-grid transfer check."""
import argparse
import csv
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

from mj_station.run import save
from vial_stock_center_v1.sweep import orders
from .station import Center, Transfer


def trial(pair):
    r = job.run(*pair)
    if not r["success"]:
        save(root/("_".join(pair)+".json"),r)
    else:
        assert r["initial_supported"] == r["final_supported"] == 199
        assert r["source_empty"] and r["terminal"]["passed"]
        assert len(job.checks.terminal) == 20 and r["hold_ticks"] == 360
    row = {k:r.get(k) for k in ("source","destination","success","phase","failure","steps",
            "hold_ticks","lift_mm","divider_ticks","max_grip_drift_mm","neighbor_max_mm",
            "destination_xy_error_mm","source_empty","final_supported","episode_wall_s")}
    row.update(lid_a=r["lid_end_deg"][0],lid_b=r["lid_end_deg"][1],
               warnings=sum(r["warnings"]),terminal_samples=len(job.checks.terminal),
               min_pad_n=min(r["min_pad_n"]) if "min_pad_n" in r else None,
               split_entry=job.motion.finish_alignment)
    return row


def main():
    global job,root
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--workers",type=int,default=12)
    p.add_argument("--mixed",action="store_true",help="Use the 12 nonmatching inner-cell transfers")
    p.add_argument("--start",type=int,required=True)
    p.add_argument("--stop",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if not 0<=args.start<args.stop<=len(orders(args.mixed)) or args.workers<1:
        p.error("Specify a nonempty half-open subset and a positive worker count")
    root = args.out
    root.mkdir(parents=True)
    begin = perf_counter()
    pairs = orders(args.mixed)[args.start:args.stop]
    # Linux CPU workers inherit independent copies of the initialized world.
    job = Transfer(Center())
    with (root/"orders.csv").open("x",newline="") as file, mp.get_context("fork").Pool(
            min(len(pairs),args.workers)) as pool:
        for n,row in enumerate(pool.imap_unordered(trial,pairs)):
            if not n:
                writer = csv.DictWriter(file,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            if not row["success"]:
                print(row,flush=True)
                raise SystemExit(1)
    print(args.start,args.stop,"passed",len(pairs),"wall_s",round(perf_counter()-begin,2))


if __name__=="__main__":
    main()
