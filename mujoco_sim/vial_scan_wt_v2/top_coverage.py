"""Open, continuous pick, scan and place trials, with independently installed labels."""
import argparse
import csv
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import resource
from time import perf_counter

import torch

from vial_stock_center_v1.sweep import orders
from vial_ppo_stock_v1.episode import save_json
from .orient_evaluate import ScanEvaluation,arguments

# Development transfers covering both directions, near and far rims.
PROBES = [("BF6","AF5",-113.5),("BG7","AE4",0.),("AB9","BJ6",-42.25),
          ("BE7","AJ9",112.625),("AJ9","BH3",124.75),("BJ8","AB2",-131.25),
          ("AB2","BB7",75.75),("BB3","AG8",-75.5)]


def cases(suite):
    if suite=="probes":
        return PROBES
    return [(src,dst,((137.5*i+152.75+180)%360)-180)
            for i,(src,dst) in enumerate(orders()+orders(True))]


def initialize(args):
    global ev,root,record
    ev = ScanEvaluation(args.pick,args.place,args.scanner)
    root,record = args.out,set(args.record)


def trial(task):
    i,(src,dst,az) = task
    key = f"{src}_{dst}"
    r = ev.run_order((src,dst),az,root/key,key in record)
    scan = r.get("scan",{})
    initial = (scan.get("samples") or [{}])[0]
    terminal = r.get("terminal",{})
    row = {k:r.get(k) for k in (
        "source","destination","angle_deg","expected","completed","success","failure","phase","steps",
        "pick","carry","hold_ticks","lift_mm","divider_ticks","max_grip_drift_mm","neighbor_max_mm",
        "source_empty","final_supported","destination_xy_error_mm","wall_s")}
    row.update(index=i,group="matched" if src[1:]==dst[1:] else "mixed",
               scan_ok=scan.get("success",False),decoded=scan.get("decoded"),
               initial_read=bool(initial.get("decoded")),
               heading_deg=initial.get("relative_j6_deg"),inspection_to_read_s=scan.get("inspection_to_read_s"),
               moves=scan.get("moves"),scan_s=scan.get("elapsed_s"),side_lift=r.get("side_visual",{}).get("detected"),
               terminal_samples=terminal.get("samples"),terminal_pass=terminal.get("passed"),floor=terminal.get("floor"),
               release_N=r.get("before_release",{}).get("floor_normal_N"),warnings=int(sum(r["warnings"])),
               rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if row["completed"]:
        assert row["success"] and row["scan_ok"] and row["decoded"]==row["expected"]
        assert row["side_lift"] and r["initial_supported"]==row["final_supported"]==199
        assert row["terminal_pass"] and row["terminal_samples"]==row["floor"]==20 and row["release_N"]>0
        assert row["source_empty"] and row["hold_ticks"]==360 and not row["warnings"]
    return row


def main():
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("--suite",choices=["probes","v4"],required=True)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--record",nargs="*",default=[])
    args = p.parse_args()
    start = perf_counter()
    tasks = list(enumerate(cases(args.suite)))
    root = args.out
    root.mkdir()
    torch.set_num_threads(1)
    weights = (args.pick,args.place,args.scanner)
    save_json(root/"manifest.json",dict(suite=args.suite,orders=tasks,workers=args.workers,
        actors={str(f):sha256(f.read_bytes()).hexdigest() for f in weights},
        source={f.name:sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob("*.py")}))
    results = []
    with (root/"orders.csv").open("x",newline="") as stream,mp.get_context("fork").Pool(
            args.workers,initializer=initialize,initargs=(args,)) as pool:
        for j in range(0,len(tasks),args.workers):
            for row in pool.imap_unordered(trial,tasks[j:j+args.workers]):
                if not results:
                    writer = csv.DictWriter(stream,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                results.append(row)
            failed = [r["index"] for r in results if not r["completed"]]
            print("orders",len(results),"failed",failed,"wall",round(perf_counter()-start,1),flush=True)
            if failed:
                break
    summary = dict(scheduled=len(tasks),attempted=len(results),decoded=sum(r["scan_ok"] for r in results),
                   completed=len(results)-len(failed),failed=failed,wall_s=perf_counter()-start)
    save_json(root/"summary.json",summary)
    print(json.dumps(summary))
    raise SystemExit(int(bool(failed)))


if __name__=="__main__":
    main()
