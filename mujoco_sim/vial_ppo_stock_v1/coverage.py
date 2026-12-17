"""Open development coverage. Stop scheduling work on the first failed order."""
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
from .episode import save_json
from .evaluate import Evaluation

# These development probes differ from the 128 matched grid orders.
PROBES = [("AF5","BF6"),("BF6","AF5"),("BG7","AE4"),("AJ5","BC7"),
          ("AC2","BJ8"),("BH9","AB3"),("AB8","BC3"),("BJ2","AH6")]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def single(item):
    idx,pair = item
    key = "_".join(pair)
    row = ev.run(pair,root/key,phase,key in recordings)
    name = ("source","destination","completed","success","phase","failure","steps","pick","carry",
            "hold_ticks","lift_command_mm","lift_mm","divider_ticks","max_grip_drift_mm",
            "neighbor_max_mm","source_empty","final_supported","destination_xy_error_mm","wall_s")
    out = {s:row.get(s) for s in name}
    terminal = row.get("terminal",{})
    out.update(index=idx,group="matched" if pair[0][1:]==pair[1][1:] else "mixed",
               side_lift=row.get("side_visual",{}).get("detected"),
               warnings=int(sum(row["warnings"])),terminal_samples=terminal.get("samples"),
               terminal_pass=terminal.get("passed"),floor=terminal.get("floor"),
               pre_gap_um=row.get("before_release",{}).get("gap_um"),
               release_N=row.get("before_release",{}).get("floor_normal_N"),
               terminal_motion_mm=terminal.get("motion_mm"),rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if row["completed"]:
        assert row["initial_supported"]==199 and row["hold_ticks"]==360 and not out["warnings"]
        if phase=="place":
            assert row["success"] and row["final_supported"]==199 and row["source_empty"]
            assert out["terminal_samples"]==out["floor"]==20 and out["terminal_pass"]
            assert out["release_N"]>0
    return out


def initialize(pick,place):
    global ev
    ev = Evaluation(pick,place)


def main():
    global phase,root,recordings
    p = argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--pick",type=Path,required=True)
    p.add_argument("--place",type=Path)
    p.add_argument("--until",choices=["pick","carry","place"],default="place")
    p.add_argument("--suite",choices=["probes","v4"],required=True)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--record",nargs="*",default=[])
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.until=="place" and not args.place:
        p.error("Missing Place actor")
    pairs = PROBES if args.suite=="probes" else orders()+orders(True)
    subset = list(enumerate(pairs))[args.start:args.stop]
    if not subset or args.workers<1:
        p.error("Select orders and a positive worker count")
    root,phase,recordings = args.out,args.until,set(args.record)
    root.mkdir()
    torch.set_num_threads(1)
    start = perf_counter()
    save_json(root/"manifest.json",dict(suite=args.suite,orders=subset,until=phase,
        actors={str(f):digest(f) for f in (args.pick,args.place) if f},
        source={f.name:digest(f) for f in Path(__file__).parent.glob("*.py")},workers=args.workers))
    results = []
    with (root/"orders.csv").open("x",newline="") as stream, mp.get_context("fork").Pool(
            min(args.workers,len(subset)),initializer=initialize,initargs=(args.pick,args.place)) as pool:
        for pos in range(0,len(subset),args.workers):
            for row in pool.imap_unordered(single,subset[pos:pos+args.workers]):
                if not results:
                    writer = csv.DictWriter(stream,fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                results.append(row)
            failed = [r for r in results if not r["completed"]]
            print("orders",len(results),"failed",len(failed),"wall",round(perf_counter()-start,1))
            if failed:
                break
    summary = dict(scheduled=len(subset),attempted=len(results),completed=len(results)-len(failed),
                   failed=[r["index"] for r in failed],wall_s=perf_counter()-start)
    save_json(root/"summary.json",summary)
    print(json.dumps(summary))
    raise SystemExit(int(bool(failed)))


if __name__ == "__main__":
    main()
