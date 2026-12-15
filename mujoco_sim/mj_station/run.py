"""Parallel development trials. Each worker owns both a query and a dynamics model."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from m2_layout import SLOTS, current_routes
from .plan import Planner
from .station import Station, Stop, retained

ADDRESSES = [r+s for r, _, _, s in SLOTS]


def save(path, obj):
    def convert(x):
        if isinstance(x, (np.ndarray, np.generic)):
            return x.tolist()
        raise TypeError(type(x))
    with path.open("x") as f:
        json.dump(obj, f, default=convert, indent=2, allow_nan=False)


def cycle(s, planner, addr, folder, feedback=False):
    begin = time.monotonic()
    result = dict(address=addr, pick=False, place=None, reasons=[], phase="plan", planning={})
    try:
        plan = planner.plan(addr, result["planning"])
        result["phase"] = "reset"
        s.reset(addr, plan)
        s.pickup(plan, result)
        result["place"] = False
        if feedback:
            from .feedback import insert
            plan = insert(s, planner, plan, result, folder)
        else:
            s.follow("insert", plan["return_path"], monitor=retained)
        s.release(plan)
        result.update(s.measure())
        result["phase"] = "dwell" if result["reasons"] else "complete"
    except Stop as exc:
        result["reasons"].append(str(exc))
        if result["phase"] != "plan":
            result["phase"] = s.phase
    if result["phase"] != "plan":
        result.update(worst_um=s.worst*1e6, deepest=s.deepest, obstacles=sorted(s.obstacles),
                      neighbors_out=sorted(s.dislodged), neighbor_z_mm=s.max_neighbour*1000,
                      sim_seconds=s.data.time, warnings=s.data.warning.number.copy())
        if s.worst < 0 and "negative_separation" not in result["reasons"]:
            result["reasons"].append("negative_separation")
        save(folder / (addr + ".trace.json"), s.trace)
    result.update(seconds=round(time.monotonic()-begin, 3))
    save(folder / (addr + ".json"), result)
    return result


def init(model, out, feedback):
    global worker
    worker = Station(model), Planner(model), out, feedback


def execute(address):
    station, planner, out, feedback = worker
    return cycle(station, planner, address, out, feedback)


def summarize(rows, out, wall):
    rows.sort(key=lambda row: ADDRESSES.index(row["address"]))
    summary = dict(count=len(rows), pickups=sum(r["pick"] for r in rows),
                   placements_tested=sum(r["place"] is not None for r in rows),
                   complete=sum(r["place"] is True for r in rows),
                   opposite_paths=sum(r["planning"]["opposite"]["reachable"] for r in rows),
                   failures=Counter(k for r in rows for k in r["reasons"]),
                   seconds=round(wall, 3),
                   simulated_seconds=sum(r.get("sim_seconds", 0) for r in rows))
    with (out / "slots.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rack", "slot", "pick", "place", "phase", "reasons", "opposite_path",
                    "lift_mm", "worst_um", "margin_um", "gap_um", "neighbor_z_mm", "seconds"])
        for r in rows:
            w.writerow([r["address"][0], r["address"][1:], r["pick"], r["place"],
                        r["phase"], "|".join(r["reasons"]), r["planning"]["opposite"]["reachable"],
                        *[r.get(k) for k in ("lift_mm", "worst_um", "margin_um", "gap_um", "neighbor_z_mm", "seconds")]])
    save(out / "summary.json", summary)
    print(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--slots", nargs="+", choices=ADDRESSES, default=ADDRESSES)
    p.add_argument("--feedback", action="store_true")
    args = p.parse_args()
    if len(set(args.slots)) != len(args.slots):
        p.error("Duplicate slots")
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    save(args.out / "config.json", dict(model=str(args.model), workers=args.workers,
         mujoco=mj.__version__, feedback=args.feedback, slots=args.slots,
         sources={str(f):sha256(f.read_bytes()).hexdigest() for f in
                  [args.model/"station.xml", args.model/"station.mjb", current_routes(),
                   *sorted(Path(__file__).parent.glob("*.py"))]}))
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(args.slots)), initializer=init,
                             initargs=(args.model, args.out, args.feedback)) as pool:
        for job in as_completed([pool.submit(execute, addr) for addr in args.slots]):
            r = job.result()
            print(len(rows)+1, r["address"], r["phase"], r["reasons"], r["seconds"], flush=True)
            rows.append(r)
    summarize(rows, args.out, time.monotonic()-start)


if __name__ == "__main__":
    main()
