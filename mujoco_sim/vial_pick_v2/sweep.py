"""Run the immutable pickup manifest with one fresh, time-limited world per row."""
import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path
import resource
import signal
import time

from vial_robust.trial import execute
from vial_task.environment import order


def manifest():
    with Path("vial_rgb_plan/pick_plan.csv").open() as f:
        for row in csv.DictReader(f):
            src, dst = order(row["source"], row["opposite_vacancy"])
            if row["tips"] != "slim" or row["until"] != "pickup":
                raise ValueError(row)
            yield dict(name=row["case_id"], source=src, destination=dst,
                       pick_mm=[float(row[k]) for k in ("pick_x_mm", "pick_y_mm")])


def settings(case, folder, tips):
    cfg = dict(place_mm=[0., 0.], tilt_deg=0., axis_deg=0., inset_mm=0.,
               insert_samples=8, release_mm=8.2, rack=None, rack_pose=None,
               register=False, fit_mm=None, seed=0)
    cfg.update({k: v for k, v in case.items() if k != "name"})
    return argparse.Namespace(**cfg, hz=720, until="pickup", tips=tips,
                              record=True, output=folder / "result")


def run_one(fn, cfg):
    signal.alarm(55)
    passed = fn(cfg)
    print("rss_kib", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
    raise SystemExit(0 if passed else 1)


def schedule(fn, args, cases, *, stop_on_failure):
    # Only numeric CPU libraries are imported before fork. Each child builds its
    # own model/data and exits before the next reset. No shared mutable physics.
    ctx = mp.get_context("fork")
    live = {}
    start = time.monotonic()
    stopped = False
    pending = iter(cases)
    while live or pending is not None:
        while pending is not None and len(live) < args.workers:
            case = next(pending, None)
            if case is None:
                pending = None
                break
            folder = args.root / case["name"]
            folder.mkdir(parents=True)
            cfg = settings(case, folder, args.tips)
            child = ctx.Process(target=run_one, args=(fn, cfg))
            live[folder] = (child, time.monotonic())
            child.start()
        time.sleep(.05)
        for folder, (child, t0) in list(live.items()):
            elapsed = time.monotonic() - t0
            if child.is_alive() and elapsed < 57:
                continue
            if child.is_alive():
                child.kill()
            child.join()
            del live[folder]
            with (folder/"time.txt").open("x") as f:
                f.write(f"wall_s={elapsed:.4f}\nexit={child.exitcode}\n")
            path = folder / "result/report.json"
            result = json.loads(path.read_text()) if path.exists() else {}
            print(folder.name, child.exitcode, result.get("failure", "pass" if result else "incomplete"),
                  list(result.get("contacts", {})), round(elapsed, 3), flush=True)
            if (not result or child.exitcode != int(not result["success"]) or any(result["warnings"])
                    or (stop_on_failure and not result["success"])):
                pending = None
                stopped = True
    print("Elapsed", time.monotonic()-start, flush=True)
    if stopped:
        raise SystemExit("Review the first fault before continuing")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--tips", choices=["slim"], required=True)
    p.add_argument("--workers", type=int, choices=range(1, 16), required=True)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--rows", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    a = p.parse_args()
    first, last = a.rows
    if not 1 <= first <= last <= 1000:
        p.error("Rows are inclusive, 1 to 1000")
    schedule(execute, a, list(manifest())[first-1:last], stop_on_failure=True)
