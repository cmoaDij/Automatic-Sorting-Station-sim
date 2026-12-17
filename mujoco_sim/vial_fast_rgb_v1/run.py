"""Run independent V4 orders with one persistent RGB renderer per process."""
import argparse
import csv
from hashlib import sha256
import multiprocessing as mp
from multiprocessing.util import Finalize
import os
from pathlib import Path
from time import perf_counter

import cv2
import mujoco as mj
import numpy as np
import torch

from mj_station.station import Stop
from vial_stock_center_v1.station import central_order, visual_model
from vial_stock_center_v4.station import Center
from vial_ppo_stock_v1 import coverage as direct
from vial_ppo_stock_v1.episode import Episode, save_json
from vial_ppo_stock_v1.evaluate import Evaluation, policy
from vial_ppo_stock_v1.reader import identity, marked_model
from vial_scan_wt_v2 import top_coverage as scan
from vial_scan_wt_v2.orient_evaluate import ScanEvaluation
from vial_scan_wt_v2.registered import plan
from vial_scan_wt_v2.simulation import CodePort
from .contacts import NativeContacts
from .inference import LocalGraph
from .views import StationViews, InspectionViews, ScannerOptics


class Direct(Evaluation):
    def __init__(self, pick, place):
        self.env = Episode(Center())
        self.pick = policy("pick", pick, "cpu", 42)
        self.place = policy("place", place, "cpu", 42)
        self.device = "cpu"


class Inspect(ScanEvaluation):
    """Preserve prefix, read supervision, withdrawal and all original station checks."""

    def run_order(self, pair, angle, out, record=False, printed=None, scan_only=False):
        start = perf_counter()
        out.mkdir(parents=True)
        e = self.env
        code = identity(pair[0])
        self.reader.configure(printed or code, angle)
        try:
            self.prefix(pair, self.inspection, CodePort(self.reader), code, out, record, plan)
            if not scan_only:
                e.depart()
                self.rollout("place")
            e.result["completed"] = True
        except Stop as exc:
            e.result.update(completed=False, failure=str(exc), sample=e.sample())
            if len(e.frames) > len(e.trace):
                e.trace.append(e.sample())
        if record:
            e.save(out)
        for task, rows in self.logs.items():
            if rows:
                np.savez_compressed(out/(task+".npz"),
                                    **{k: [r[k] for r in rows] for k in rows[0]})
        result = e.summary()
        result.update(angle_deg=angle, expected=code, printed=printed or code,
                      actors=self.weights, scan_only=scan_only, wall_s=perf_counter()-start)
        save_json(out/"report.json", result)
        return result


def prepare(route, weights):
    """Fork only after compiling CPU resources. CUDA and EGL belong to children."""
    if route == "scan":
        return Inspect(*weights), marked_model("A0101")
    return Direct(*weights), visual_model()[0]


def worker(args, ev, model):
    # Initialize inside a scheduled item so EGL/CUDA failures reach the parent
    # instead of causing the Pool to respawn a failing initializer.
    global prepare_worker, execute
    prepare_worker = (args, ev, model)
    execute = None


def start_worker(args, ev, model):
    global execute
    ev.cameras = StationViews(model)
    Finalize(None, ev.cameras.close, exitpriority=10)
    if args.device == "graph":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        ev.pick, ev.place = LocalGraph(ev.pick), LocalGraph(ev.place)
    if args.route == "scan":
        ev.inspection = InspectionViews(ev.cameras)
        ev.reader = ScannerOptics(ev.cameras)
        scan.ev, scan.root, scan.record = ev, args.out, set(args.record)
        execute = scan.trial
    else:
        direct.ev, direct.root = ev, args.out
        direct.phase, direct.recordings = "place", set(args.record)
        execute = direct.single


def trial(item):
    if execute is None:
        start_worker(*prepare_worker)
    start = perf_counter()
    r = execute(item)
    r.update(worker=os.getpid(), begin=start, finish=perf_counter())
    return r


def cases(args):
    if not args.orders:
        pairs = scan.cases("v4")
    else:
        with args.orders.open(encoding="utf-8-sig") as f:
            pairs = [(*central_order(r["source"], r["destination"]),
                      float(r["angle_deg"]) if args.route == "scan" else 0.)
                     for r in csv.DictReader(f)]
    subset = pairs[args.start:args.stop]
    if any(not np.isfinite(a) for _, _, a in subset):
        raise ValueError("Print azimuths must be finite")
    if not subset or len({p[:2] for p in subset}) != len(subset):
        raise ValueError("Expected distinct source and destination pairs in a nonempty slice")
    return list(enumerate(subset if args.route == "scan" else [p[:2] for p in subset],
                          args.start))


def run(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start = perf_counter()
    data = cases(args)
    n = min(len(data), args.workers)
    actors = Path(__file__).resolve().parents[1] / "v4/actors"
    weights = [actors / "pick_actor.pt"]
    if args.route == "scan":
        weights += [actors / "scan_place_actor.pt", actors / "scanner_actor.pt"]
    else:
        weights.append(actors / "direct_place_actor.pt")
    args.out.mkdir()
    save_json(args.out/"manifest.json", dict(
        route=args.route, workers=n, device=args.device, orders=data, tips=args.tips,
        actors={str(f): sha256(f.read_bytes()).hexdigest() for f in weights},
        mujoco=mj.__version__, torch=torch.__version__,
        sources={f.name: sha256(f.read_bytes()).hexdigest()
                 for f in Path(__file__).parent.iterdir() if f.suffix in (".py", ".c")}))
    ev, model = prepare(args.route, weights)
    station = ev.env.s
    station.contacts = NativeContacts(station.model, Path(os.environ["FAST"])/"cache")
    elapsed_init = perf_counter()-start
    print("CPU setup", elapsed_init, "workers", n, flush=True)
    rows = []
    ctx = mp.get_context("fork")
    with (args.out/"orders.csv").open("x", newline="") as stream, \
            ctx.Pool(n, initializer=worker, initargs=(args, ev, model)) as pool:
        for row in pool.imap_unordered(trial, data, chunksize=1):
            if not rows:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            rows.append(row)
            if not row["success"]:
                print("Failure", row, flush=True)
                break
            if len(rows) % n == 0:
                print("completed", len(rows), "wall_s", perf_counter()-start, flush=True)
        pool.close()
        if len(rows) == len(data):
            pool.join()
    elapsed = perf_counter()-start
    failed = [r["index"] for r in rows if not r["success"]]
    summary = dict(route=args.route, workers=n, scheduled=len(data), attempted=len(rows),
                   completed=len(rows)-len(failed), failed=failed, wall_s=elapsed,
                   init_s=elapsed_init, orders_per_min=(len(rows)-len(failed))*60/elapsed)
    save_json(args.out/"summary.json", summary)
    print(summary)
    return int(bool(failed))


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route", choices=["direct", "scan"], required=True)
    p.add_argument("--tips", choices=["stock"], required=True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--orders", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--device", choices=["cpu", "graph"], default="cpu")
    p.add_argument("--record", nargs="*", default=[])
    args = p.parse_args()
    if args.workers < 1 or args.start < 0:
        p.error("Use positive workers and a nonnegative start index")
    return args


if __name__ == "__main__":
    raise SystemExit(run(arguments()))
