"""Carry a free M2 vial between rack addresses and verify supported placement."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from mj_station.run import save
from .environment import CONTROL_HZ, OBS_HZ, RATES, VialEnv, order
from .model import INVENTORIES, ROOT, TIPS, inputs
from .transfer import STAGES, Transfer


@lru_cache(maxsize=1)
def station(stock, hz, tips):
    """One reusable native world per CPU process. Each run resets all state."""
    return Transfer(VialEnv(stock, hz, tips=tips))


def execute(item, *, stock, hz, tips, until, record, fingerprints):
    src, dst, out = item
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    job = station(stock, hz, tips)
    load_s = perf_counter() - start
    env = job.s
    r = job.run(src, dst, until=until, record=record)
    r.update(stock=stock, physics_hz=hz, control_hz=CONTROL_HZ, observation_hz=OBS_HZ,
             simulator=f"MuJoCo {mj.__version__}", solver_iterations=env.model.opt.iterations,
             model_key=env.model_key, load_s=load_s, scene=env.info["source"], tips=tips, inputs=fingerprints,
             floor_contact=env.floor_contact)
    save(out/"report.json", r)
    save(out/"trace.json", job.trace)
    if job.frames:
        np.savez_compressed(out/"states.npz", qpos=job.frames, actions=job.actions)
    print(out.name, " ".join(f"{k}={v}" for k, v in r["stages"].items() if v is not None),
          f"{r['sim_s']:.3f} sim s / {r['episode_wall_s']:.3f} episode s = "
          f"{r['realtime_factor']:.2f}x real time, load {load_s:.3f} s", flush=True)
    if not r["success"]:
        print(f"Stopped at step {r['steps']} in {r['phase']} ({r['failure']})", flush=True)
    return {k: r[k] for k in ("source", "destination", "success", "sim_s", "episode_wall_s", "phase")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Occupied slot, default A/F5")
    parser.add_argument("--destination", help="Vacant slot, default B/F6")
    parser.add_argument("--orders", nargs="+", metavar="SRC,DST", help="Independent resets, e.g. A/F5,B/F6 B/F6,A/F5")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent CPU processes for --orders")
    parser.add_argument("--stock", choices=INVENTORIES, default="dense")
    parser.add_argument("--tips", choices=TIPS, default="stock",
                        help="Use the original gripper or the experimental slim fingers")
    parser.add_argument("--until", choices=STAGES, default="place")
    parser.add_argument("--hz", type=int, choices=RATES, default=720)
    parser.add_argument("--output", type=Path, help="New directory under mujoco_sim/runs")
    parser.add_argument("--record", action="store_true", help="Save 120 Hz actions and 30 Hz states")
    parser.add_argument("--video", action="store_true", help="Record and render one MP4 after stepping")
    args = parser.parse_args()
    if args.orders and (args.source or args.destination or args.video):
        parser.error("--orders uses its own addresses. Use --record and render individual runs offline.")
    if args.workers < 1 or (not args.orders and args.workers != 1):
        parser.error("Use a positive worker count with --orders")
    try:
        if args.orders:
            pairs = [order(*pair.partition(",")[::2]) for pair in args.orders]
        else:
            pairs = [order(args.source or "A/F5", args.destination or "B/F6")]
    except ValueError as exc:
        parser.error(str(exc))
    out = (args.output or ROOT / "runs" / datetime.now().strftime("vial_%Y%m%d_%H%M%S_%f")).resolve()
    if not out.is_relative_to(ROOT / "runs") or out.exists():
        parser.error("Use a fresh directory under mujoco_sim/runs")
    print(out, flush=True)
    run = partial(execute, stock=args.stock, hz=args.hz, tips=args.tips, until=args.until,
                  record=args.record or args.video, fingerprints=inputs(args.tips))
    items = [(a, b, out/f"{i:03d}_{a}_{b}" if args.orders else out)
             for i, (a, b) in enumerate(pairs, 1)]
    start = perf_counter()
    workers = min(args.workers, len(items))
    if workers == 1:
        results = list(map(run, items))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run, items))
    if args.orders:
        elapsed = perf_counter()-start
        total = sum(r["sim_s"] for r in results)
        save(out/"summary.json", dict(workers=workers, wall_s=elapsed, total_sim_s=total,
                                      aggregate_realtime=total/elapsed, orders=results))
        print(f"{total:.2f} combined sim s / {elapsed:.2f} s = {total/elapsed:.2f}x aggregate")
    if args.video and (out/"states.npz").exists():
        from .replay import render
        render(out)
    if not all(r["success"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
