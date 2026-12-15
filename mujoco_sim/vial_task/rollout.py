"""Play recorded policy commands through parallel worlds and check the measured motion."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np

from .environment import CONTROL_HZ, OBS_HZ
from .model import inputs
from .vector import VialBatch

STRIDE = CONTROL_HZ // OBS_HZ


@dataclass
class Recording:
    pair: tuple
    actions: np.ndarray
    trace: list
    opening: int
    settle: int
    lanes: np.ndarray
    floor_contact: dict


def recordings(folder, count):
    """Use one recorded placement or the ordered children of an --orders run."""
    paths = sorted(folder.glob("*/report.json")) if (folder/"summary.json").exists() else [folder/"report.json"]
    if not paths or count < len(paths):
        raise ValueError("Use at least one environment per recorded order")
    expected = {}
    profiles = set()
    records = []
    for j, path in enumerate(paths):
        report = json.loads(path.read_text())
        tips = report.get("tips", "stock")
        if tips not in expected:
            expected[tips] = inputs(tips)
        if not report["stages"]["place"] or report["inputs"] != expected[tips]:
            raise ValueError(f"Expected a completed placement with the current station and routes in {path}")
        stock, hz = report["stock"], report["physics_hz"]
        profiles.add((stock, hz, tips))
        trace = json.loads((path.parent/"trace.json").read_text())
        with np.load(path.parent/"states.npz") as arrays:
            actions = arrays["actions"]
        events = report["events"]
        opening = events["opening"]["step"] // (hz // CONTROL_HZ)
        settle = events["settle_out"]["step"] // (hz // CONTROL_HZ)
        if len(actions) != settle + 20*STRIDE or len(trace) != len(actions)//STRIDE:
            raise ValueError(f"Incomplete commands or terminal observations in {path}")
        records.append(Recording((report["source"], report["destination"]), actions, trace,
                                 opening, settle, np.arange(j, count, len(paths)),
                                 report.get("floor_contact")))
    if len(profiles) != 1:
        raise ValueError("All recordings must use the same stock, fingertips and physics rate")
    return records, stock, hz, tips


def replay(folder, count, workers):
    records, stock, hz, tips = recordings(folder, count)
    horizon = max(len(r.actions) for r in records)
    orders = [records[i % len(records)].pair for i in range(count)]
    actions = np.empty((count, 7))
    t0 = time.perf_counter()
    worlds = VialBatch(count, workers=workers, stock=stock, hz=hz, tips=tips)
    if any(r.floor_contact != worlds.scene.floor_contact for r in records):
        raise ValueError("Slot-floor settings differ. Record fresh orders with ./vial.sh --record")
    t1 = time.perf_counter()
    _, info = worlds.reset(orders)
    if info["failure"].any():
        raise RuntimeError("Failed reset")
    t2 = time.perf_counter()
    terminal = np.zeros(count, dtype=int)
    samples = resets = 0
    for tick in range(horizon):
        for r in records:
            actions[r.lanes] = r.actions[tick % len(r.actions)]
        obs, info = worlds.step(actions)
        if info["failure"].any():
            raise RuntimeError(f"Physical failure on command {tick+1}: {info['failure']}")
        refresh, completed = [], []
        for r in records:
            i = 1 + tick % len(r.actions)
            if i % STRIDE == 0:
                ref = r.trace[i//STRIDE-1]
                if not ((info["bottom_m"][r.lanes] == ref["bottom_m"]).all()
                        and (info["axis"][r.lanes] == ref["axis"]).all()
                        and (obs["sim_pad_n"][r.lanes] == ref["pad_n"]).all()):
                    raise RuntimeError(f"{r.pair} diverged at command {i}")
                samples += len(r.lanes)
            if i == r.opening or (i > r.settle and (i-r.settle) % STRIDE == 0):
                refresh.append(r.lanes)
                terminal[r.lanes] += i > r.settle
            if i == len(r.actions) and tick+1 < horizon:
                completed.append(r.lanes)
        if refresh:
            ids = np.concatenate(refresh)
            _, live = worlds.solve_awake(ids)
            floor = [1 if orders[i][1][0] == "A" else 2 for i in ids]
            if (live["failure"].any() or live["finger_touch"].any()
                    or not (live["floor_id"] == floor).all() or not (live["floor_n"] > 0).all()):
                raise RuntimeError(f"Support failed on command {tick+1}")
        if completed:
            ids = np.concatenate(completed)
            _, fresh = worlds.reset([orders[i] for i in ids], ids=ids)
            if fresh["failure"].any() or fresh["time_s"].any():
                raise RuntimeError("Failed indexed reset")
            resets += len(ids)
    end = time.perf_counter()
    steps = count * horizon
    return dict(orders=[r.pair for r in records], stock=stock, tips=tips, envs=count, workers=workers,
                load_s=t1-t0, reset_s=t2-t1, rollout_s=end-t2, indexed_resets=resets,
                control_hz=CONTROL_HZ, physics_hz=hz, control_steps=steps,
                env_steps_s=steps/(end-t2), physics_steps_s=steps*(hz//CONTROL_HZ)/(end-t2),
                aggregate_realtime=steps/CONTROL_HZ/(end-t2),
                min_terminal_checks=int(terminal.min()), matched_samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--envs", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.recording, args.envs, args.workers), indent=2))
