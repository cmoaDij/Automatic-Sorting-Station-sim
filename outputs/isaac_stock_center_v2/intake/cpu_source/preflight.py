"""Check nominal reach, continuity and commanded speed before GPU batches."""

import argparse
import json
from time import perf_counter

import numpy as np
import station
from m2_physics import CONTROL_HZ
from orders import load
from pxr import Usd
from trajectory import Plan, approach, cartesian, vertical


def check(pairs):
    begin = perf_counter()
    plan = Plan(Usd.Stage.Open(str(station.HERE / "v1/visual.usda")), pairs, "survey")
    q = plan.initial
    phases = {}

    def check_path(name, path):
        nonlocal q
        rate = np.abs(np.diff(np.concatenate([q[None, :], path], axis=0), axis=0)) * CONTROL_HZ
        if np.any(rate > plan.speed):
            tick, i, joint = np.argwhere(rate > plan.speed)[0]
            raise ValueError(
                f"{name} {pairs[i]} command {tick} joint {joint + 1} speed {rate[tick, i, joint]}"
            )
        phases[name] = {"commands": len(path), "peak_rad_s": rate.max(axis=(0, 1)).tolist()}
        q = path[-1]

    def translate(name, delta, feed):
        goals = np.array([plan.model.flange(x) for x in q])
        goals[:, :3, 3] += delta
        check_path(name, cartesian(plan, q, goals, feed))

    check_path("approach", approach(plan))
    check_path("descent", vertical(plan, 0.024, 0.0, 48, plan.pregrasp))
    check_path("lift", vertical(plan, 0.0, 0.036, 72, plan.grasp))
    pitch = plan.info["geometry"]["rack"]["pitch_m"]
    translate("rise", [0, 0, pitch], 0.09)
    delta = np.array([plan.slot[dst] - plan.slot[src] for src, dst in pairs])
    translate("travel", delta, 0.15)
    translate("insert", [0, 0, -0.036 - pitch], 0.04252)
    translate("withdraw", [0, 0, 0.024], 0.09)
    return {
        "scope": "Offline nominal IK and command rates only. Live corrections require simulation.",
        "pairs": len(pairs),
        "unique_sources": len({s for s, _ in pairs}),
        "phases": phases,
        "travel_mm": [1000 * f(np.linalg.norm(delta, axis=1)) for f in (min, max)],
        "wall_s": perf_counter() - begin,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("orders")
    print(json.dumps(check(load(parser.parse_args().orders)), indent=2))
