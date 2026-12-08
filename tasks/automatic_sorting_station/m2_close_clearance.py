"""Replay a measured simulation closure against nominal seated stock."""

import argparse
import json
from pathlib import Path

import hppfcl as fcl
import numpy as np
from m2_layout import SLOTS, positions
from m2_pick import dense_scene
from motion import Piper
from pxr import Usd


def nearest(collision, model, joints, slides):
    bodies = model.bodies(joints, slides)
    best = (np.inf, "", "")
    for shape in collision.moving:
        if shape.owner not in model.fingers:
            continue
        _, matrix, lo, hi = collision.placed(shape, bodies[shape.owner])
        tool = fcl.Transform3f(matrix[:3, :3], matrix[:3, 3])
        # AABB separation is a lower bound on positive surface separation.
        delta = np.maximum(
            np.maximum(collision.bounds_min - hi, lo - collision.bounds_max), 0
        )
        lower = np.linalg.norm(delta, axis=1)
        for i in np.argsort(lower):
            if lower[i] > max(best[0], 0):
                break
            other, tf, _, _ = collision.obstacles[i]
            if other.owner == collision.source:
                continue
            dist = fcl.distance(
                shape.geometry,
                tool,
                other.geometry,
                fcl.Transform3f(tf[:3, :3], tf[:3, 3]),
                fcl.DistanceRequest(),
                fcl.DistanceResult(),
            )
            best = min(best, (dist, shape.name, other.name))
    return {
        "distance_mm": best[0] * 1000,
        "finger_shape": best[1],
        "other_shape": best[2],
    }


def measure(scene, routes, lift):
    stage = Usd.Stage.Open(str(scene.resolve()))
    model = Piper(stage)
    collision, _, dense = dense_scene(
        stage, model, positions(stage), "/World/Tubes/Rack_A_R01_C01"
    )
    [trial] = json.loads(lift.read_text())
    rack, slot = trial["rack"], trial["slot"]
    i = next(i for i, (r, _, _, s) in enumerate(SLOTS) if (r, s) == (rack, slot))
    dense(i)
    plan = next(
        r
        for r in json.loads(routes.read_text())
        if (r["rack"], r["slot"]) == (rack, slot)
    )
    close = trial["jaw_cycle"]["at_close"]
    return {
        "rack": rack,
        "slot": slot,
        "nominal_close": nearest(
            collision, model, plan["grasp_joints"], model.opening(plan["closed_gap_m"])
        ),
        "simulated_close_against_nominal_stock": nearest(
            collision, model, close["q_rad"], close["jaw_positions_m"]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "routes", "lift"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.scene, args.routes, args.lift), indent=2))
