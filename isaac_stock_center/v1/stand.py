"""Lower bound on the live arm-to-D415 gap from actual encoder traces and CAD."""

import argparse
import json
from pathlib import Path

import numpy as np
import station
from motion import ARM, CollisionScene, Piper, collider, collision_ancestor
from pxr import Usd, UsdGeom


def shapes(stage, path):
    cache = UsdGeom.XformCache()
    parts = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Cube) or prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Cylinder):
            collision = collision_ancestor(prim)
            if collision:
                parts.append(collider(stage, prim, collision, cache))
    return parts


def check(folder):
    config = json.loads((folder / "data/runtime.json").read_text())
    stage = Usd.Stage.Open(str(Path(config["scene"]).resolve()))
    arm = Piper(stage)
    robot = shapes(stage, ARM)
    stand = shapes(stage, station.STAND)
    if len(stand) != 11:
        raise ValueError("D415 collision geometry missing")
    _, low, high = CollisionScene.place_batch(stand, CollisionScene.pack_geometry(stand), np.eye(4))
    geom = CollisionScene.pack_geometry(robot)
    closest = np.inf
    checked = 0
    with (folder / "data/ticks.jsonl").open() as stream:
        for line in stream:
            sample = json.loads(line)
            q = sample["q"]
            frames = arm.bodies(q[:6], q[6:])
            matrices = np.array([frames[p.owner] for p in robot])
            _, lo, hi = CollisionScene.place_batch(robot, geom, matrices)
            axes = np.maximum(np.maximum(lo[:, None] - high, low - hi[:, None]), 0.0)
            lower = np.linalg.norm(axes, axis=2)
            checked += 1
            if lower.min() < closest:
                i, j = np.unravel_index(lower.argmin(), lower.shape)
                closest = lower[i, j]
                result = {
                    "arm": robot[i].name,
                    "stand": stand[j].name,
                    "step": sample["step"],
                    "phase": sample["phase"],
                    "lane": sample["lane"],
                    "minimum_box_separation_mm": 1000 * closest,
                }
    return {
        "run": folder.name,
        "steps": checked,
        "robot_shapes": len(robot),
        "stand_shapes": len(stand),
        "closest": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.run), indent=2))
