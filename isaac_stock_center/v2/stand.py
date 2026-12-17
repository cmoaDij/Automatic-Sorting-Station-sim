"""Arm-to-D415 distance from measured encoder traces and authored collision geometry."""

import argparse
import json
from pathlib import Path

import hppfcl as fcl
import numpy as np
import orjson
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
    fixed, low, high = CollisionScene.place_batch(stand, CollisionScene.pack_geometry(stand), np.eye(4))
    geom = CollisionScene.pack_geometry(robot)
    transforms = [fcl.Transform3f(m[:3, :3], m[:3, 3]) for _, m, _, _ in fixed]
    n = len(config["arm_indices"])
    closest = np.full(n, np.inf)
    boxes = np.full(n, np.inf)
    result = [None] * n
    checked = 0
    request = fcl.DistanceRequest()
    with (folder / "data/ticks.jsonl").open("rb") as stream:
        for line in stream:
            sample = orjson.loads(line)
            lane = sample["lane"]
            q = sample["q"]
            frames = arm.bodies(q[:6], q[6:])
            matrices = np.array([frames[p.owner] for p in robot])
            moving, lo, hi = CollisionScene.place_batch(robot, geom, matrices)
            axes = np.maximum(np.maximum(lo[:, None] - high, low - hi[:, None]), 0.0)
            lower = np.linalg.norm(axes, axis=2)
            checked += 1
            boxes[lane] = min(boxes[lane], lower.min())
            # A positive box gap is a lower bound. Overlap alone is inconclusive.
            for i, j in np.argwhere(lower < closest[lane]):
                if lower[i, j] >= closest[lane]:
                    continue
                shape, m, _, _ = moving[i]
                dist = fcl.distance(
                    shape.geometry,
                    fcl.Transform3f(m[:3, :3], m[:3, 3]),
                    stand[j].geometry,
                    transforms[j],
                    request,
                    fcl.DistanceResult(),
                )
                if not np.isfinite(dist) or dist <= 0:
                    raise ValueError((lane, sample["step"], shape.name, stand[j].name, dist))
                if dist < closest[lane]:
                    closest[lane] = dist
                    result[lane] = {
                        "arm": shape.name,
                        "stand": stand[j].name,
                        "step": sample["step"],
                        "phase": sample["phase"],
                        "lane": lane,
                        "distance_mm": 1000 * dist,
                    }
    return {
        "run": folder.name,
        "steps": checked,
        "robot_shapes": len(robot),
        "stand_shapes": len(stand),
        "minimum_box_separation_mm": (1000 * boxes).tolist(),
        "closest": result[closest.argmin()],
        "lanes": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.run), indent=2))
