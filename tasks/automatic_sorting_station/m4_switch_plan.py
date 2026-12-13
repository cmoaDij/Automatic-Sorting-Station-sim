"""Check an authored occupied pair and its common midpoint pickup approach on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from m2_layout import PROJECT, SLOTS, positions
from m2_sort import tube_path
from m4_curriculum import PICKUP_SCENE, evidence, load_pickup_route


def build_midpoint_plan(scene=PROJECT / PICKUP_SCENE, pair=("A/F5", "A/F6")):
    """Build reusable geometric bridge paths following a policy's choice at the common pose."""
    from motion import CollisionScene, MotionError
    from piper_eaik import AnalyticPiper
    from pxr import Usd

    by_address = {f"{entry[0]}/{entry[3]}": (i, entry) for i, entry in enumerate(SLOTS)}
    endpoints = [by_address[address] for address in pair]
    ((_, left), (_, right)) = endpoints
    if left[:2] != right[:2] or right[2] != left[2] + 1:
        raise ValueError("The switch pair must comprise adjacent left and right addresses in one rack row")
    records = evidence()
    qualifications = [records["pickup_routes"][address] for address in pair]
    scene = scene.resolve(strict=True)
    if any(scene != (PROJECT / item["scene"]).resolve() for item in qualifications):
        raise ValueError("Use the registered scene for this pickup route pair")
    routes = [load_pickup_route(item) for item in qualifications]
    stage = Usd.Stage.Open(str(scene))
    bodies = [tube_path(entry) for _, entry in endpoints]
    prims = [stage.GetPrimAtPath(body) for body in bodies]
    if not all(prim and prim.IsActive() for prim in prims):
        raise ValueError("The authored pickup switch requires both vials in place")
    model = AnalyticPiper(stage)
    collision = CollisionScene(stage, model, bodies[0], "")
    rows = [np.asarray(route["pregrasp_joints"]) for route in routes]
    frames = [model.flange(joints) for joints in rows]
    centers = positions(stage)[[index for index, _ in endpoints]]
    midpoint = centers.mean(axis=0)
    midpoint[2] = max(frame[2, 3] for frame in frames) + 0.005
    joints = model.solve(midpoint, frames[0][:3, :3], rows[0])
    common_gap = max(route["entry_gap_m"] for route in routes)
    opening = model.opening(common_gap)

    branches = {}
    for address, end, route, qualification, center in zip(pair, rows, routes, qualifications, centers, strict=True):
        steps = max(12, int(np.ceil(np.max(np.abs(end - joints)) / 0.007)))
        bridge = np.linspace(joints, end, steps + 1)
        maximum_condition = 0.0
        translations = []
        start_checks = collision.checked
        for q in bridge:
            xyz = model.flange(q)[:3, 3]
            condition = np.linalg.cond(np.vstack(model.point_jacobians(q, xyz)))
            if not np.isfinite(condition) or condition > 30:
                raise MotionError(f"Ill-conditioned midpoint bridge for {address}")
            collision.require_clear(q, opening)
            maximum_condition = max(maximum_condition, condition)
            translations.append(xyz)
        maximum_step = float(np.linalg.norm(np.diff(translations, axis=0), axis=1).max())
        if maximum_step > 0.002:
            raise MotionError(f"Midpoint bridge for {address} exceeds the 2 mm check spacing")
        entry_gap = route["entry_gap_m"]
        for gap in np.linspace(common_gap, entry_gap, 9):
            collision.require_clear(end, model.opening(gap))
        # Interpret the actor's lateral request in the slot plane. Approach
        # endpoints also include grasp offsets specific to the checked paths.
        direction = center[:2] - midpoint[:2]
        direction /= np.linalg.norm(direction)
        branches[address] = {
            "joints_rad": bridge.tolist(), "entry_gap_m": entry_gap,
            "direction_world_xy": direction.tolist(),
            "geometry_checks": collision.checked - start_checks,
            "max_translation_step_m": maximum_step,
            "max_joint_step_rad": float(np.abs(np.diff(bridge, axis=0)).max()),
            "max_jacobian_condition": float(maximum_condition),
            "route_file": qualification["route_file"], "route_sha256": qualification["route_sha256"],
        }

    return {
        "status": "geometric_midpoint_paths_verified",
        "scene": str(scene), "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
        "stock": "authored", "pair": list(pair), "occupied_prims": bodies,
        "slot_pitch_m": float(np.linalg.norm(centers[1] - centers[0])),
        "decision_directions": "slot_centers_from_midpoint",
        "midpoint": {"joints_rad": joints.tolist(), "gripper_gap_m": common_gap,
                     "world_from_flange": model.flange(joints).tolist()},
        "branches": branches, "live_contact_validation": "pending",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=PROJECT / PICKUP_SCENE)
    parser.add_argument("--pair", nargs=2, default=("A/F5", "A/F6"), metavar=("LEFT", "RIGHT"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = build_midpoint_plan(args.scene, tuple(args.pair))
    with args.output.open("x") as output:
        json.dump(plan, output, indent=2, allow_nan=False)
        output.write("\n")
