"""Fit the cooperative side contacts and check the box route on the M2 scene."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

from box_grip_plan import GAP_M, arm_home, define_attitude, finger_points_in_flange, leading_pad
from cooperative_scene import set_local
from m2_box_carry import ARMS, BOX, DOCK, LID, PLATE, closed_lid
from m2_layout import ROOT
from motion import CollisionScene, MotionError, pose
from piper_eaik import AnalyticPiper
from simulation.results import write_json


def bounds(stage, path):
    box = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return np.array(box.GetMin()), np.array(box.GetMax())


def plan(scene, output, depths=(.012, .009, .016, .020)):
    stage = Usd.Stage.Open(str(scene.resolve()))
    stage.SetEditTarget(stage.GetSessionLayer())
    set_local(stage, LID, np.linalg.solve(pose(stage, ROOT), closed_lid(stage)))
    models = [AnalyticPiper(stage, path) for path in ARMS]
    guards = [CollisionScene(stage, model, BOX, DOCK) for model in models]
    lower, upper = bounds(stage, BOX)
    lid_lower, lid_upper = bounds(stage, LID)
    dock_lo, dock_hi = bounds(stage, DOCK)
    plate_lo, plate_hi = bounds(stage, PLATE)
    center = (lower + upper) / 2
    cargo_lower = np.minimum(lower, lid_lower)
    cargo_upper = np.maximum(upper, lid_upper)
    target_y = dock_hi[1] + (center[1] - cargo_lower[1]) + .045
    travel_y = target_y - center[1]
    lift = dock_hi[2] - lower[2] + .014
    descend = plate_hi[2] - lower[2]
    displaced_lower = cargo_lower[:2] + [0, travel_y]
    displaced_upper = cargo_upper[:2] + [0, travel_y]
    if not (np.all(displaced_lower >= plate_lo[:2]) and np.all(displaced_upper <= plate_hi[:2])):
        raise MotionError("The released box footprint does not fit the platform.")
    stages = np.array([[0, 0, 0], [0, 0, lift], [0, travel_y, lift], [0, travel_y, descend + .002]])
    motions = np.vstack([np.linspace(a, b, int(np.ceil(np.linalg.norm(b - a) / .004)) + 1)
                         for a, b in zip(stages, stages[1:])])

    def moving_parts(guard):
        return [(i, entry) for i, entry in enumerate(guard.obstacles)
                if entry[0].owner in (BOX, LID) or entry[0].owner.startswith("/World/Tubes/Rack_B_")]

    cargo = [moving_parts(guard) for guard in guards]

    def put(guard, index, part):
        guard.obstacles[index] = part
        guard.bounds_min[index], guard.bounds_max[index] = part[2:]

    def move_load(index, displacement):
        guard = guards[index]
        for j, (shape, transform, aabb_lo, aabb_hi) in cargo[index]:
            matrix = transform.copy()
            matrix[:3, 3] += displacement
            put(guard, j, (shape, matrix, aabb_lo + displacement, aabb_hi + displacement))

    def check(index, joints, pressing):
        model = models[index]
        tip = model.flange(joints)[:3, 3]
        if np.linalg.cond(np.vstack(model.point_jacobians(joints, tip))) > 30:
            raise MotionError("The box path approaches an arm singularity.")
        guards[index].require_clear(joints, GAP_M, fingers_touch=pressing)

    nominal = json.loads((Path(__file__).parent / "plans/cooperative_plan.json").read_text())["grip"]
    candidates = []
    for i, model in enumerate(models):
        direction = np.array([0., 1. - 2. * i, 0.])
        side = lower[1] if i == 0 else upper[1]
        home = arm_home(stage, model.root)
        fingers = finger_points_in_flange(stage, model, home, GAP_M)
        seed = np.asarray(nominal[i]["ready_joints_rad"])
        choices = []
        errors = Counter()
        pitches = (-32., -40., -48., -56., -64., -24., -16.) if i == 0 else (-24., -32., -40., -16., -48., -56., -64.)
        for depth, pitch, x in product(depths, pitches, center[0] + np.array([0., .027, -.027])):
            orientation = define_attitude(direction[1], pitch, 0.)
            pad = leading_pad(fingers, orientation, direction)
            contact = np.array([x, side, upper[2] - depth]) - orientation @ pad
            try:
                move_load(i, np.zeros(3))
                section = "ready"
                start = model.solve(contact - .007 * direction, orientation, seed)
                check(i, start, False)
                section = "touch"
                touch = model.solve(contact + .001 * direction, orientation, start)
                check(i, touch, True)
                q = touch
                for section, shift in zip(("lift", "carry", "lower"), stages[1:], strict=True):
                    q = model.solve(contact + shift + .001 * direction, orientation, q)
                    move_load(i, shift)
                    check(i, q, True)
                section = "withdraw"
                stop = model.solve(contact + stages[-1] - .012 * direction, orientation, q)
                check(i, stop, False)
            except MotionError as error:
                errors[(section, str(error))] += 1
                continue
            choices.append({"contact": contact, "pad": pad, "direction": direction, "rotation": orientation,
                            "start": start, "pitch_deg": pitch, "depth_mm": depth * 1000})
            if len(choices) == 5:
                break
        if not choices:
            raise MotionError(f"No compatible contact for {model.root}. {errors.most_common(10)}")
        candidates.append(choices)
        print(model.root, [(row["pitch_deg"], row["depth_mm"]) for row in choices], flush=True)

    peers = [[(j, entry[0]) for j, entry in enumerate(guard.fixture)
              if entry[0].owner.startswith(ARMS[1 - i] + "/")] for i, guard in enumerate(guards)]

    def check_pair(joints, shift, pressing):
        for i, guard in enumerate(guards):
            move_load(i, shift)
            other = models[1 - i].bodies(joints[1 - i], GAP_M)
            for j, shape in peers[i]:
                put(guard, j, guard.placed(shape, other[shape.owner]))
            check(i, joints[i], pressing)

    error = None
    for pair in product(*candidates):
        joints = [row["start"] for row in pair]
        try:
            check_pair(joints, np.zeros(3), False)
            for shift in motions:
                joints = [model.solve(row["contact"] + shift + .001 * row["direction"], row["rotation"], q)
                          for model, q, row in zip(models, joints, pair, strict=True)]
                check_pair(joints, shift, True)
            break
        except MotionError as blocked:
            error = blocked
    else:
        raise MotionError(f"The paired move could not clear the fixture. {error}")
    arms = [{key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in row.items()}
            for row in pair]
    result = {"scene": str(scene.resolve()), "start_center_m": center.tolist(), "lift_m": lift,
              "target_dy_m": travel_y, "target_dz_m": descend, "arms": arms,
              "paired_route_nodes": len(motions)}
    write_json(output, result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grip-depth-mm", nargs="+", type=float, default=(12., 9., 16., 20.))
    opts = parser.parse_args()
    plan(opts.scene, opts.output, tuple(depth / 1000 for depth in opts.grip_depth_mm))
