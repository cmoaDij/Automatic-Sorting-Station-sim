"""Plan the single-arm exchange with the closed box geometry in the wrist frame."""

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from box_grip_plan import arm_home
from lid_sweep import PUSH_GAP_M
from m2_layout import ROOT
from m3_box_setup import (
    CARRY_BOXES,
    CENTERED_SPARE_CLOSE_M,
    HANDLE_CENTER_M,
    HANDLE_CLOSE_M,
    HANDLE_OPEN_M,
    OLD_BOX,
    SPARE_BOX,
    SHOULDER_GRIPS,
    add_carry_handle,
    set_world_pose,
)
from motion import CollisionScene, MotionError, Planner, apply, pose
from piper_eaik import AnalyticPiper
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

DOCK = ROOT + "/Rack_B/Dock/Surface"
TABLE = ROOT + "/WhiteTransferTable/Top"
OPPOSITE = ROOT + "/RobotOpposite"


def checked_joints(model, joints):
    for q in joints:
        xyz = model.flange(q)[:3, 3]
        if np.linalg.cond(np.vstack(model.point_jacobians(q, xyz))) > 30.:
            raise MotionError("The opposite arm crossed the station's Jacobian limit.")


def join(planner, start, end, width, park):
    def edge(first, second):
        path = planner.joint(first, second, width)
        checked_joints(planner.robot, path)
        return path

    try:
        return edge(start, end)
    except MotionError:
        try:
            return np.concatenate((edge(start, park), edge(park, end)[1:]))
        except MotionError:
            pass

    # The two carried boxes can occlude a direct empty-hand transition. Grow
    # the joint-space paths from the known clear ends with the same CAD checks.
    rng = np.random.default_rng(104)
    limits = planner.robot.limits
    trees = [([np.asarray(start)], [-1]), ([np.asarray(end)], [-1])]

    def extend(tree, goal):
        nodes, parents = tree
        closest = int(np.argmin(np.linalg.norm(np.asarray(nodes) - goal, axis=1)))
        origin = nodes[closest]
        length = np.max(np.abs(goal - origin))
        if length <= 1.e-10:
            return closest, True
        point = origin + (goal - origin) * min(1., .18 / length)
        try:
            edge(origin, point)
        except MotionError:
            return None, False
        nodes.append(point)
        parents.append(closest)
        return len(nodes) - 1, length <= .18

    def vertices(tree, index):
        nodes, parents = tree
        result = []
        while index != -1:
            result.append(nodes[index])
            index = parents[index]
        return result

    for i in range(1400):
        a, b = trees[i % 2], trees[(i + 1) % 2]
        fraction = rng.uniform()
        sample = (1 - fraction) * start + fraction * end + rng.normal(0., .45, 6)
        goal = b[0][0] if i % 7 == 0 else np.clip(sample, *limits.T)
        j, _ = extend(a, goal)
        if j is None:
            continue
        while True:
            k, reached = extend(b, a[0][j])
            if reached or k is None:
                break
        if reached:
            first, second = vertices(a, j), vertices(b, k)
            waypoints = first[::-1] + second[1:] if i % 2 == 0 else second[::-1] + first[1:]
            return np.vstack((waypoints[0], *(edge(p, q)[1:] for p, q in itertools.pairwise(waypoints))))
    raise MotionError("The two checked empty-hand paths could not be joined.")


def closed_pose(stage, box, body, lid_in_body):
    set_world_pose(stage, box, body)
    set_world_pose(stage, box + "Lid", body @ lid_in_body)


def grip_approach(planner, body, seed, *, pitch_deg=42., yaw_deg=20., raise_m=0., advance_m=0.):
    model = planner.robot
    pitch = np.deg2rad(pitch_deg)
    tool = np.array([0., -np.cos(pitch), -np.sin(pitch)])
    jaw = np.array([-1., 0., 0.])
    attitude = Rotation.from_euler("z", yaw_deg, degrees=True).as_matrix() @ np.column_stack((jaw, np.cross(tool, jaw), tool))
    center = apply(body, HANDLE_CENTER_M)
    center[2] += raise_m
    center[:2] += advance_m * attitude[:2, 2] / np.cos(pitch)
    at_grip = center - attitude @ model.grasp_in_flange
    ready = model.solve(at_grip - .026 * attitude[:, 2], attitude, seed)
    approach = planner.cartesian(ready, at_grip, attitude, HANDLE_OPEN_M, fine=True)
    checked_joints(model, approach)
    return approach


def bind_payload(model, guard, q, source_body):
    inverse = np.linalg.inv(source_body)
    guard.payload = [replace(shape, local=inverse @ part) for shape, part, *_ in guard.fixture
                     if shape.owner == guard.source]
    guard.payload_geometry = guard.pack_geometry(guard.payload)
    return np.linalg.solve(model.flange(q), source_body)


def carry_segments(model, guard, approach, source_body, via, destination_body, start_support, end_support,
                   *, close_m=HANDLE_CLOSE_M):
    box = guard.source
    held = bind_payload(model, guard, approach[-1], source_body)
    flange_in_body = np.linalg.inv(held)
    source = source_body[:3, 3]
    target = destination_body[:3, 3]
    q = np.asarray(approach[-1])
    paths = []
    planner = Planner(model, guard)
    origin = source
    for destination, bearing in zip((*via, target), (start_support, *([None] * (len(via) - 1)), end_support), strict=True):
        nodes = [q]
        for xyz in np.linspace(origin, destination, max(2, int(np.ceil(np.linalg.norm(destination - origin) / .002)) + 1))[1:]:
            body = source_body.copy()
            body[:3, 3] = xyz
            flange = body @ flange_in_body
            try:
                q = model.solve(flange[:3, 3], flange[:3, :3], q)
                nodes.extend(planner.joint(nodes[-1], q, close_m, holding=held, payload_fixture_prefix=bearing)[1:])
            except MotionError as error:
                raise MotionError(f"{box} could not reach its carry waypoint {xyz.tolist()}. {error}") from error
        checked_joints(model, nodes)
        paths.append(np.asarray(nodes))
        origin = destination
    return paths


def carrying_guard(stage, model, box, live=None):
    live = {} if live is None else live
    guard = CollisionScene(stage, model, box, "")
    # In the closed assembly the lid's exterior is part of the transported envelope.
    for i, part in enumerate(guard.fixture):
        shape = part[0]
        if shape.owner in live:
            part = guard.placed(shape, live[shape.owner])
        if shape.owner == box + "Lid":
            part = (replace(shape, owner=box), *part[1:])
        guard.fixture[i] = part
    cargo_prefix = "/World/Tubes/Rack_B_" if box == OLD_BOX else "/World/Tubes/Rack_Spare_"
    guard.tubes = [shape for shape in guard.tubes if not shape.owner.startswith(cargo_prefix)]
    guard.update_tubes({shape.owner: live[shape.owner] if shape.owner in live else pose(stage, shape.owner)
                        for shape in guard.tubes})
    return guard


def check_closure(guard, q, close_m=HANDLE_CLOSE_M):
    for width in np.linspace(HANDLE_OPEN_M, close_m, 18):
        guard.require_clear(q, width, fingers_touch=True)


def spare_transfer(stage, planner, start, docked, open_start, *, pitch_deg, yaw_deg, close_m=HANDLE_CLOSE_M,
                   raise_m=0., advance_m=0.):
    """Plan from the staged old box through the next lid entry, including both empty-hand bridges."""
    model = planner.robot
    park = arm_home(stage, OPPOSITE)
    spare = pose(stage, SPARE_BOX)
    lid = np.linalg.solve(spare, pose(stage, SPARE_BOX + "Lid"))
    raised = spare[:3, 3] + [0., 0., .029]
    approach = grip_approach(planner, spare, start, pitch_deg=pitch_deg, yaw_deg=yaw_deg, raise_m=raise_m, advance_m=advance_m)
    check_closure(planner.collision, approach[-1], close_m)
    bridge = join(planner, start, approach[0], HANDLE_OPEN_M, park)
    lift, *carry, lower = carry_segments(
        model, planner.collision, approach, spare,
        (raised, np.array([.401, raised[1], raised[2]]), docked[:3, 3] + [0., 0., .036]), docked, TABLE, DOCK,
        close_m=close_m,
    )

    for prim in stage.GetPrimAtPath("/World/Tubes").GetChildren():
        if prim.GetName().startswith("Rack_Spare_"):
            path = prim.GetPath()
            set_world_pose(stage, path, docked @ np.linalg.solve(spare, pose(stage, path)))
    closed_pose(stage, SPARE_BOX, docked, lid)
    at_dock = Planner(model, CollisionScene(stage, model, SPARE_BOX, ""))
    request = model.flange(lower[-1])
    leave = at_dock.cartesian(lower[-1], request[:3, 3] - .026 * request[:3, 2],
                              request[:3, :3], HANDLE_OPEN_M, fine=True)
    checked_joints(model, leave)
    opening = join(at_dock, leave[-1], open_start, model.opening(PUSH_GAP_M), park)
    return {
        "spare_bridge": bridge, "spare_approach": approach, "spare_lift": lift,
        "spare_carry": np.concatenate(carry), "spare_lower": lower, "spare_leave": leave, "open_bridge": opening,
    }


def plan_loaded_spare(scene, parent, *, center_spare=False, pitch_deg=38, shoulder=None):
    """Recheck only the spare motion on the composed six-vial station. Preserve all M3 paths before it."""
    stage = Usd.Stage.Open(str(scene.resolve()))
    if stage.GetRootLayer().subLayerPaths != [str(Path(parent["source_scene"]).resolve())]:
        raise ValueError("The loaded stage does not derive from the exchange plan's station")
    stage.SetEditTarget(stage.GetSessionLayer())
    stock = stage.GetPrimAtPath("/World/Tubes").GetChildren()
    old = [prim.GetPath() for prim in stock if prim.GetName().startswith("Rack_B_")]
    spare = [prim.GetPath() for prim in stock if prim.GetName().startswith("Rack_Spare_")]
    if len(old) != 6 or len(spare) != 6:
        raise ValueError("Expected six vials in each exchange box")
    table, dock = np.array(parent["stage_box_pose"]), np.array(parent["dock_pose"])
    for path in old:
        set_world_pose(stage, path, table @ np.linalg.solve(dock, pose(stage, path)))
    lid = np.linalg.solve(pose(stage, SPARE_BOX), pose(stage, SPARE_BOX + "Lid"))
    closed_pose(stage, OLD_BOX, table, lid)
    model = AnalyticPiper(stage, OPPOSITE)
    planner = Planner(model, carrying_guard(stage, model, SPARE_BOX))
    # Opposing faces of the octagonal pin have normals at 22.5 degrees. The shallower
    # wrist pitch keeps the loaded carry away from the Jacobian limit during docking.
    if "spare_close_m" in parent:
        raise ValueError("Supply the original M3 parent plan")
    if center_spare:
        parent = parent | {"spare_close_m": CENTERED_SPARE_CLOSE_M}
    if shoulder:
        if not center_spare or pitch_deg != 24:
            raise ValueError("The shoulder grasp requires the centered 24 degree route")
        advance, elevation = SHOULDER_GRIPS[shoulder]
        parent = parent | {"spare_grip_raise_m": elevation}
        if advance:
            parent["spare_grip_advance_m"] = advance
    paths = spare_transfer(stage, planner, np.array(parent["paths"]["old_leave"][-1]), dock,
                           np.array(parent["open"]["entry"][0]), pitch_deg=pitch_deg, yaw_deg=22.5,
                           close_m=parent.get("spare_close_m", HANDLE_CLOSE_M),
                           raise_m=parent.get("spare_grip_raise_m", 0.),
                           advance_m=parent.get("spare_grip_advance_m", 0.))
    return parent | {"paths": parent["paths"] | {key: value.tolist() for key, value in paths.items()}}


def plan_exchange(scene, lid_plan):
    stage = Usd.Stage.Open(str(scene.resolve()))
    stage.SetEditTarget(stage.GetSessionLayer())
    for box in CARRY_BOXES:
        add_carry_handle(stage, box)
    model = AnalyticPiper(stage, OPPOSITE)
    park = arm_home(stage, OPPOSITE)
    docked = pose(stage, OLD_BOX)
    spare_on_table = pose(stage, SPARE_BOX)
    lid_in_body = np.linalg.solve(spare_on_table, pose(stage, SPARE_BOX + "Lid"))
    old_lid_plan = lid_plan["close"].copy()
    # The hand clears the carry handle before the lid finishes its gravity-assisted close.
    active_close = sum(angle >= 31.25 - 1e-6 for angle in old_lid_plan["angle_deg"])
    for name in ("angle_deg", "arc", "outward"):
        old_lid_plan[name] = old_lid_plan[name][:active_close]
    spare_lid_plan = lid_plan["open"]
    used_width = model.opening(PUSH_GAP_M)
    stage_stock = [prim.GetPath() for prim in stage.GetPrimAtPath("/World/Tubes").GetChildren()
                   if prim.GetName().startswith("Rack_B_")]
    staged = docked.copy()
    tabletop = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(stage.GetPrimAtPath(TABLE)).ComputeAlignedRange()
    shell_base = UsdGeom.BBoxCache(0, ["default"]).ComputeRelativeBound(
        stage.GetPrimAtPath(OLD_BOX + "/Shell/Surface"), stage.GetPrimAtPath(OLD_BOX)
    ).ComputeAlignedRange().GetMin()[2]
    staged[:3, 3] = (0.5735, 0.2175, tabletop.GetMax()[2] - shell_base)
    raised_dock = docked[:3, 3] + [0., 0., .036]
    raised_stage = staged[:3, 3] + [0., 0., .029]
    close_end = np.asarray(old_lid_plan["arc"][-1])
    open_start = np.asarray(spare_lid_plan["entry"][0])

    closed_pose(stage, OLD_BOX, docked, lid_in_body)
    old_guard = carrying_guard(stage, model, OLD_BOX)
    old_planner = Planner(model, old_guard)
    old_approach = grip_approach(old_planner, docked, close_end)
    check_closure(old_guard, old_approach[-1])
    old_exit = model.flange(close_end)
    old_withdraw = old_planner.cartesian(close_end, old_exit[:3, 3] + [0., 0., .012], old_exit[:3, :3],
                                         used_width, fine=True, fingers_touch=True)
    old_bridge = join(old_planner, old_withdraw[-1], old_approach[0], HANDLE_OPEN_M, park)
    old_lift, *old_carry, old_lower = carry_segments(
        model, old_guard, old_approach, docked,
        (raised_dock, np.array([raised_dock[0], raised_stage[1], raised_dock[2]]), raised_stage), staged, DOCK, TABLE,
    )

    for path in stage_stock:
        set_world_pose(stage, path, staged @ np.linalg.solve(docked, pose(stage, path)))
    closed_pose(stage, OLD_BOX, staged, lid_in_body)
    spare_guard = carrying_guard(stage, model, SPARE_BOX)
    spare_planner = Planner(model, spare_guard)
    old_request = model.flange(old_lower[-1])
    old_leave = spare_planner.cartesian(old_lower[-1], old_request[:3, 3] - .026 * old_request[:3, 2],
                                        old_request[:3, :3], HANDLE_OPEN_M, fine=True)
    paths = {
        "old_withdraw": old_withdraw, "old_bridge": old_bridge, "old_approach": old_approach,
        "old_lift": old_lift, "old_carry": np.concatenate(old_carry), "old_lower": old_lower, "old_leave": old_leave,
    }
    paths.update(spare_transfer(stage, spare_planner, old_leave[-1], docked, open_start, pitch_deg=42., yaw_deg=20.))
    hinge = UsdPhysics.RevoluteJoint.Get(stage, SPARE_BOX + "Hinge")
    pivot = apply(docked, hinge.GetLocalPos0Attr().Get())
    return {"source_scene": str(scene), "stage_box_pose": staged.tolist(), "dock_pose": docked.tolist(),
            "primary_park_rad": arm_home(stage, ROOT + "/Robot").tolist(), "hinge_pivot_world_m": pivot.tolist(),
            "close": old_lid_plan,
            "open": spare_lid_plan, "paths": {key: value.tolist() for key, value in paths.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--lid-plan", type=Path)
    source.add_argument("--loaded-spare-from", type=Path, help="Parent M3 plan. Supply the composed six-vial USD as --scene.")
    parser.add_argument("--center-spare", action="store_true", help="Check the face-aligned six-vial grip at 25.2 mm.")
    parser.add_argument("--spare-pitch-deg", type=int, choices=(24, 38), default=38,
                        help="Use 24 for the lower-pitch centered six-vial grasp.")
    parser.add_argument("--shoulder", choices=tuple(SHOULDER_GRIPS),
                        help="Use a checked grip near the shoulder on the centered 24 degree route.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.center_spare and not args.loaded_spare_from:
        parser.error("--center-spare requires --loaded-spare-from")
    if args.spare_pitch_deg == 24 and not args.center_spare:
        parser.error("The 24 degree spare grasp requires --center-spare")
    if args.shoulder and args.spare_pitch_deg != 24:
        parser.error("--shoulder requires --spare-pitch-deg 24")
    if args.loaded_spare_from:
        plan = plan_loaded_spare(args.scene, json.loads(args.loaded_spare_from.read_bytes()),
                                 center_spare=args.center_spare, pitch_deg=args.spare_pitch_deg, shoulder=args.shoulder)
    else:
        plan = plan_exchange(args.scene, json.loads(args.lid_plan.read_bytes()))
    with args.output.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
