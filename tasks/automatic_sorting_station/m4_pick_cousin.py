"""Reproject and check a registered local pickup on a translated M2 installation."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from m2_layout import INSTALLATIONS, PROJECT, RESTING_GAP_M, ROOT, SLOTS, positions, support_depths
from m4_curriculum import PICKUP_SCENE, digest, evidence, load_pickup_route
from simulation.results import write_json


def _recover_ik(plan, model, guard, cell, nominal, nominal_cell, displacement):
    """Try the screened base yaw and TCP roll families after a translated IK miss."""
    from m2_pick import pickup
    from m2_verify_pick import replay
    from m3_exchange_plan import checked_joints
    from motion import MotionError
    from scipy.spatial.transform import Rotation

    foot = nominal_cell - [0, 0, guard.seated_depth_m]
    held = np.linalg.solve(nominal.flange(plan["grasp_joints"]), np.r_[foot, 1])

    def rotate(path, seed, rotation):
        joints = []
        for q in path:
            flange = nominal.flange(q)
            base = (flange @ held)[:3] + displacement
            attitude = rotation @ flange[:3, :3]
            seed = model.solve(base - attitude @ held[:3], attitude, seed)
            joints.append(seed.tolist())
        return joints

    for yaw in (0.5, -0.5, 1., -1., 2., -2., 4., -4.):
        rotation = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        try:
            descent = rotate(plan["descent"], np.asarray(plan["pregrasp_joints"]), rotation)
            lift = [descent[-1], *rotate(plan["lift"][1:], np.asarray(descent[-1]), rotation)]
            checked_joints(model, descent + lift)
        except MotionError:
            continue
        candidate = plan | dict(descent=descent, lift=lift, pregrasp_joints=descent[0],
                                grasp_joints=descent[-1], lift_joints=lift[-1])
        result = replay(model, guard, cell, candidate)
        if result["passed"]:
            candidate["fine_replay"] = result
            return candidate, {"pivot": "vial base", "axis_world": "z", "delta_deg": yaw}

    # Tilting about the base displaces the pads at the cap. Rebuild a vertical
    # pickup about its centered TCP to preserve the pinch point and lift height.
    if plan["roll_deg"] == plan["tilt_deg"] == 0 and not any(plan["offset_tool_mm"]):
        hints = [plan | {"roll_deg": angle} for angle in (0.25, 0.5, 1.)]
        candidate = pickup(model, guard, cell, np.asarray(plan["grasp_joints"]), hints=hints, hints_only=True)
        if candidate["pick_lift_path"]:
            checked_joints(model, candidate["descent"] + candidate["lift"])
            return plan | candidate, {"pivot": "registered gripper TCP", "axis_world": "x",
                                      "delta_deg": candidate["roll_deg"]}
    return None


def isolated_grips(stage, model, routes, hints):
    """Replay alternate grasps with the exact nine-body sparse reset used by LivePickup."""
    from m2_pick import dense_scene, pickup
    from m2_seated_height import top
    from m3_exchange_plan import checked_joints
    from m4_inventory import SLOT_INDEX, local_spawn
    from motion import MotionError

    eligible = {f"{r['rack']}/{r['slot']}": r for r in routes if r["pick_lift_path"]}
    if not hints.keys() <= eligible.keys():
        raise ValueError("An isolated grip requires a checked translated dense parent")
    # This stage belongs to the CAD generator. Retire distant stock in its
    # session layer only, after the dense replay has completed.
    stage.SetEditTarget(stage.GetSessionLayer())
    inventory = sorted((p for p in stage.GetPrimAtPath("/World/Tubes").GetChildren()
                        if p.GetName().startswith("Rack_")), key=lambda p: p.GetName())
    for prim in inventory[9:]:
        prim.SetActive(False)
    leaves = tuple(p.GetName() for p in inventory[:9])
    cells = positions(stage)
    floors = {rack: top(stage, f"{ROOT}/Box_{rack}/SlotFloor") for rack in "AB"}
    depths = support_depths(stage)
    guard, stock, _ = dense_scene(stage, model, cells, f"/World/Tubes/{leaves[0]}")
    result = {}
    for address, hint in hints.items():
        parent = eligible[address]
        rack = parent["rack"]
        case = dict(kind="pick", source=address, load="sparse", pickup_qualification={"address": address})
        xyz, _ = local_spawn([case], cells, floors, leaves)
        for leaf, pos in zip(leaves, xyz[0], strict=True):
            pose = np.eye(4)
            pose[:3, 3] = pos
            stock[f"/World/Tubes/{leaf}"] = pose
        guard.update_tubes(stock)
        guard.seated_depth_m = depths[rack] - RESTING_GAP_M
        guard.target_box = ROOT + "/Box_" + rack
        route = pickup(model, guard, cells[SLOT_INDEX[address]], np.asarray(parent["grasp_joints"]),
                       hints=[hint], hints_only=True)
        if not route["pick_lift_path"]:
            raise MotionError(f"Isolated pickup failed at {address} with {route['last_failure']}")
        checked_joints(model, route["descent"] + route["lift"])
        for key in ("rack", "slot", "pickup_effort_limit_n", "lift_time_scale"):
            if key in parent:
                route[key] = parent[key]
        model.padded_jaw.check_route(route)
        route["m4_cousin"] = parent["m4_cousin"] | {
            "qualification": "isolated_geometry_only", "parent_sha256": digest(parent),
        }
        result[address] = route
    return result


def translated_routes(installation, addresses, *, isolated_hints=None):
    from m2_pick import dense_scene
    from m2_verify_pick import replay
    from m3_exchange_plan import checked_joints
    from motion import MotionError
    from piper_eaik import AnalyticPiper
    from pxr import Usd

    if installation not in INSTALLATIONS or installation == "observed":
        raise ValueError("Select one of the registered translated installations.")
    reference = PROJECT / PICKUP_SCENE
    scene = reference.with_name(f"{installation}.usda")
    nominal = Usd.Stage.Open(str(reference))
    shifted = Usd.Stage.Open(str(scene))
    nominal_model, shifted_model = AnalyticPiper(nominal), AnalyticPiper(shifted)
    cells = positions(shifted)
    nominal_cells = positions(nominal)
    offsets = cells - nominal_cells
    offset = np.asarray([*INSTALLATIONS[installation], 0.0])
    if not np.allclose(offsets, offset):
        raise ValueError(f"The authored slot displacement differs from {installation}.")
    parents = evidence()
    scene_sha = hashlib.sha256(scene.read_bytes()).hexdigest()
    collision, _, set_stock = dense_scene(shifted, shifted_model, cells, "/World/Tubes/Rack_A_R01_C01")

    def translate(path):
        previous = np.asarray(path[0])
        joints = []
        for sample in path:
            flange = nominal_model.flange(sample)
            previous = shifted_model.solve(flange[:3, 3] + offset, flange[:3, :3], previous)
            joints.append(previous.tolist())
        checked_joints(shifted_model, joints)
        return joints

    removed = {"fine_replay", "qualification_source", "gpu_kinematics_pass", "max_joint_jump_rad",
               "max_position_error_m", "max_orientation_error_rad", "max_jacobian_condition"}
    routes, rows = [], []
    for slot, (rack, _, _, label) in enumerate(SLOTS):
        address = f"{rack}/{label}"
        if address not in addresses:
            continue
        qualification = parents["pickup_routes"].get(address)
        if not qualification:
            rows.append({"address": address, "status": "unqualified_nominal_route"})
            continue
        original = load_pickup_route(qualification)
        route = {key: value for key, value in original.items() if key not in removed}
        set_stock(slot)
        collision.target_box = ROOT + "/Box_" + rack
        displacement = offsets[slot]
        adjustment = None
        try:
            descent = translate(original["descent"])
            lift = [descent[-1], *translate(original["lift"])[1:]]
            checked_joints(shifted_model, lift)
        except MotionError as error:
            recovered = _recover_ik(route, shifted_model, collision, cells[slot], nominal_model,
                                    nominal_cells[slot], displacement)
            if recovered is None:
                rows.append({"address": address, "status": "translated_ik_blocked", "reason": str(error)})
                continue
            route, adjustment = recovered
            if adjustment["pivot"] == "registered gripper TCP":
                # The rebuilt TCP routes bind the registered installation offset.
                displacement = offset
        else:
            route.update(descent=descent, lift=lift, pregrasp_joints=descent[0], grasp_joints=descent[-1],
                         lift_joints=lift[-1])
            route["fine_replay"] = replay(shifted_model, collision, cells[slot], route)
        replayed = route["fine_replay"]
        route["pick_lift_path"] = replayed["passed"]
        route["m4_cousin"] = {"installation": installation, "scene": str(scene.relative_to(PROJECT)),
                               "scene_sha256": scene_sha, "reference_route_sha256": qualification["route_sha256"],
                               "offset_mm": (displacement * 1e3).tolist(), "qualification": "geometry_only"}
        if adjustment:
            route["m4_cousin"]["pose_adjustment"] = adjustment
        rows.append({"address": address, "status": "geometry_verified" if replayed["passed"] else "collision_blocked",
                     **replayed})
        routes.append(route)
    if isolated_hints:
        alternatives = isolated_grips(shifted, shifted_model, routes, isolated_hints)
        for row in rows:
            if row["address"] in alternatives:
                row["isolated_route"] = alternatives[row["address"]]
    report = {"installation": installation, "scene": str(scene.relative_to(PROJECT)), "scene_sha256": scene_sha,
              "stock": "dense CAD screen", "physical_admission": False, "counts": dict(Counter(row["status"] for row in rows)),
              "source_evidence_sha256": parents["inputs"], "rows": rows}
    return routes, report


def translated_pickup(installation, address):
    from motion import MotionError

    routes, report = translated_routes(installation, {address})
    if not routes:
        [row] = report["rows"]
        raise MotionError(row.get("reason", f"No qualified nominal route for {address}"))
    [route] = routes
    return route


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installation", choices=tuple(key for key in INSTALLATIONS if key != "observed"),
                        required=True)
    address_scope = parser.add_mutually_exclusive_group(required=True)
    addresses = tuple(f"{rack}/{label}" for rack, _, _, label in SLOTS)
    address_scope.add_argument("--address", choices=addresses)
    address_scope.add_argument("--all-addresses", action="store_true",
                               help="Screen both racks and keep every blocked row in the report")
    parser.add_argument("--isolated-hints", type=Path,
                        help="JSON pickup poses keyed by address, checked separately for the single-vial reset")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.isolated_hints and not args.all_addresses:
        parser.error("--isolated-hints requires --all-addresses to keep the dense and sparse paths separate")
    if args.all_addresses:
        hints = json.loads(args.isolated_hints.read_bytes()) if args.isolated_hints else None
        routes, report = translated_routes(args.installation, set(addresses), isolated_hints=hints)
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / "routes.json", [row for row in routes if row["pick_lift_path"]])
        write_json(args.output / "report.json", report)
        print(report["counts"])
        raise SystemExit(0)
    route = translated_pickup(args.installation, args.address)
    with args.output.open("x") as stream:
        json.dump([route], stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(route["fine_replay"])
    raise SystemExit(0 if route["pick_lift_path"] else 1)
