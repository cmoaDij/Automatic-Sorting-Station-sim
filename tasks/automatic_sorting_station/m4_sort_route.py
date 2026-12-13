"""Check an ordered sort on the original 11.8 mm authored station."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from m2_layout import INSTALLATIONS, PROJECT, ROOT, SLOTS, overview_catalog, positions
from m2_sort import tube_path
from m2_sort_batch import SCAN_OFFSETS
from m4_curriculum import M2, PICKUP_SCENE, SORT_ROUTES, evidence, load_pickup_route
from m4_place_inventory import (
    DENSE_DESTINATION,
    SPARSE_DESTINATION,
    VACATE_TARGET_ONLY,
    author_placement_inventory,
)
from scipy.spatial.transform import Rotation

SOURCE, DESTINATION = "A/F6", "A/G6"
READER_ARCHIVE = M2 / "short_checks_20261210/scanner/scanner_slots.json"


def _check_path(model, guard, nodes, width, payload=None):
    from m3_exchange_plan import checked_joints

    for a, b in itertools.pairwise(nodes):
        count = max(1, int(np.ceil(np.max(np.abs(b - a)) / .007)))
        segment = np.linspace(a, b, count + 1)[1:]
        checked_joints(model, segment)
        for q in segment:
            guard.require_clear(q, width, holding=payload)


def build_neighbor_sort_route(scene=PROJECT / PICKUP_SCENE, *, source=SOURCE, destination=DESTINATION,
                              vacancy_output=None, inventory_mode=VACATE_TARGET_ONLY, cousin_route=None, cousin_probe=None,
                              survey_catalog=None, scanner_departure=None):
    """Compose a qualified pickup, the shared scanner corridor and a checked CAD seat."""
    from m2_pick import dense_scene
    from m2_seated_height import top
    from m2_verify_pick import replay
    from m3_exchange_plan import checked_joints
    from motion import MotionError, Planner, pose
    from piper_eaik import AnalyticPiper
    from pxr import Usd

    by_address = {f"{slot[0]}/{slot[3]}": (index, slot) for index, slot in enumerate(SLOTS)}
    if source not in by_address or destination not in by_address or source == destination:
        raise ValueError("Choose distinct registered source and destination addresses")
    if inventory_mode != VACATE_TARGET_ONLY and vacancy_output is None:
        raise ValueError("A dense or sparse destination requires a fresh placement fixture directory")
    qualification = evidence()["pickup_routes"].get(source)
    if qualification is None:
        raise ValueError(f"No qualified native pickup at {source}")
    scene = scene.resolve(strict=True)
    reference_scene = (PROJECT / qualification["scene"]).resolve()
    translated_pickup = {}
    if cousin_route is not None or cousin_probe is not None:
        from m4_train import cousin_qualification

        if cousin_route is None or cousin_probe is None:
            raise ValueError("A translated sort needs an exact pickup route and a native probe on the authored stock")
        route_data = cousin_route.read_bytes()
        [plan] = json.loads(route_data)
        cousin = plan["m4_cousin"]
        installation = cousin["installation"]
        if (installation not in INSTALLATIONS or installation == "observed"
                or cousin["qualification"] != "geometry_only"
                or scene != reference_scene.with_name(f"{installation}.usda").resolve()
                or scene != (PROJECT / cousin["scene"]).resolve()
                or cousin["scene_sha256"] != hashlib.sha256(scene.read_bytes()).hexdigest()
                or cousin["reference_route_sha256"] != qualification["route_sha256"]
                or f"{plan['rack']}/{plan['slot']}" != source
                or not (plan["pick_lift_path"] and plan["fine_replay"]["passed"])):
            raise ValueError(f"The translated pickup route differs from the registered source or scene at {source}")
        translated_pickup = {
            "translated_pickup": {
                "route": str(cousin_route.resolve()),
                "route_file_sha256": hashlib.sha256(route_data).hexdigest(),
                "native_probe": str(cousin_probe.resolve()),
                "native_probe_sha256": cousin_qualification(cousin_probe, plan, scene=scene, light="reference"),
            }
        }
    elif scene != reference_scene:
        raise ValueError(f"Use the 11.8 mm authored stock from the qualified pickup at {source}")
    else:
        plan = load_pickup_route(qualification)
    survey_scene = scene
    if vacancy_output is not None:
        fixture = author_placement_inventory(vacancy_output, source, destination, mode=inventory_mode, base_scene=scene)
        scene = Path(fixture["scene"])
    source_index, source_slot = by_address[source]
    dest_index, dest_slot = by_address[destination]
    source_path, dest_path = tube_path(source_slot), tube_path(dest_slot)
    stage = Usd.Stage.Open(str(scene))
    source_prim, dest_prim = (stage.GetPrimAtPath(path) for path in (source_path, dest_path))
    if not source_prim or not source_prim.IsActive() or (dest_prim and dest_prim.IsActive()):
        raise ValueError(f"The authored source {source} must be occupied and destination {destination} vacant")
    code = source_prim.GetAttribute("tube:qrPayload").Get()
    reader_path = PROJECT / READER_ARCHIVE
    reader = next(row for row in json.loads(reader_path.read_text())
                  if f"{row['rack']}/{row['slot']}" == source)
    if not (code and reader["authored_occupant"] and reader["vial"] == source_path
            and reader["matched"] and reader["decoded"] == code):
        raise ValueError(f"The source {source} has no matching staged raw reader result")

    model = AnalyticPiper(stage)
    cells = positions(stage)
    source_pose = pose(stage, source_path)
    guard, _, _ = dense_scene(stage, model, cells, source_path, full_stock=False)
    source_box = f"{ROOT}/Box_{source_slot[0]}"
    destination_box = f"{ROOT}/Box_{dest_slot[0]}"
    guard.target_box = source_box
    guard.source_floor = source_box + "/SlotFloor"
    guard.seated_depth_m = cells[source_index, 2] - source_pose[2, 3]
    pickup = replay(model, guard, cells[source_index], plan)
    if not pickup["passed"]:
        raise MotionError(f"The archived pickup is blocked in authored stock: {pickup['reason']}")
    payload = np.linalg.solve(model.flange(plan["grasp_joints"]), source_pose)
    width = model.opening(plan["closed_gap_m"])
    opening = model.opening(plan["entry_gap_m"])
    planner = Planner(model, guard)
    overview = next(row for row in overview_catalog(survey_scene, survey_catalog)
                    if row["light"] == "reference" and row["passed"] and row["visible_slots"] == 200)
    survey = np.asarray(overview["q"])
    survey_path = planner.joint(survey, np.asarray(plan["pregrasp_joints"]), opening)
    checked_joints(model, survey_path)

    reference_path = PROJECT / SORT_ROUTES
    [reference] = json.loads(reference_path.read_text())
    scanner_stop = next(view["stop"] for view in reference["observation_moves"] if view["phase"] == "scanner_entry")
    reference_outbound = np.asarray(reference["return_path"][:scanner_stop + 1])
    ref_frames = np.asarray([model.flange(q) for q in reference_outbound])
    upright = np.flatnonzero(np.linalg.norm(ref_frames[:, :2, 3] - ref_frames[0, :2, 3], axis=1) <= .0005)
    clearance_index = int(upright[np.argmax(ref_frames[upright, 2, 3])])
    lift_q = np.asarray(plan["lift_joints"])
    lift = model.flange(lift_q)
    clearance = ref_frames[clearance_index, 2, 3]
    departure = {}
    if scanner_departure is None:
        upward = planner.cartesian(lift_q, np.r_[lift[:2, 3], clearance], lift[:3, :3], width, holding=payload)
    else:
        # A vertical extension can exceed joint 4 travel at the far side of the rack.
        # Recheck the local oblique exit against the actual carried vial and stock.
        data = scanner_departure.read_bytes()
        [local] = json.loads(data)
        if (f"{local['rack']}/{local['slot']}" != source or local["return_path"][0] != plan["lift_joints"]
                or local["closed_gap_m"] != plan["closed_gap_m"]):
            raise ValueError("The scanner departure must start at this source's qualified lift")
        entry = next(row["stop"] for row in local["observation_moves"] if row["phase"] == "scanner_entry")
        path = np.asarray(local["return_path"][:entry + 1], dtype=float)
        low, high = model.limits.T
        if path.shape != (entry + 1, len(lift_q)) or not np.all((low <= path) & (path <= high)):
            raise ValueError("The external scanner departure contains invalid joint positions")
        end = next((i for i, q in enumerate(path) if model.flange(q)[2, 3] >= clearance), None)
        if end is None:
            raise MotionError("The local scanner departure does not reach the shared corridor height")
        upward = path[:end + 1]
        departure["scanner_departure"] = {
            "route": str(scanner_departure.resolve()), "route_sha256": hashlib.sha256(data).hexdigest(),
            "end": end, "reference_clearance_index": clearance_index,
        }
    lateral = planner.joint(upward[-1], reference_outbound[clearance_index], width, holding=payload)
    outbound = np.vstack((upward, lateral[1:], reference_outbound[clearance_index + 1:]))
    rack_clear = len(upward) - 1 if not departure else len(upward) + len(lateral) - 2
    _check_path(model, guard, outbound, width, payload)

    scanner_path = ROOT + "/BarcodeScanner"
    reader_frame = pose(stage, scanner_path + "/ReadingView")
    distance = stage.GetAttributeAtPath(scanner_path + ".scanner:workingDistanceM").Get()
    at_entry = model.flange(outbound[-1])
    band = np.linalg.solve(reader_frame, at_entry @ payload) @ [0., 0., .0172, 1.]
    advance = max(0., -band[2] - distance - .015)
    reader_point = at_entry[:3, 3] + advance * reader_frame[:3, 2]
    presentation = planner.cartesian(outbound[-1], reader_point, at_entry[:3, :3], width, holding=payload)
    checked_joints(model, presentation)
    reader_q = presentation[-1]
    for angle in SCAN_OFFSETS:
        scan_q = reader_q + np.array([0, 0, 0, 0, 0, np.deg2rad(angle)])
        low, high = model.limits.T
        if np.any(scan_q < low) or np.any(scan_q > high):
            raise MotionError(f"Scanner offset {angle}° exceeds joint limits")
        _check_path(model, guard, np.vstack((reader_q, scan_q)), width, payload)
    back = np.vstack((presentation[::-1], outbound[rack_clear:-1][::-1]))
    _check_path(model, guard, back, width, payload)

    guard.target_box = destination_box
    box = pose(stage, destination_box)
    floor_height = top(stage, destination_box + "/SlotFloor")
    cell = cells[dest_index]
    near = model.flange(back[-1])
    carried = near @ payload
    hover = near[:3, 3] + np.r_[cell[:2] - carried[:2, 3], 0.]
    transfer = planner.cartesian(back[-1], hover, near[:3, :3], width, holding=payload)
    up = box[:3, 2]
    correction, _ = Rotation.align_vectors(up[None], carried[:3, 2][None])
    adjusted = correction.as_matrix() @ near[:3, :3]
    high = np.r_[cell[:2], carried[2, 3]]
    above = model.solve(high - adjusted @ payload[:3, 3], adjusted, transfer[-1])
    align = planner.joint(transfer[-1], above, width, holding=payload)
    mouth = np.r_[cell[:2], cell[2] + .002] - adjusted @ payload[:3, 3]
    enter = planner.cartesian(above, mouth, adjusted, width, holding=payload)
    release_position = np.r_[cell[:2], floor_height + .002]
    lower = planner.cartesian(enter[-1], release_position - adjusted @ payload[:3, 3],
                             adjusted, width, fine=True, holding=payload)
    checked_joints(model, np.vstack((transfer, align, enter, lower)))
    for gap in np.linspace(width, opening, 9):
        guard.require_clear(lower[-1], gap, holding=payload)
    seated = model.flange(lower[-1]) @ payload
    seated[2, 3] = floor_height
    stock = {shape.owner: pose(stage, shape.owner) for shape in guard.tubes}
    guard.update_tubes({**stock, source_path: seated})
    withdraw = planner.cartesian(lower[-1], model.flange(above)[:3, 3], adjusted, opening)
    checked_joints(model, withdraw)

    # The live runner uses scanner_entry and reverses the outbound from there
    # after its own fresh scan. The remaining clips document the checked geometry.
    nominal_return = np.vstack((outbound, outbound[rack_clear:-1][::-1]))
    stops = [{"phase": "scanner_entry", "stop": len(outbound) - 1},
             {"phase": "back_above_transfer" if departure else "back_above_source_slot", "stop": len(nominal_return) - 1}]
    return [{
        **plan, "return_path": nominal_return.tolist(), "observation_moves": stops,
        "survey_to_pick": survey_path.tolist(),
        "sort_qualification": {
            "status": "cad_route_verified", "source": source, "destination": destination,
            "scene": str(scene), "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
            "expected_qr": code, "pickup_qualification": qualification,
            "reference_route": str(reference_path.relative_to(PROJECT)),
            "independent_reader_evidence": str(READER_ARCHIVE), "raw_reader_attempts": reader["attempts"],
            "source_pickup_cad_checks": pickup["configuration_checks"], "total_cad_checks": guard.checked,
            "rack_clearance_index": rack_clear, "scanner_advance_m": advance, **departure,
            "reader_presentation_joints_rad": presentation.tolist(),
            "destination_approach_joints_rad": np.vstack((transfer, align[1:], enter[1:], lower[1:])).tolist(),
            "destination_withdrawal_joints_rad": withdraw.tolist(),
            "release_above_floor_m": .002, "continuous_physics": "pending",
            **translated_pickup,
            **({"placement_fixture_receipt": str(scene.with_name("inventory.json"))}
               if vacancy_output is not None else {}),
            **({"survey_catalog": str(survey_catalog.resolve()),
                "survey_catalog_sha256": hashlib.sha256(survey_catalog.read_bytes()).hexdigest()}
               if survey_catalog else {}),
        },
    }]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=PROJECT / PICKUP_SCENE)
    parser.add_argument("--source", default=SOURCE, metavar="RACK/SLOT")
    parser.add_argument("--destination", default=DESTINATION, metavar="RACK/SLOT")
    parser.add_argument("--vacate-destination", type=Path, metavar="FIXTURE_DIR",
                        help="Derive a checked scene with only the destination vial removed")
    stock_mode = parser.add_mutually_exclusive_group()
    stock_mode.add_argument("--sparse-destination", dest="inventory_mode", action="store_const", const=SPARSE_DESTINATION,
                            help="Remove the destination's neighbors in the new checked fixture")
    stock_mode.add_argument("--dense-destination", dest="inventory_mode", action="store_const", const=DENSE_DESTINATION,
                            help="Fill the destination's neighboring cells in the new checked fixture")
    parser.set_defaults(inventory_mode=VACATE_TARGET_ONLY)
    parser.add_argument("--cousin-route", type=Path, help="Exact checked pickup route for the translated scene")
    parser.add_argument("--cousin-qualification", type=Path, help="Passing native probe for the translated pickup")
    parser.add_argument("--overview-catalog", type=Path, help="Use the archived overview selected for the live scene")
    parser.add_argument("--scanner-departure", type=Path,
                        help="Check a source-specific scanner exit up to the shared return corridor")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    route = build_neighbor_sort_route(args.scene, source=args.source, destination=args.destination,
                                      vacancy_output=args.vacate_destination, inventory_mode=args.inventory_mode,
                                      cousin_route=args.cousin_route, cousin_probe=args.cousin_qualification,
                                      survey_catalog=args.overview_catalog, scanner_departure=args.scanner_departure)
    with args.output.open("x") as stream:
        json.dump(route, stream, indent=2, allow_nan=False)
        stream.write("\n")
