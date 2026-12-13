"""Screen authored destination geometry from the measured A/F5 scanner-return grasp."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from m2_layout import PROJECT, ROOT, SLOTS, positions
from m2_sort import tube_path
from m4_curriculum import NOMINAL_DESTINATION, NOMINAL_SORT, NOMINAL_SOURCE, PICKUP_SCENE, SORT_ROUTES
from m4_exchange_route import _measured_payload
from m4_place_inventory import SPARSE_DESTINATION, VACATE_TARGET_ONLY, VIAL_PATHS, vacant_addresses


ADDRESSES = tuple(f"{rack}/{address}" for rack, _, _, address in SLOTS)
RELEASE_HEIGHT_M = .002
JACOBIAN_LIMIT = 30.


def screen_grid(addresses=ADDRESSES, *, vacant_destinations=False, sparse_destinations=False):
    """Check the direct placement path from the measured A/F5 scanner return."""
    from m2_pick import dense_scene
    from m2_seated_height import top
    from motion import MotionError, Planner, pose
    from piper_eaik import AnalyticPiper
    from pxr import Usd

    scene_path = PROJECT / PICKUP_SCENE
    source_data = {path: (PROJECT / path).read_bytes() for path in (NOMINAL_SORT, SORT_ROUTES)}
    report = json.loads(source_data[NOMINAL_SORT])
    [route] = json.loads(source_data[SORT_ROUTES])
    if ((report["source"], report["destination"], report["status"], report["mode"],
         report["backend"], report["physics_hz"], report["control_hz"]) !=
            (NOMINAL_SOURCE, NOMINAL_DESTINATION, "placed_verified", "continuous", "gpu-pgs", 480, 120)
            or not report["scene"].endswith("/" + str(PICKUP_SCENE))
            or f"{route['rack']}/{route['slot']}" != NOMINAL_SOURCE):
        raise ValueError("The screen requires the registered A/F5 route and its verified M3 sort")

    return_phase = next(row for row in report["phases"] if row["phase"] == "return_clear")
    sample = return_phase["sample"]
    stage = Usd.Stage.Open(str(scene_path))
    model = AnalyticPiper(stage)
    cells = positions(stage)
    source_slot = SLOTS[ADDRESSES.index(NOMINAL_SOURCE)]
    source = tube_path(source_slot)
    guard, stock, _ = dense_scene(stage, model, cells, source, full_stock=False)
    guard.source_floor = f"{ROOT}/Box_{source_slot[0]}/SlotFloor"
    planner = Planner(model, guard)
    start = np.asarray(sample["q_rad"])
    flange = model.flange(start)
    payload = _measured_payload(model, sample, pose(stage, source)[:3, :3])
    carried = flange @ payload
    closed = model.opening(route["closed_gap_m"])
    opened = model.opening(route["entry_gap_m"])
    boxes = {rack: f"{ROOT}/Box_{rack}" for rack in "AB"}
    floors = {rack: top(stage, path + "/SlotFloor") for rack, path in boxes.items()}
    up_vectors = {rack: pose(stage, path)[:3, 2] for rack, path in boxes.items()}

    rows = []
    pending = set(addresses)
    for address, slot, cell in zip(ADDRESSES, SLOTS, cells, strict=True):
        if address not in pending:
            continue
        rack = slot[0]
        row = {"address": address, "cell_world_xyz_m": cell.tolist()}
        rows.append(row)
        target = tube_path(slot)
        vary_stock = vacant_destinations or sparse_destinations
        if vary_stock and target == source:
            row.update(status="alternate_pickup_required", authored_vial_prim=target)
            continue
        active_stock = stock
        if target in stock and not vary_stock:
            row.update(status="occupied", authored_vial_prim=target)
            continue
        if vary_stock:
            mode = SPARSE_DESTINATION if sparse_destinations else VACATE_TARGET_ONLY
            removal = {VIAL_PATHS[slot] for slot in vacant_addresses(NOMINAL_SOURCE, address, mode)}
            # Park each inactive rigid body's collision model outside the workspace.
            parked = {prim: stock[prim].copy() for prim in sorted(removal & stock.keys())}
            for transform in parked.values():
                transform[2, 3] = -3.0
            active_stock = stock | parked
            row["removed_destination_vial_prim"] = target if target in stock else None
            if sparse_destinations:
                row["inactive_vial_prims"] = list(parked)
            guard.update_tubes(active_stock)

        guard.target_box = boxes[rack]
        path_counts = {}
        before = guard.checked
        peak_condition = 0.

        def check_joints(phase, path):
            nonlocal peak_condition
            for q in path:
                condition = float(np.linalg.cond(np.vstack(model.point_jacobians(q, model.flange(q)[:3, 3]))))
                if condition > JACOBIAN_LIMIT:
                    raise MotionError(f"Jacobian condition {condition:.3f} exceeds {JACOBIAN_LIMIT:g}")
                peak_condition = max(peak_condition, condition)
            path_counts[phase] = len(path)

        phase = "transfer"
        try:
            hover = flange[:3, 3] + np.r_[cell[:2] - carried[:2, 3], 0.]
            transfer = planner.cartesian(start, hover, flange[:3, :3], closed, holding=payload)
            check_joints(phase, transfer)

            phase = "upright_alignment"
            correction, _ = Rotation.align_vectors(up_vectors[rack][None], carried[:3, 2][None])
            attitude = correction.as_matrix() @ flange[:3, :3]
            flange_offset = attitude @ payload[:3, 3]
            above_xyz = np.r_[cell[:2], carried[2, 3]] - flange_offset
            above = model.solve(above_xyz, attitude, transfer[-1])
            check_joints(phase, planner.joint(transfer[-1], above, closed, holding=payload))

            phase = "mouth_approach"
            mouth = cell + [0., 0., RELEASE_HEIGHT_M] - flange_offset
            entry = planner.cartesian(above, mouth, attitude, closed, holding=payload)
            check_joints(phase, entry)

            phase = "insertion"
            release = np.r_[cell[:2], floors[rack] + RELEASE_HEIGHT_M] - flange_offset
            lower = planner.cartesian(entry[-1], release, attitude, closed, fine=True, holding=payload)
            check_joints(phase, lower)

            phase = "jaw_opening"
            for width in np.linspace(closed, opened, 9):
                guard.require_clear(lower[-1], width, holding=payload)

            phase = "withdrawal"
            seated = model.flange(lower[-1]) @ payload
            seated[2, 3] = floors[rack]
            guard.update_tubes(active_stock | {source: seated})
            try:
                withdraw = planner.cartesian(lower[-1], model.flange(above)[:3, 3], attitude, opened)
                check_joints(phase, withdraw)
            finally:
                guard.update_tubes(active_stock)
        except MotionError as error:
            row.update(status="direct_path_unreachable", blocked_phase=phase, reason=str(error))
        else:
            row.update(status="geometry_path_found", max_jacobian_condition=peak_condition)
        row.update(cad_checks=guard.checked - before, path_knots=path_counts)

    return {
        "kind": "cpu_cad_direct_placement_screen",
        "source": NOMINAL_SOURCE,
        "inputs_sha256": {str(path): hashlib.sha256(data).hexdigest() for path, data in
                          {PICKUP_SCENE: scene_path.read_bytes(), **source_data}.items()},
        "start": {"phase": return_phase["phase"], "step": return_phase["step"],
                  "joint_positions_rad": sample["q_rad"], "vial_base_world_m": sample["tube_world_xyz_m"],
                  "vial_axis_world": sample["tube_axis"], "vial_in_flange": payload.tolist()},
        "authored_stock_count": len(stock),
        "destination_inventory": ("sparse per case" if sparse_destinations else
                                  "vacant per case" if vacant_destinations else "authored"),
        "release_above_floor_m": RELEASE_HEIGHT_M,
        "physical_admission": False,
        "counts": dict(sorted(Counter(row["status"] for row in rows).items())),
        "destinations": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot", action="append", choices=ADDRESSES,
                        help="Repeat to screen selected destinations. Default is both 100-slot racks.")
    inventory = parser.add_mutually_exclusive_group()
    inventory.add_argument("--vacant-destinations", action="store_true",
                           help="Vacate each requested CAD destination while preserving the other stock.")
    inventory.add_argument("--sparse-destinations", action="store_true",
                           help="Vacate each requested CAD destination and its neighboring cells.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = screen_grid(args.slot or ADDRESSES, vacant_destinations=args.vacant_destinations,
                         sparse_destinations=args.sparse_destinations)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["counts"], sort_keys=True))
