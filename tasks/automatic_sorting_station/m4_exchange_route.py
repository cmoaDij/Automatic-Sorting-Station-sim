"""Bind checked sorting routes around the preinstalled M3 box handle."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from m2_layout import PROJECT, ROOT, overview_catalog, positions
from m4_curriculum import NOMINAL_SORT, PICKUP_SCENE, SORT_ROUTES


SOURCE = "/World/Tubes/Rack_A_R06_C05"
DEVELOPMENT_FIXTURE = "af6-ag6-empty"
_DEVELOPMENT_MANIFEST = Path(__file__).with_name("plans") / "m4_af6_ag6_empty.json"
_DEVELOPMENT_MANIFEST_SHA256 = "2c31731337b34a88d53aaebac0905dbde148db3b54bf6a72b9415850b5403560"


def _read_pinned(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"The registered exchange fixture input changed: {path}")
    return data


def load_development_exchange_route(args, options):
    """Authorize the native inputs of the tested empty A/F6 to A/G6 work order."""
    from simulation.config import QR_DECODER

    binding = json.loads(_read_pinned(_DEVELOPMENT_MANIFEST, _DEVELOPMENT_MANIFEST_SHA256))
    assets = binding["assets"]
    job = f"{args.contact_rack}/{args.contact_slot}", options.destination
    if (job != (binding["source"], binding["destination"]) or args.lift_only or options.m4_exchange_vials
            or (args.envs, args.render_scale, args.hold_seconds) != (1, 1, 0.5)
            or args.max_velocity_iterations is not None or options.m4_side_light != "reference"
            or options.scan_frames != 24 or options.scan_offset is not None or any(options.m4_heatmap_bias_mm)):
        raise ValueError("The A/F6 exchange fixture requires its single reference-light empty development work order")

    for name, supplied in (("scene", args.scene), ("overview", args.overview_catalog),
                           ("exchange_plan", options.m4_exchange_plan), ("route", args.grip_routes),
                           ("decoder", QR_DECODER)):
        if supplied is None or supplied.resolve() != (PROJECT / assets[name]["path"]).resolve():
            raise ValueError(f"The A/F6 exchange fixture requires its registered {name}")
    inputs = {name: _read_pinned(PROJECT / asset["path"], asset["sha256"]) for name, asset in assets.items()}
    if not options.m4_zero_residual:
        for skill, actor in (("pick", options.m4_pick_actor), ("place", options.m4_place_actor)):
            if actor is None:
                raise ValueError("The A/F6 exchange fixture requires both tested actors or the zero-residual control")
            _read_pinned(actor, binding["actors_sha256"][skill])

    [route] = json.loads(inputs["route"])
    transit, sort = route["exchange_transit"], route["sort_qualification"]
    if (binding["scope"] != "development" or (sort["source"], sort["destination"]) != job
            or sort["expected_qr"] != binding["expected_qr"] or transit["registered_load"] != binding["load"]
            or transit["scene_sha256"] != binding["composed_scene_sha256"]
            or transit["geometry_report_sha256"] != assets["sort_geometry"]["sha256"]
            or transit["survey_geometry_sha256"] != assets["survey"]["sha256"]
            or transit["exchange_plan_sha256"] != assets["exchange_plan"]["sha256"]):
        raise ValueError("The A/F6 exchange route differs from its registered scene and geometry proofs")
    return route


def _measured_payload(model, sample, orientation):
    rotation, _ = Rotation.align_vectors([sample["tube_axis"]], [orientation[:, 2]])
    tube = np.eye(4)
    tube[:3, :3] = rotation.as_matrix() @ orientation
    tube[:3, 3] = sample["tube_world_xyz_m"]
    return np.linalg.solve(model.flange(sample["q_rad"]), tube)


def _bridge(model, guard, outbound, width, payload):
    """Keep the recorded upward clearance and the scanner-side goal of the horizontal transit."""
    from m3_exchange_plan import checked_joints
    from motion import MotionError, Planner

    obstruction = [(i, pair) for i, q in enumerate(outbound)
                   if (pair := guard.first_collision(q, width, holding=payload))]
    if not obstruction or any(not any("/CarryHandle/" in part for part in pair) for _, pair in obstruction):
        raise MotionError("Expected only the box-handle obstruction on the registered outbound path")
    # Leave the handle's collision interval with the recorded 8-point lead-in and exit.
    start, end = obstruction[0][0] - 8, obstruction[-1][0] + 8
    if start < 1 or end >= len(outbound):
        raise MotionError("The obstruction reaches a fixed lift or scanner endpoint")
    first, last = outbound[start], outbound[end]
    frm, to = model.flange(first), model.flange(last)
    corner = np.array([frm[0, 3], to[1, 3], frm[2, 3]])
    planner = Planner(model, guard)
    side = planner.cartesian(first, corner, frm[:3, :3], width, holding=payload)
    along = planner.cartesian(side[-1], to[:3, 3], to[:3, :3], width, holding=payload)
    end_match = planner.joint(along[-1], last, width, holding=payload)
    replacement = np.vstack((side, along[1:], end_match[1:]))
    checked_joints(model, replacement)
    repaired = np.vstack((outbound[:start], replacement, outbound[end + 1:]))
    return repaired, replacement, (start, end), obstruction, corner


def build_exchange_sort_route(scene, *, route_path=PROJECT / SORT_ROUTES, sort_report=PROJECT / NOMINAL_SORT):
    """Verify a measured-payload detour and serialize a route for the normal M2 sort entry point."""
    from m2_pick import dense_scene
    from m3_exchange_plan import checked_joints, join
    from motion import Planner, pose
    from piper_eaik import AnalyticPiper
    from pxr import Usd

    stage = Usd.Stage.Open(str(scene.resolve(strict=True)))
    model = AnalyticPiper(stage)
    [route] = json.loads(route_path.read_text())
    report = json.loads(sort_report.read_text())
    if (route["rack"], route["slot"], report["source"], report["destination"], report["status"]) != (
            "A", "F5", "A/F5", "A/G5", "placed_verified"):
        raise ValueError("The repair requires the registered A/F5 pickup and its verified A/G5 sort")
    samples = {row["phase"]: row["sample"] for row in report["phases"] if "sample" in row}
    stops = {row["phase"]: row["stop"] for row in route["observation_moves"]}
    scanner = stops["scanner_entry"]
    heading = stops["scanner_heading_restored"]
    back = stops["back_above_source_slot"]
    prior = np.asarray(route["return_path"])
    outbound = prior[:scanner + 1]
    if not np.allclose(outbound[::-1], prior[heading:back + 1]):
        raise ValueError("The reference scanner approach and return differ")

    guard, _, _ = dense_scene(stage, model, positions(stage), SOURCE, full_stock=False)
    guard.target_box = ROOT + "/Box_A"
    guard.source_floor = guard.target_box + "/SlotFloor"
    width = model.opening(route["closed_gap_m"])
    pickup_sample = samples["lift_verified"]
    payload = _measured_payload(model, pickup_sample, pose(stage, SOURCE)[:3, :3])
    repaired, replacement, (start, end), obstruction, corner = _bridge(model, guard, outbound, width, payload)
    planner = Planner(model, guard)

    # The normal M2 runner computes axial presentation from the live payload.
    # Screen the registered observed presentation and its reverse as a CAD reference.
    scan_sample = samples["read_verified"]
    scan_pose = model.flange(scan_sample["q_rad"])
    held_at_scan = (scan_pose @ payload)[:3, :3]
    returned_payload = _measured_payload(model, scan_sample, held_at_scan)
    presentation = planner.cartesian(repaired[-1], scan_pose[:3, 3], scan_pose[:3, :3], width, holding=payload)
    terminal = planner.joint(presentation[-1], scan_sample["q_rad"], width, holding=payload)
    presentation = np.vstack((presentation, terminal[1:]))
    checked_joints(model, presentation)
    for q in presentation[::-1]:
        guard.require_clear(q, width, holding=returned_payload)

    # Check both directions and the reference scanner sweep with the same CAD model.
    scanner_sweep = prior[scanner + 1:heading + 1]
    for path, held in ((repaired, payload), (prior[scanner:heading + 1], payload), (repaired[::-1], returned_payload)):
        for a, b in zip(path[:-1], path[1:], strict=True):
            count = max(1, int(np.ceil(np.max(np.abs(b - a)) / .007)))
            samples = np.linspace(a, b, count + 1)[1:]
            checked_joints(model, samples)
            for q in samples:
                guard.require_clear(q, width, holding=held)

    open_width = model.opening(route["entry_gap_m"])
    survey = next(row["q"] for row in overview_catalog(PROJECT / PICKUP_SCENE, None)
                  if row["light"] == "reference" and row["passed"] and row["visible_slots"] == 200)
    survey_q = np.asarray(survey)
    survey_path = join(planner, survey_q, np.asarray(route["pregrasp_joints"]), open_width, survey_q)
    route["survey_to_pick"] = survey_path.tolist()

    delta = len(repaired) - len(outbound)
    route["return_path"] = np.vstack((repaired, scanner_sweep, repaired[-2::-1], prior[back + 1:])).tolist()
    route["observation_moves"] = [{**view, "stop": view["stop"] + delta * (1 + (view["stop"] > heading))}
                                   for view in route["observation_moves"]]

    def travel(path):
        tip = np.asarray([(model.flange(q) @ payload)[:3, 3] for q in path])
        return float(np.linalg.norm(np.diff(tip, axis=0), axis=1).sum())

    poses = Rotation.from_matrix(np.asarray([(model.flange(q) @ payload)[:3, :3] for q in replacement]))
    route["exchange_transit"] = {
        "status": "cad_route_verified",
        "scene": str(scene.resolve()), "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
        "reference_route": str(route_path.resolve()), "reference_sort": str(sort_report.resolve()),
        "reference_obstruction_samples": len(obstruction), "reference_replaced_indices": [start, end],
        "detour_corner_m": corner.tolist(), "detour_samples": len(replacement),
        "reference_segment_payload_travel_m": travel(outbound[start:end + 1]),
        "detour_payload_travel_m": travel(replacement),
        "detour_peak_payload_rotation_deg": float(np.rad2deg((poses[0].inv() * poses).magnitude().max())),
        "configuration_checks": guard.checked, "survey_to_pick_checks": len(survey_path),
        "physics_validation": "pending",
    }
    return [route]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="Exchange-authored USD from M3 create_exchange_scene")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    routes = build_exchange_sort_route(args.scene)
    with args.output.open("x") as output:
        json.dump(routes, output, indent=2, allow_nan=False)
        output.write("\n")
