"""Plan a checked placement approach from the measured scanner-return grasp."""

import hashlib
import json
from typing import NamedTuple

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


class PlacementTransfer(NamedTuple):
    source_pitch: np.ndarray
    transfer: np.ndarray
    coupled_alignment: np.ndarray
    attitude: np.ndarray


def checked_profile(path, project, scene, route, destination, *, source_address=None, removed_destination_vial_prim=None):
    """Bind a waypoint variant to the authored scene and registered pickup route."""
    data = path.read_bytes()
    report = json.loads(data)
    inputs = report["inputs_sha256"]
    row = report["destinations"].get(destination)
    if row is None or row["status"] != "geometry_path_found":
        raise ValueError(f"No checked placement transfer for {destination} in {path}")
    if source_address is not None and report.get("source", "A/F5") != source_address:
        raise ValueError(f"The checked placement transfer uses a different pickup source at {destination}")
    if row.get("removed_destination_vial_prim") != removed_destination_vial_prim:
        raise ValueError(f"The checked placement transfer uses different stock at {destination}")
    for source in (scene, route):
        relative = source.resolve().relative_to(project).as_posix()
        if inputs.get(relative) != hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError(f"The placement transfer uses a different input: {source}")
    profile = {
        "report_sha256": hashlib.sha256(data).hexdigest(),
        "pitch_deg": row["pitch_deg"],
        "yaw_deg": row["seat_yaw_deg"],
        "alignment_over_mouth_m": row["alignment_over_mouth_mm"] / 1000,
    }
    if "scan_offset_deg" in report.get("start", {}):
        profile["scan_offset_deg"] = report["start"]["scan_offset_deg"]
    return profile


def _vial_waypoints(start_base, end_base, start_attitude, end_attitude, flange_to_base, *, step_mm):
    endpoints = Rotation.from_matrix([start_attitude, end_attitude])
    first, last = endpoints
    angle_deg = np.rad2deg((first.inv() * last).magnitude())
    distance_mm = np.linalg.norm(end_base - start_base) * 1000
    steps = max(1, int(np.ceil(distance_mm / step_mm)), int(np.ceil(angle_deg / 1.5)))
    fractions = np.linspace(0., 1., steps + 1)[1:]
    rotations = Slerp([0., 1.], endpoints)(fractions)
    bases = start_base + fractions[:, None] * (end_base - start_base)
    return [(base - attitude @ flange_to_base, attitude)
            for base, attitude in zip(bases, rotations.as_matrix(), strict=True)]


def plan_transfer(planner, checked, current, carried, mouth_center, up, width, *,
                  pitch_deg, yaw_deg, alignment_over_mouth_m):
    """Check an explicit pitch, transfer and upright approach for one destination.

    ``current`` and ``carried`` are the measured joints and flange-to-vial transform.
    ``mouth_center`` is the live CAD opening center before the insertion clearance.
    ``up`` is the live slot's unit axis. The pitch uses world X and the seating yaw
    uses the slot axis, each about the vial base. ``checked(path, width, carried)``
    applies the caller's joint and collision checks and returns the checked path.
    """
    flange = planner.robot.flange(current)
    vial = flange @ carried
    base = vial[:3, 3]
    flange_to_base = carried[:3, 3]

    tilted = Rotation.from_euler("x", pitch_deg, degrees=True).as_matrix() @ flange[:3, :3]
    pitch_poses = _vial_waypoints(base, base, flange[:3, :3], tilted, flange_to_base, step_mm=3.)
    source_pitch = checked(planner.follow(current, pitch_poses, width, holding=carried), width, carried)

    hover_base = np.r_[mouth_center[:2], base[2]]
    hover_flange = hover_base - tilted @ flange_to_base
    transfer = checked(planner.cartesian(source_pitch[-1], hover_flange, tilted, width, holding=carried),
                       width, carried)

    correction, _ = Rotation.align_vectors([up], [vial[:3, 2]])
    yaw = Rotation.from_rotvec(np.deg2rad(yaw_deg) * up)
    attitude = (yaw * correction).as_matrix() @ flange[:3, :3]
    alignment_base = mouth_center + alignment_over_mouth_m * up
    alignment_poses = _vial_waypoints(hover_base, alignment_base, tilted, attitude, flange_to_base, step_mm=1.5)
    alignment = checked(planner.follow(transfer[-1], alignment_poses, width, holding=carried), width, carried)
    return PlacementTransfer(source_pitch, transfer, alignment, attitude)
