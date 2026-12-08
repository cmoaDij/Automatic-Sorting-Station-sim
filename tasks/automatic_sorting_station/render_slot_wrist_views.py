"""Render each V2 address at the approach and at its V4 programmed observation pose."""

import argparse
import csv
import json
import sys
import traceback
from itertools import product
from pathlib import Path

import numpy as np


def render(output, addresses, skills, views):
    import cv2
    from episode2_wrist_view import (
        EPISODE,
        apply_episode2_optics,
        recorded_flange,
        register_capture,
        set_yellow_rack_light,
    )
    from isaacsim.core.prims import Articulation
    from motion import (
        ARM,
        FLANGE,
        GRIPPER_JOINTS,
        STATION,
        WRIST,
        CollisionScene,
        MotionError,
        apply,
        pose,
    )
    from piper_eaik import AnalyticPiper
    from pxr import Gf, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation
    from simulation.cameras import Camera
    from simulation.options import arguments, prepare_args
    from simulation.scene import prepare_scene
    from simulation.versions import EIGHT_LOBE_SOCKET
    from v4_sequence import OBSERVATION_1, OBSERVATION_2, shorten_cad_tip
    from vial_learning.insertion_replay import STAGED_BOTTOM_IN_FLANGE_M
    from vision import slot_indices

    path = EIGHT_LOBE_SOCKET / "open/automatic_sorting_station.usda"
    args = prepare_args(
        arguments(
            [
                "--scene",
                str(path),
                "--real-sequence",
                "--source",
                "D4",
                "--destination",
                "E9",
            ]
        )
    )
    scene = prepare_scene(args, {})
    stage = scene.stage
    tubes = list(stage.GetPrimAtPath("/World/Tubes").GetChildren())
    apply_episode2_optics(stage, tubes)
    shorten_cad_tip(stage, AnalyticPiper(stage), FLANGE)
    model = AnalyticPiper(stage)
    source = scene.source_path
    spare = "/World/Tubes/Rack_B_R02_C08"
    collision = CollisionScene(stage, model, source, scene.source_floor)
    tube_pose = {str(t.GetPath()): pose(stage, t.GetPath()) for t in tubes}
    slot_z = scene.slot_z
    source_offset = tube_pose[source][2, 3] - slot_z
    vial_height = stage.GetPrimAtPath(source).GetAttribute("vial:heightM").Get()
    camera_data = scene.evidence["geometry"]["d435"]
    size = tuple(camera_data["image_wh"])
    k = np.asarray(camera_data["intrinsics_px"])
    samples = {
        s["attempt_index"]: s for s in map(json.loads, (EPISODE / "samples.jsonl").read_text().splitlines())
    }
    reference = samples[3]["input"]["precontact"]
    reference_flange = recorded_flange(reference, scene.evidence)
    correction, _ = register_capture(samples, scene.evidence)
    reference_flange[:3, 3] += correction
    bottom = np.asarray(STAGED_BOTTOM_IN_FLANGE_M)
    held_relative = np.eye(4)
    held_relative[:3, :3] = reference_flange[:3, :3].T
    held_relative[:3, 3] = bottom
    place_clearance = apply(reference_flange, bottom)[2] - slot_z
    pick_clearance = 0.020  # Nominal upright PPO pregrasp above the measured cap.
    for t in tubes:
        UsdPhysics.RigidBodyAPI(t).CreateKinematicEnabledAttr(True)
    scene.world.reset()
    arm = Articulation(prim_paths_expr=ARM, name="slot_view_arm", reset_xform_properties=False)
    tubes_from_world = np.linalg.inv(pose(stage, "/World/Tubes"))
    names = list(arm.dof_names)
    axes = np.array([names.index(n) for n in model.arm_names])
    jaws = np.array([names.index(n) for n in GRIPPER_JOINTS])

    def move_vial(name, world_matrix):
        op = UsdGeom.Xformable(stage.GetPrimAtPath(name)).MakeMatrixXform()
        op.Set(Gf.Matrix4d(*(tubes_from_world @ world_matrix).T.ravel().tolist()))

    def place_arm(q, opening, held_relative):
        flange = model.flange(q)
        if held_relative is not None:
            move_vial(source, flange @ held_relative)
        # Commit the kinematic fixture changes before restoring the arm state.
        # Moving a kinematic vial across the table in the same tick as the arm
        # gives the fixture a spurious velocity at the new finger position.
        for _ in range(3):
            scene.world.step(render=False)
        for _attempt in range(2):
            arm.set_joint_positions(q[None], joint_indices=axes)
            arm.set_joint_velocities(np.zeros((1, 6)), joint_indices=axes)
            arm.set_joint_position_targets(q[None], joint_indices=axes)
            arm.set_joint_positions(np.array([[opening, opening / 2.0, -opening / 2.0]]), joint_indices=jaws)
            arm.set_joint_velocities(np.zeros((1, 3)), joint_indices=jaws)
            arm.set_joint_position_targets(np.array([[opening]]), joint_indices=jaws[:1])
            for _ in range(12):
                scene.world.step(render=False)
            actual = pose(stage, FLANGE)
            position_error = np.linalg.norm(actual[:3, 3] - flange[:3, 3])
            angle_error = Rotation.from_matrix(actual[:3, :3].T @ flange[:3, :3]).magnitude()
            if position_error <= 0.00034 and np.rad2deg(angle_error) <= 0.45:
                return
        raise MotionError(
            f"The mounted flange missed its requested pose: {position_error} m, {np.rad2deg(angle_error)} deg"
        )

    def project_target(target):
        optical = pose(stage, WRIST) @ np.diag([1.0, -1.0, -1.0, 1.0])
        point = apply(np.linalg.inv(optical), target)
        uv = (k @ point)[:2] / point[2]
        return optical, uv, point[2]

    check_slot_view = "place" in skills and "wrist" in views
    camera = Camera(scene.world, WRIST, size, depth=check_slot_view)
    camera.capture(36)
    placement_light = False
    csv_path = output / "frames.csv"
    with csv_path.open("x", newline="") as stream:
        writer = None
        for skill in skills:
            picking = skill == "pick"
            rack = "Rack_A" if picking else "Rack_B"
            observation_q = OBSERVATION_2 if picking else OBSERVATION_1
            obs_name = 2 if picking else 1
            near_gap = 0.030 if picking else reference["gripper_width_m"]
            survey_gap = 0.0 if picking else near_gap
            near_open = model.opening(near_gap)
            survey_open = model.opening(survey_gap)
            clearance = pick_clearance if picking else place_clearance
            local_tip = model.grasp_in_flange if picking else bottom
            payload = None if picking else held_relative
            for view in views:
                (output / skill / view).mkdir(parents=True, exist_ok=True)
            for addr in addresses:
                row, col = slot_indices(addr)
                cell_id = f"R{row + 1:02d}_C{col + 1:02d}"
                cell = pose(stage, f"{STATION}/{rack}/Slots/{cell_id}")[:3, 3]
                tube = f"/World/Tubes/{rack}_{cell_id}"
                occupant = tube in tube_pose
                target = cell.copy()
                obstacles = dict(tube_pose)
                parked = False
                staging = "stock"
                if picking:
                    target[2] += source_offset + vial_height
                    if not occupant:
                        replacement = tube_pose[spare].copy()
                        replacement[:3, 3] = cell + [0.0, 0.0, source_offset]
                        move_vial(spare, replacement)
                        obstacles[spare] = replacement
                        staging = "B8 yellow vial staged in addressed red cell"
                elif occupant:
                    parked = True
                    inactive = obstacles[tube].copy()
                    inactive[2, 3] -= 2.0
                    obstacles[tube] = inactive
                    move_vial(tube, inactive)
                    staging = "addressed yellow cell vacated"
                collision.update_tubes(obstacles)
                collision.require_clear(observation_q, survey_open, holding=payload)
                check_opening = not picking and check_slot_view
                if check_opening and not placement_light:
                    set_yellow_rack_light(stage, placement_wrist=True)
                    placement_light = True
                failures = []
                # At the far corners a vertical wrist can exceed the joint limits.
                # Keep the fingertip over the cell and incline the tool outward
                # by the smallest clear angle from this series.
                radial = target[:2] - model.world_from_base[:2, 3]
                radial /= np.linalg.norm(radial)
                tilt_axis = np.r_[radial[1], -radial[0], 0.0]
                yaws = (0.0, 20.0, -20.0, 40.0, -40.0, 60.0, -60.0, 90.0, -90.0, 135.0, -135.0, 180.0)
                for tilt, yaw in product(range(0, 41, 5), yaws):
                    incline = Rotation.from_rotvec(np.deg2rad(tilt) * tilt_axis).as_matrix()
                    orientation = (
                        incline
                        @ reference_flange[:3, :3]
                        @ Rotation.from_euler("z", yaw, degrees=True).as_matrix()
                    )
                    flange_xyz = target + [0.0, 0.0, clearance] - orientation @ local_tip
                    try:
                        q = model.solve(flange_xyz, orientation, observation_q)
                        collision.require_clear(q, near_open, holding=payload)
                        place_arm(q, near_open, payload)
                        if check_opening:
                            wrist_frame, depth = camera.capture_rgbd(16)
                            _, uv, plane_depth = project_target(target)
                            u, v = np.rint(uv).astype(int)
                            if plane_depth <= 0 or not (0 <= u < size[0] and 0 <= v < size[1]):
                                raise MotionError("The target opening is outside the wrist image")
                            # A ray through an empty cell must hit a surface beyond its mouth.
                            visible_depth = float(depth[v, u] - plane_depth)
                            if not np.isfinite(visible_depth) or visible_depth <= 0:
                                raise MotionError(f"Opening center occluded at {addr}, depth difference {visible_depth} m")
                        break
                    except MotionError as error:
                        failures.append(str(error))
                else:
                    raise RuntimeError(f"{skill} {addr}: {failures}")
                for view, joints in (("wrist", q), ("observation", observation_q)):
                    if view == "observation":
                        place_arm(joints, survey_open, payload)
                    if view not in views:
                        continue
                    use_placement_light = not picking and view == "wrist"
                    if placement_light != use_placement_light:
                        set_yellow_rack_light(stage, placement_wrist=use_placement_light)
                        placement_light = use_placement_light
                    checked_tube = (tube if occupant else spare) if picking else source
                    expected_bottom = (
                        target - [0.0, 0.0, vial_height] if picking else apply(model.flange(joints), bottom)
                    )
                    if np.linalg.norm(pose(stage, checked_tube)[:3, 3] - expected_bottom) > 0.00015:
                        raise ValueError(
                            f"{skill} {addr} {view} vial should be at {expected_bottom}, got {pose(stage, checked_tube)[:3, 3]}"
                        )
                    if parked and pose(stage, tube)[2, 3] > slot_z - 1:
                        raise ValueError(f"Placement cell {addr} is occupied")
                    optical, uv, plane_depth = project_target(target)
                    rel = f"{skill}/{view}/{addr}.png"
                    checked_opening = view == "wrist" and check_opening
                    frame = wrist_frame if checked_opening else camera.capture(16)
                    if not cv2.imwrite(str(output / rel), frame):
                        raise OSError(output / rel)
                    entry = {
                        "skill": skill,
                        "rack": rack,
                        "address": addr,
                        "view": view,
                        "observation_pose": obs_name if view == "observation" else "",
                        "file": rel,
                        "lighting_profile": "placement_wrist" if placement_light else "episode2_wrist",
                        "target_u_px": round(uv[0], 2),
                        "target_v_px": round(uv[1], 2),
                        "target_in_frame": bool(plane_depth > 0 and np.all(uv >= 0) and np.all(uv < size)),
                        "visible_depth_below_opening_mm": round(visible_depth * 1000, 2) if checked_opening else "",
                        "originally_occupied": occupant,
                        "staging": staging,
                        "close_yaw_offset_deg": yaw,
                        "close_tilt_offset_deg": tilt,
                        "jaw_gap_mm": near_gap * 1000 if view == "wrist" else survey_gap * 1000,
                        "close_clearance_mm": round(clearance * 1000, 3) if view == "wrist" else "",
                        "joints_rad": json.dumps(np.round(joints, 8).tolist()),
                        "camera_world_from_optical": json.dumps(optical.round(8).tolist()),
                    }
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=entry)
                        writer.writeheader()
                    writer.writerow(entry)
                stream.flush()
                if picking and not occupant:
                    move_vial(spare, tube_pose[spare])
                if not picking:
                    move_vial(source, tube_pose[source])
                if parked:
                    move_vial(tube, tube_pose[tube])
                print(f"Captured {skill} {addr}", flush=True)
    camera.close()
    scene.world.stop()


def main():
    from isaacsim import SimulationApp
    from simulation import close_app
    from vision import ROWS, slot_indices

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--slots", nargs="+", help="Defaults to the full 10 by 10 rack.")
    p.add_argument("--skills", nargs="+", choices=("pick", "place"), default=("pick", "place"))
    p.add_argument("--views", nargs="+", choices=("wrist", "observation"), default=("wrist", "observation"))
    args = p.parse_args()
    addresses = args.slots or [f"{r}{i}" for r in ROWS for i in range(1, 11)]
    for address in addresses:
        slot_indices(address)
    if len(set(addresses)) != len(addresses) or len(set(args.skills)) != len(args.skills):
        p.error("Choose unique slots and skills")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        p.error("Use an empty output directory")
    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": 0, "limit_cpu_threads": 8})
    status = 1
    try:
        render(args.output, addresses, args.skills, args.views)
        status = 0
    finally:
        if sys.exc_info()[0] is not None:
            traceback.print_exc()
        close_app(app, status)


if __name__ == "__main__":
    main()
