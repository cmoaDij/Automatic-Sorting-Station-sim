"""Build the station devices, run the requested workflow and release Isaac resources."""

import csv
import json

import numpy as np
from isaacsim.core.prims import Articulation, RigidPrim
from motion import (
    ARM,
    FLANGE,
    STATION,
    CollisionScene,
    MotionError,
    Piper,
    Planner,
    angle_to_down,
    apply,
    planar_yaw,
    pose,
)
from pxr import Gf, UsdGeom, UsdPhysics
from transfer_monitor import TransferMonitor
from vision import WristVision, slot_center

from .cameras import StationCameras
from .config import (
    ARM_RAMP_TIME_S,
    ARM_SPEED_SCALE,
    JOINT_SPEED_LIMIT_RAD_S,
    PAD_EFFORT_N,
    PHYSICS_DT,
    TRAVEL_SPEED_SCALE,
)
from .contacts import Contacts
from .scene import prepare_scene
from .vial_transfer import Transfer


def write_trajectory_header(writer, args, arm_names):
    headings = ["simulation_s", "state", *arm_names, "flange_x_m", "flange_y_m",
                "flange_z_m", "flange_down_error_deg", "vial_x_m", "vial_y_m", "vial_z_m",
                "gripper_drive_m", "left_slider_m", "right_slider_m", "pad_effort_N"]
    if args.real_sequence:
        headings.extend(f"{name}_physx_effort_Nm" for name in arm_names)
        if args.v4_skills:
            headings.extend(("j2_model_current_a", "jaw_feedback_force_n"))
        if args.box_replacement:
            headings.extend(("main_box_normal_n", "main_box_vertical_n",
                             "opposite_box_normal_n", "opposite_box_vertical_n"))
    writer.writerow(headings)


def make_v4_sequence(task):
    from v4_sequence import V4Sequence

    scene, views = task.scene, task.views
    scanner = scene.scanner
    return V4Sequence(
        task, task.args, task.output, task.report, scene.stage, task.model, task.robot, task.planner, task.contacts,
        views.cameras, views.camera, task.vision, scene.source_path, scene.rack_attitude, scene.world_from_rack,
        PHYSICS_DT, scanner.reader, scanner.resolution, scanner.contrast, scanner.expected_qr,
        scanner.world_from_scanner, scanner.distance,
    )


def run_workflow(task, opposite, lid_model, lid_params):
    args = task.args
    if not args.real_sequence:
        task.run()
        return

    sequence = make_v4_sequence(task)
    if not args.v4_skills:
        sequence.run()
        return

    from v4_skills import run_vial_skills

    lid_drive = None
    if lid_model is not None:
        from isaac_lid_drive import IsaacLidDrive

        lid_drive = IsaacLidDrive(sequence, opposite, lid_model, lid_params)
        if lid_params.get("box_rgbd_geometry"):
            lid_drive.attach_side_camera(views.side_stream, views.side_calibration)
        if args.box_replacement:
            from isaac_box_drive import IsaacBoxDrive

            drive_type = IsaacBoxDrive
            staged = (args.green_placement == "staged" or
                      args.green_placement is None and args.green_box_transfer
                      and "box_rgbd_geometry" in lid_drive.params)
            if staged:
                from isaac_staged_green import StagedGreenBoxDrive

                drive_type = StagedGreenBoxDrive
            lid_drive = drive_type(sequence, lid_drive, args.box_replacement, views.camera,
                                  side_stream=views.side_stream, side_calibration=views.side_calibration)
    run_vial_skills(sequence, lid_drive=lid_drive)


def run_simulation(args, output, report, *, workflow=run_workflow, scene_setup=None):
    scene = prepare_scene(args, report)
    if scene_setup is not None:
        scene_setup(scene)
    world, stage = scene.world, scene.stage
    lighting = stage.GetPrimAtPath("/World/Lighting")
    if lighting and lighting.GetCustomDataByKey("stationLightProfile"):
        from .lighting import apply_light_scale
        report["lighting"] = apply_light_scale(stage, args.light_scale, args.side_light_scale)
    source_path, source_floor = scene.source_path, scene.source_floor
    rack_attitude = scene.rack_attitude
    data = scene.evidence["geometry"]
    if args.real_sequence:
        from piper_eaik import AnalyticPiper
        from real_visual import CommissioningVision
        from v4_sequence import (
            GRASP_EFFORT_N,
            calibrate_finger_coupling,
            shorten_cad_tip,
        )

        report["real_tcp_alignment"] = shorten_cad_tip(stage, Piper(stage), FLANGE)
        coupling = calibrate_finger_coupling(stage, ARM)
        robot_model = AnalyticPiper(stage)
        report["ik"] = {"algorithm": "EAIK", "decomposition": robot_model.ik.getKinematicFamily()}
    else:
        robot_model = Piper(stage)
    collision = CollisionScene(stage, robot_model, source_path, source_floor)
    planner = Planner(robot_model, collision)
    robot = world.scene.add(Articulation(prim_paths_expr=ARM, name="piper_x", reset_xform_properties=False))
    opposite_path = STATION + "/RobotOpposite"
    opposite_prim = stage.GetPrimAtPath(opposite_path)
    opposite = None
    if opposite_prim:
        opposite = world.scene.add(Articulation(prim_paths_expr=opposite_path, name="piper_x_opposite",
                                                reset_xform_properties=False))
        report["opposite_arm"] = {
            "path": opposite_path,
            "role": "standby",
            "support": opposite_prim.GetCustomDataByKey("supportPrim"),
            "gripper": opposite_prim.GetCustomDataByKey("gripperVariant"),
            "planning_collision_shapes": sum(shape.owner.startswith(opposite_path + "/")
                                             for shape, *_ in collision.fixture),
        }
    lid_model = lid_params = lid_path = None
    if args.lid_commissioning or args.box_replacement:
        from cooperative_scene import HINGE, LID

        model_file = args.scene.with_name("model_parameters.json")
        if opposite is None or not stage.GetPrimAtPath(HINGE) or not model_file.is_file():
            raise ValueError("Lid commissioning requires the native two-arm tagged replacement scene.")
        lid_params = json.loads(model_file.read_text())
        if not (lid_params.get("box_rgbd_geometry") or lid_params.get("d435_box_tags")) or lid_params["initial_open_deg"] <= 70.:
            raise ValueError("Lid commissioning requires the calibrated box geometry and an open old lid.")
        if lid_params.get("box_rgbd_geometry"):
            args.side_d455 = True
        lid_path = LID
        lid_model = AnalyticPiper(stage, opposite_path)
        report["opposite_arm"]["role"] = "box_partner" if args.box_replacement else "lid_actuator"
    vial_paths = [str(prim.GetPath()) for prim in stage.GetPrimAtPath("/World/Tubes").GetChildren()
                  if prim.IsActive() and prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    vials = world.scene.add(RigidPrim(prim_paths_expr=vial_paths, name="vials"))
    vision = CommissioningVision(data) if args.real_sequence else WristVision(data)
    coarse_error = np.r_[np.array(args.initial_xy_error_mm) / 1000., 0.]
    if not np.isfinite(coarse_error).all() or np.linalg.norm(coarse_error) > .005:
        raise ValueError("The injected coarse XY error must be finite and at most 5 mm.")
    path_contact_watch = {part.owner for part in collision.moving if part.owner != robot_model.base} | {source_path}
    contacts = Contacts(
        scene, path_contact_watch, full_report=args.v4_skills, lid_path=lid_path, opposite_path=opposite_path,
        replacement=lid_params if args.box_replacement else None,
    )
    contacts.transfer_monitor = (TransferMonitor(output, report, lambda: task.steps * PHYSICS_DT if task else 0.)
                                 if args.green_box_transfer else None)
    collision.transfer_monitor = contacts.transfer_monitor
    fixture = None
    if args.insertion_obstruction:
        # This stop sits below the visible opening and is absent from the nominal collision plan.
        opening = apply(scene.world_from_rack, slot_center(scene.rack, "Rack_B", args.destination))
        fixture = UsdGeom.Cube.Define(stage, "/World/InsertionTestStop")
        fixture.CreateSizeAttr(1.)
        fixture.AddTranslateOp().Set(Gf.Vec3d(float(opening[0]), float(opening[1]), float(opening[2] - .0055)))
        fixture.AddScaleOp().Set(Gf.Vec3f(.009, .009, .001))
        fixture.MakeInvisible()
        UsdPhysics.CollisionAPI.Apply(fixture.GetPrim())
        contacts.insertion_stop = str(fixture.GetPath())
        report["insertion_test_fixture"] = {"prim": contacts.insertion_stop,
                                            "stop_top_below_rim_mm": 5.0, "rendered_in_d435": False,
                                            "cleared_on_reobserve": False}
    views = StationCameras(world)
    report["collision_model"] = {"robot_shapes": len(collision.moving), "fixture_shapes": len(collision.fixture),
                                 "vial_shapes": len(collision.tubes), "margin_mm": .12}
    report["gripper"] = {"calibrated_clamp_center_in_flange_m": robot_model.grasp_in_flange.tolist(),
                         "model_zero_gap_mm": robot_model.closed_gap * 1000.,
                         "simulated_hold_effort_per_finger_N": PAD_EFFORT_N}
    if args.real_sequence:
        report["gripper"].update(
            simulated_hold_effort_per_finger_N=0.0 if robot_model.padded_jaw else GRASP_EFFORT_N / 2,
            finger_coupling=coupling,
        )
    if robot_model.padded_jaw:
        report["gripper"].update(robot_model.padded_jaw.report(), simulated_hold_effort_per_finger_N=0.0)
    report["states"] = []
    report["vision"] = {}
    report["motion_timing"] = (
        {"mode": "V4 phase percentages", "full_scale_cartesian_m_s": 0.24,
         "full_scale_joint_rad_s": 1.8, "unloaded_ramp_time_s": ARM_RAMP_TIME_S,
         "loaded_ramp_time_s": 0.34, "velocity_feedforward": True}
        if args.real_sequence else
        {"arm_speed_scale_vs_previous": ARM_SPEED_SCALE, "travel_speed_scale": TRAVEL_SPEED_SCALE,
         "joint_speed_limit_rad_s": JOINT_SPEED_LIMIT_RAD_S, "ramp_time_s": ARM_RAMP_TIME_S,
         "velocity_feedforward": True}
    )

    task = None
    opposite_start = None
    completed = False
    try:
        world.reset()
        seed = np.array(data["robot"]["survey_seed_rad"])
        initial_opening = float(robot.get_joint_positions()[0, list(robot.dof_names).index("gripper")])
        overlap = collision.first_collision(seed, initial_opening)
        seed_attitude = robot_model.flange(seed)[:3, :3]
        needs_alignment = (angle_to_down(seed_attitude[:, 2]) > .3
                           or abs(np.degrees(planar_yaw(rack_attitude[:3, 0], seed_attitude[:, 0]))) > .3)
        if overlap or (needs_alignment and not args.real_sequence):
            # Initialize the simulation in a clear observation pose before any commanded motion.
            close = rack_attitude
            middle = .5 * (slot_center(scene.rack, "Rack_A", "F4") + slot_center(scene.rack, "Rack_B", "F6"))
            center = apply(scene.world_from_rack, middle) + np.array([0., 0., .080])
            # Keep the original world-space overview height on the raised dock.
            # The camera and arm base are mounted to the board, below the new rack.
            if getattr(args, "layout", None) == "open":
                center[2] -= scene.evidence["teacher_release_shift_m"]
            seed = robot_model.solve(center - close @ robot_model.grasp_in_flange, close,
                                     np.deg2rad([20., 104., -92., 79., 1., 112.]))
            collision.require_clear(seed, initial_opening)
            axis = np.array([list(robot.dof_names).index(name) for name in robot_model.arm_names], dtype=np.int32)
            robot.set_joint_positions(seed[None], joint_indices=axis)
            robot.set_joint_velocities(np.zeros((1, 6)), joint_indices=axis)
            robot.set_joint_position_targets(seed[None], joint_indices=axis)
            if overlap:
                report["archived_survey_overlap"] = list(overlap)
        report["initial_joints_rad"] = seed.tolist()
        for _ in range(120):
            world.step(render=False)
        contacts.check()
        if opposite is not None:
            opposite_start = opposite.get_joint_positions().copy()
            base = pose(stage, opposite_path + "/base_link")[:3, 3]
            rack_edge_y = opposite_prim.GetCustomDataByKey("rackEdgeWorldYM")
            report["opposite_arm"].update({
                "dof_count": opposite.num_dof,
                "base_world_m": base.tolist(),
                "axis_to_rack_edge_m": float(base[1] - rack_edge_y) if rack_edge_y is not None else None,
                "standby_gripper_drive_m": float(opposite_start[0, list(opposite.dof_names).index("gripper")]),
            })
        views.open(args, output, report, vision, lid_params)
        with (output / "trajectory.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            write_trajectory_header(writer, args, robot_model.arm_names)
            task = Transfer(
                args, output, report, writer, scene=scene, robot=robot, planner=planner, contacts=contacts,
                vials=vials, vision=vision, views=views, fixture=fixture, coarse_error=coarse_error,
            )
            report["fk_start_error_mm"] = float(np.linalg.norm(task.flange()[:3, 3] - pose(stage, FLANGE)[:3, 3]) * 1000.)
            if report["fk_start_error_mm"] > .3:
                raise MotionError("Piper-X forward kinematics do not match the running rigid links.")
            workflow(task, opposite, lid_model, lid_params)
        if opposite_start is not None:
            drift = np.abs(opposite.get_joint_positions() - opposite_start)[0]
            rotary = [i for i, name in enumerate(opposite.dof_names) if name in robot_model.arm_names]
            report["opposite_arm"]["max_angular_joint_drift_rad"] = float(np.max(drift[rotary]))
        completed = True
    finally:
        report["collision_model"]["sample_checks"] = collision.checked
        report["contact_peaks_N"] = contacts.max_force
        if task is not None:
            report["last_state"] = task.state.value
            report["max_vertical_error_deg"] = task.max_tilt
            report["max_joint_tracking_error_rad"] = task.max_joint_error
            report["max_pick_yaw_error_deg"] = task.max_pick_yaw_error
            report["max_place_yaw_error_deg"] = task.max_place_yaw_error
        video = views.video
        try:
            if video is not None:
                if video.frames and task is not None and report.get("skill_controller", {}).get("last_result"):
                    try:
                        task.record_frame(repetitions=video.rate)
                    except Exception as error:
                        report["video_final_frame_error"] = type(error).__name__
                report["video"] = video.close(completed)
        finally:
            views.close()
            contacts.subscription = None
            world.stop()
    report["ok"] = True
    print("PIPER_X_TRANSFER_OK", flush=True)
