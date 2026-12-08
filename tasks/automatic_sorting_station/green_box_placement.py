"""Place the full box using the stock dock rail as an intermediate support."""

from dataclasses import replace
import json

import numpy as np
from scipy.spatial.transform import Rotation

from station_geometry import BoxPoseUnavailable, MotionError, apply, transform
from transfer_monitor import record_or_raise


CENTER = np.array([.0625, .0625, 0.])
BOTTOM = np.array([[x, y, -.05] for x in (-.002, .127) for y in (-.002, .127)])


def rail_took_load(hover_load, current_load, clearance, move):
    """Check the change in wrist load at the same attitude as the final approach."""
    return (-.0008 <= clearance <= .0012
            and current_load < move.min_airborne_load_n
            and hover_load - current_load >= move.max_supported_load_n)


def floor_errors(body, support, *, after_press, tolerance):
    errors = apply(body, BOTTOM)[:, 2] - apply(support.world_from_body, BOTTOM)[:, 2]
    if after_press and max(abs(errors)) > min(support.vertical_tolerance_m, tolerance):
        raise MotionError("A bottom corner is outside the measured dock-floor band after pressing.")
    return errors


def over_slot(body, support):
    """Compare the horizontal projections of corresponding underside corners before pressing."""
    measured = apply(body, BOTTOM)[:, :2]
    target = apply(support.world_from_body, BOTTOM)[:, :2]
    return np.max(np.linalg.norm(measured - target, axis=1)) <= support.horizontal_tolerance_m


def bottom_xy(body):
    return apply(body, BOTTOM).mean(axis=0)[:2]


def lateral_step(error, stroke):
    length = np.linalg.norm(error)
    return error * min(1., stroke / length) if length else np.zeros(2)


def center_path(start, end, count, *, pivot=CENTER):
    """Interpolate a material point on the box while turning about it."""
    turn = Rotation.from_matrix(end[:3, :3] @ start[:3, :3].T).as_rotvec()
    first, last = apply(start, pivot), apply(end, pivot)
    for fraction in np.linspace(0., 1., count + 1)[1:]:
        progress = fraction**2 * (3. - 2. * fraction)
        attitude = Rotation.from_rotvec(progress * turn).as_matrix() @ start[:3, :3]
        center = first + progress * (last - first)
        yield transform(attitude, center - attitude @ pivot)


def travel_from_observation(drive, desired, speed, observe):
    from isaac_box_drive import CONTROL_TICKS

    try:
        start, _ = observe()
        registration = np.linalg.inv(start) @ drive.body_goal
    except BoxPoseUnavailable as error:
        record_or_raise(drive, "travel_visibility", error)
        start, registration = drive.body_goal.copy(), np.eye(4)
    distance = np.linalg.norm(apply(desired, CENTER) - apply(start, CENTER))
    angle = Rotation.from_matrix(desired[:3, :3] @ start[:3, :3].T).magnitude()
    duration = 1.5 * max(distance / speed, angle / np.deg2rad(3.))
    count = max(1, int(np.ceil(duration / (CONTROL_TICKS * drive.main.dt))))
    for tick, body in enumerate(center_path(start, desired, count), 1):
        drive.servo(body @ registration)
        if tick % 4 == 0:
            drive.trim_during_motion(observe)
    drive.hold_commands()
    try:
        return observe()[0]
    except BoxPoseUnavailable as error:
        record_or_raise(drive, "travel_visibility", error)
        return None


def close_supported_sides(drive, heights):
    loads = drive.pad_load_feedback()
    target = min(drive.clamp_target_n, min(loads[:, 0]) + 2.)
    gain = .000041 if min(loads[:, 0]) < 4. else .000014
    drive.inset = np.clip(drive.inset + np.clip(gain * (target - loads[:, 0]), -.000065, .000085), -.012, .006)
    for local, height, vertical in zip(drive.local_grips, heights, loads[:, 1], strict=True):
        change = np.clip(.000025 * (.10 - vertical), -.000045, .000045)
        local[2, 3] = np.clip(local[2, 3] + change, height - .0018, height + .0018)


def rail_load_targets(span, inward, normal_n, weight_n, *, monitor=None):
    """Balance the squeeze moment from side contacts at different heights."""
    up = np.array([0., 0., 1.])
    roll_axis = np.cross(inward, up)
    lever = np.dot(np.cross(span, up), roll_axis)
    if lever <= 0.:
        error = MotionError("The side contacts do not straddle the rail-supported box.")
        if monitor is None:
            raise error
        monitor.record("rail_lever", error, measured_lever_m=float(lever))
        return np.full(2, .34 * weight_n)
    bias = normal_n * np.dot(np.cross(span, inward), roll_axis) / lever
    targets = .34 * weight_n + np.array([-bias, bias])
    if min(targets) <= 0.:
        error = MotionError("The measured pad heights require a downward force to balance the rail grip.")
        if monitor is None:
            raise error
        monitor.record("rail_load_target", error, estimated_targets_N=targets.tolist())
    return targets


def share_rail_load(drive, command, heights):
    """Keep part of the measured weight on the rail while the side grips move the box."""
    loads = drive.pad_load_feedback()
    rotation = command[:3, :3]
    targets = rail_load_targets(rotation @ drive.rail_pad_span_body, rotation @ drive.inward[0],
                                loads[:, 0].mean(), drive.params["green_loaded_mass_kg"] * 9.81,
                                monitor=getattr(drive, "transfer_monitor", None))
    for local, baseline, vertical, target in zip(drive.local_grips, heights, loads[:, 1], targets, strict=True):
        change = np.clip(.000025 * (target - vertical), -.000055, .000055)
        local[2, 3] = np.clip(local[2, 3] + change, baseline - .0024, baseline + .0024)
    step = np.clip(.000018 * (drive.clamp_target_n - loads[:, 0]), -.000085, .000085)
    drive.inset = np.clip(drive.inset + step, -.012, .006)
    drive.servo(command, adjust=False)
    drive.hold_commands()
    drive.settle(.085)
    return targets


def prepare_rail_slide(drive, check):
    seen, _ = check()
    drive.rail_pad_span_body = seen[:3, :3].T @ (drive.measured_pads[1] - drive.measured_pads[0])
    drive.rail_grip_heights = [local[2, 3] for local in drive.local_grips]
    stable = 0
    for tick in range(90):
        target = share_rail_load(drive, drive.body_goal, drive.rail_grip_heights)
        loads = drive.pad_load_feedback()
        stable = stable + 1 if max(abs(loads[:, 1] - target)) < .24 and min(loads[:, 0]) > 8.4 else 0
        if tick % 4 == 0 or stable == 5:
            check()
        if stable >= 5:
            return
    record_or_raise(drive, "rail_load",
                    MotionError("The arms did not establish their share of the rail-supported load."))


def exchange_on_rail(drive, anchor, plan, check):
    """Withdraw on measured support, change apertures in free space, then approach together."""
    from box_grip_plan import arm_home, finger_points_in_flange, leading_pad

    path = drive.paths["GreenBox"][0]
    initial = drive.inset.copy()
    for tick, fraction in enumerate(np.linspace(0., 1., 49)[1:]):
        drive.inset = (1. - fraction) * initial - fraction * .012
        drive.servo(drive.body_goal, adjust=False)
        if tick % 4 == 0:
            check()
    drive.hold_commands()
    drive.settle(.25)
    settled, sample = check()
    move = drive.moves["GreenBox", "Dock_B"]
    if sample.residual_vertical_load_n > move.max_supported_load_n:
        record_or_raise(drive, "rail_unload",
                        MotionError("The rail did not keep the box supported after both hands backed out."))
    if hasattr(drive, "mixed_gap_ref"):
        del drive.mixed_gap_ref
    drive.resolve_pad_moments = False

    registration = settled @ np.linalg.inv(anchor)
    for change in plan["swaps"]:
        hand = change["arm"]
        arm = drive.arms[hand]
        inward = settled[:3, :3] @ drive.inward[hand]
        old = anchor @ drive.local_grips[hand]
        new = settled @ np.asarray(plan["side_grips"][hand]["flange_in_body"])
        old_width = change["steps"][0]["gap_m"]
        active_width = old_width
        for step_number, step in enumerate(change["steps"]):
            width = step["gap_m"]
            reference = arm.robot.flange(np.asarray(step["joint_angles_rad"]))
            desired = registration @ reference
            if width == old_width and np.dot(desired[:3, 3] - apply(registration, old[:3, 3]), -inward) < .0115:
                continue
            if width == .042 and np.linalg.norm(desired[:3, 3] - new[:3, 3]) < .007:
                desired = new.copy()
                desired[:3, 3] -= .007 * inward
            planner = drive.sync_scene(hand, path)
            if width != active_width:
                arm.set_gap(planner, width)
                active_width = width
                drive.settle(.09)
                check()
            flange = arm.robot.flange(arm.q())
            if (np.linalg.norm(flange[:3, 3] - desired[:3, 3]) < .00035
                    and Rotation.from_matrix(flange[:3, :3].T @ desired[:3, :3]).magnitude() < .005):
                continue
            nodes = planner.cartesian(arm.q(), desired[:3, 3], desired[:3, :3], arm.gap(), fine=True,
                                      fingers_touch=width == old_width)
            arm.run_path(nodes, .32, settle=.025)
            if step_number % 3 == 0:
                drive.settle(.09)
                check()
        drive.settle(.12)
        check()

    drive.body_goal = check()[0].copy()
    drive.local_grips = [np.asarray(row["flange_in_body"]).copy() for row in plan["side_grips"]]
    drive.inset = np.full(2, -.007)
    drive.wrist_trim_rad = 0.
    drive.yaw_trim_rad = np.zeros(2)
    drive.contact_centers = []
    for i, (arm, local) in enumerate(zip(drive.arms, drive.local_grips, strict=True)):
        vertices = finger_points_in_flange(drive.stage, arm.robot, arm_home(drive.stage, arm.robot.root), .042)
        drive.contact_centers.append(leading_pad(vertices, (drive.body_goal @ local)[:3, :3],
                                                 drive.body_goal[:3, :3] @ drive.inward[i]))
    drive.commanded = tuple(arm.q() for arm in drive.arms)
    drive.hold_commands()
    drive.clock.hold(.20)
    drive.effort_bias_nm = np.stack([arm.joint_efforts() for arm in drive.arms])
    drive.effort_history.clear()
    drive.settle(.09)
    stable = 0
    heights = [local[2, 3] for local in drive.local_grips]
    for tick in range(185):
        close_supported_sides(drive, heights)
        drive.servo(drive.body_goal, adjust=False)
        drive.hold_commands()
        drive.settle(.085)
        loads = drive.pad_load_feedback()[:, 0]
        if tick % 4 == 0:
            check()
        stable = stable + 1 if min(loads) >= drive.clamp_target_n - 1. and max(loads) < 13.5 else 0
        if stable >= 10:
            drive.hold_commands()
            check()
            break
    else:
        record_or_raise(drive, "rail_regrasp",
                        MotionError("The side grips did not reacquire the supported box with balanced rotary effort."))
    prepare_rail_slide(drive, check)


def place_via_rim(drive, lifted, dock, plan, *, during, regrasp):
    from simulation.config import State

    waypoints = np.asarray(plan["approach"]["approach_body_poses"])
    handoff = plan["complete"][0]
    nominal = waypoints[-1].copy()
    rail = nominal.copy()
    rail[2, 3] -= .0006  # Clearance used when screening the dock's CAD surface.
    move = drive.moves["GreenBox", "Dock_B"]
    rim_support = replace(move.support, name="Dock_B side rail", world_from_body=rail)
    result = drive.report["GreenBox"]["staged_placement"] = {"phases": []}
    journal = drive.sequence.output / "staged_placement.jsonl"

    def observe():
        seen, load = during()
        with journal.open("a") as stream:
            print(json.dumps({"stage": result["phases"][-1], "t_s": drive.clock.steps * drive.main.dt,
                              "pose": seen.tolist(), "vertical_N": drive.pad_load_feedback()[:, 1].tolist(),
                              "jaw_m": [float(arm.gap()[1] - arm.gap()[2]) for arm in drive.arms]}), file=stream)
        return seen, load

    drive.clock.state = State.CARRY_BOX
    result["phases"].append("rise")
    high = lifted.copy()
    high[2, 3] = waypoints[0, 2, 3]
    travel_from_observation(drive, high, .025, observe)
    result["phases"].append("approach_from_table_side")
    for point in waypoints[1:-1]:
        travel_from_observation(drive, point, .039, observe)
    result["phases"].append("approach_rail")
    approach = waypoints[-2, :3, 3] - rail[:3, 3]
    near = rail.copy()
    near[:3, 3] += approach * (.005 / approach[2])
    travel_from_observation(drive, near, .014, observe)
    drive.hold_commands()
    drive.settle(.25)
    hover, hover_load = observe()
    surface_z = float(apply(rail, BOTTOM)[:, 2].min())
    if float(apply(hover, BOTTOM)[:, 2].min()) - surface_z <= .0012:
        record_or_raise(drive, "rail_clearance",
                        MotionError("RGB-D did not resolve free space below the box at the pre-contact hover."))
    result["pre_contact_vertical_load_N"] = hover_load

    drive.clock.state = State.SEAT_BOX
    result["phases"].append("transfer_load_to_rail")
    for _ in range(90):
        seen, load = observe()
        clearance = float(apply(seen, BOTTOM)[:, 2].min() - surface_z)
        if clearance < -.0008:
            record_or_raise(drive, "rail_clearance",
                            MotionError("The observed box passed the calibrated dock rail surface."))
        if rim_support.contains(seen) and rail_took_load(hover_load, load, clearance, move):
            drive.hold_commands()
            drive.settle(.25)
            seen, load = observe()
            clearance = float(apply(seen, BOTTOM)[:, 2].min() - surface_z)
            if clearance < -.0008:
                record_or_raise(drive, "rail_clearance",
                                MotionError("The observed box passed the calibrated dock rail surface."))
            if rim_support.contains(seen) and rail_took_load(hover_load, load, clearance, move):
                result["first_supported_vertical_load_N"] = load
                drive.unload_hands_at_support(replace(move, support=rim_support), during=observe)
                break
        cmd = drive.body_goal.copy()
        cmd[2, 3] -= .00015
        cmd[:2, 3] += np.clip(.16 * (apply(rail, CENTER) - apply(seen, CENTER))[:2], -.00012, .00012)
        drive.servo(cmd)
    else:
        record_or_raise(drive, "rail_load",
                        MotionError("RGB-D and wrist loads did not confirm support on the dock rail."))
    result["phases"].append("supported_regrasp")
    seen = regrasp(rim_support, lambda check: exchange_on_rail(drive, nominal, handoff, check))
    result["supported_regrasp_pose"] = seen.tolist()
    drive.save_grip_frames("rail_regrasp")
    guide_from_rail(drive, handoff["guide"], seen, observe, result)


def guide_from_rail(drive, poses, seen, observe, result):
    from markerless_box_vision import PLANE_FIT_TOLERANCE_M

    move = drive.moves["GreenBox", "Dock_B"]
    drive.pad_reference = apply(np.linalg.inv(seen), drive.measured_pads)
    drive.contact_local_initial = np.array([local[:3, 3] for local in drive.local_grips])
    drive.pad_trim_world = np.zeros((2, 3))
    drive.filtered_pad_drift = np.zeros((2, 3))

    result["phases"].append("align_and_guide_into_slot")

    def check_guidance():
        try:
            return observe()[0]
        except BoxPoseUnavailable as error:
            # The next command follows the calibrated slot. No synthetic camera pose is supplied.
            record_or_raise(drive, "guide_visibility", error)
            if "missing_guide_views" not in result:
                drive.save_grip_frames("guide_occluded")
            result["missing_guide_views"] = result.get("missing_guide_views", 0) + 1
            return None

    def align_bottom(target_xy, observed, alignment):
        error = target_xy - bottom_xy(observed)
        alignment.update(initial_xy_error_m=error.tolist(), strokes=0)
        for _ in range(int(np.ceil(2. * np.linalg.norm(error) / stroke))):
            if np.linalg.norm(error) <= stroke:
                break
            command = drive.body_goal.copy()
            command[:2, 3] += lateral_step(error, stroke)
            share_rail_load(drive, command, drive.rail_grip_heights)
            alignment["strokes"] += 1
            observed = check_guidance()
            if observed is None:
                break
            error = target_xy - bottom_xy(observed)
        alignment["final_xy_error_m"] = None if observed is None else error.tolist()
        return observed

    monitor = getattr(drive, "transfer_monitor", None)
    learn_guide = monitor is not None and drive.vision_torque is not None
    if learn_guide:
        drive.vision_torque.reset()
        drive.observe_vision_torque(drive.grip_frames, new_grasp=True)
        drive.guiding_with_residual = True
    previous = seen.copy()
    registration = np.linalg.inv(seen) @ drive.body_goal
    correction = np.zeros(2)
    slot_xy = bottom_xy(move.support.world_from_body)
    aligned_before_lowering = False
    stroke = .00035
    for reference in poses:
        target = np.array(reference)
        target[2, 3] -= .0008
        if monitor is not None and not aligned_before_lowering and seen is not None:
            leveling = (np.linalg.norm(bottom_xy(target) - slot_xy) <= PLANE_FIT_TOLERANCE_M
                        and np.ptp(apply(previous, BOTTOM)[:, 2]) > PLANE_FIT_TOLERANCE_M)
            if leveling:
                # A wrist can arrive at the last waypoint with the shell still several millimeters
                # outside the slot. Keep the current pitch while bringing its measured underside in.
                aligned_before_lowering = True
                # The following waypoints still contain the last part of the horizontal move.
                # Recover only the lag behind the current reference, preserving that remaining travel.
                alignment = result["slot_alignment"] = {}
                seen = align_bottom(bottom_xy(previous), seen, alignment)
                correction = drive.body_goal[:2, 3] - (previous @ registration)[:2, 3]
        distance = np.linalg.norm(apply(target, CENTER) - apply(previous, CENTER))
        angle = Rotation.from_matrix(target[:3, :3] @ previous[:3, :3].T).magnitude()
        count = max(1, int(np.ceil(max(distance / stroke, angle / np.deg2rad(.14)))))
        for tick, pose in enumerate(center_path(previous, target, count), 1):
            command = pose @ registration
            command[:2, 3] += correction
            share_rail_load(drive, command, drive.rail_grip_heights)
            if (learn_guide or tick % 4 == 0) and tick < count:
                check_guidance()
        seen = check_guidance()
        if monitor is not None and seen is not None:
            correction += lateral_step(.20 * (bottom_xy(target) - bottom_xy(seen)), stroke)
        if seen is not None and np.linalg.norm(apply(seen, CENTER) - apply(target, CENTER)) > move.support.horizontal_tolerance_m:
            record_or_raise(drive, "guide_error",
                            MotionError("The RGB-D box center left the guided insertion path."))
        previous = target
    if monitor is not None and seen is not None:
        goal = move.support.world_from_body
        height = apply(seen, BOTTOM)[:, 2] - apply(goal, BOTTOM)[:, 2]
        if max(height) > PLANE_FIT_TOLERANCE_M:
            # The wrists can finish their nominal path while the opposite box edge still rests on the rail.
            # Move the shell over the slot, then roll it down about its currently supported underside edge.
            result["phases"].append("adjust_at_slot")
            adjustment = result["final_slot_adjustment"] = {"before_corner_error_m": height.tolist()}
            seen = align_bottom(slot_xy, seen, adjustment)
            if seen is not None:
                corners = apply(seen, BOTTOM)
                pivot = BOTTOM[np.argsort(corners[:, 2])[:2]].mean(axis=0)
                offset = np.linalg.inv(seen) @ drive.body_goal
                distance = np.linalg.norm(apply(seen, pivot) - apply(goal, pivot))
                angle = Rotation.from_matrix(seen[:3, :3].T @ goal[:3, :3]).magnitude()
                count = max(1, int(np.ceil(max(distance / stroke, angle / np.deg2rad(.14)))))
                for pose in center_path(seen, goal, count, pivot=pivot):
                    share_rail_load(drive, pose @ offset, drive.rail_grip_heights)
                    seen = check_guidance()
                adjustment["after_corner_error_m"] = (None if seen is None else
                    (apply(seen, BOTTOM)[:, 2] - apply(goal, BOTTOM)[:, 2]).tolist())
    result["phases"].append("unload_in_slot")
    drive.guiding_with_residual = False
    drive.unload_hands_at_support(move, during=observe)


def press_and_verify_seat(drive, lid_closed_deg):
    """Press the closed top with motor-effort feedback and inspect the box after withdrawal."""
    from box_grip_plan import arm_home, finger_points_in_flange, leading_pad
    from lid_sweep import PUSH_GAP_M
    from markerless_box_vision import PLANE_FIT_TOLERANCE_M
    from motion import downward_attitude
    from simulation.config import State
    from station_vision import save_rgbd_keyframes

    name, dock = "GreenBox", "Dock_B"
    move = drive.moves[name, dock]
    report = drive.report.setdefault(name, {}).setdefault("seating_press", {})
    report["verified"] = False
    journal = drive.sequence.output / "seating_press.jsonl"
    if drive.box is not None:
        raise MotionError("The box must be supported with both side grips released before the seating press.")

    def inspect(label):
        approach = label == "before" and getattr(drive, "transfer_monitor", None) is not None
        frames = drive.view_box(name, dock, allow_proud=approach)
        save_rgbd_keyframes(drive.sequence.output / "keyframes" / f"green_seating_{label}.npz", frames)
        boxes, _ = drive.vision.inspect(frames)
        state = boxes.get(name)
        report[label] = {"captured_at": frames[-1].captured_at, "lid_deg": state.lid_deg if state else None}
        if (state is None or (state.location != dock and not approach) or not state.stable or not state.lid_stable
                or state.lid_deg is None or abs(state.lid_deg) > lid_closed_deg):
            raise MotionError("RGB-D did not confirm a stable closed green box over the dock floor.")
        if drive.markerless:
            epochs = drive.vision.epochs(frames)
            poses = [drive.vision.estimate_body(name, epoch, minimum_views=2, support=dock) for epoch in epochs]
        else:
            poses = [drive.vision.body_pose(name, frame) for frame in frames]
        poses = [body for body in poses if body is not None]
        on_target = [move.support.contains(body) or (approach and over_slot(body, move.support)) for body in poses[-2:]]
        if len(poses) < 2 or not all(on_target):
            raise MotionError("Two fresh observations did not locate the box within the dock tolerances.")
        body = poses[-1]
        actual = apply(body, BOTTOM)
        if np.max(np.linalg.norm(actual - apply(poses[-2], BOTTOM), axis=1)) > .001:
            raise MotionError("The box continued moving at the dock during the seating inspection.")
        tolerance = PLANE_FIT_TOLERANCE_M if drive.markerless else move.support.vertical_tolerance_m
        errors = floor_errors(body, move.support, after_press=False, tolerance=tolerance)
        report[label].update(pose=body.tolist(), floor_error_m=errors.tolist())
        if label == "after":
            floor_errors(body, move.support, after_press=True, tolerance=tolerance)
        drive.last_views[name] = frames
        return body

    body = inspect("before")
    before = report["before"]["floor_error_m"]
    tolerance = min(move.support.vertical_tolerance_m, PLANE_FIT_TOLERANCE_M) if drive.markerless else move.support.vertical_tolerance_m
    # The press point is above the center. A low corner may already be on the floor.
    proud = max(0., float(np.mean(before)))
    seating_travel = proud if max(before) > tolerance else 0.
    stroke = proud + .0014
    drive.clock.state = State.SEAT_BOX
    arm = drive.main
    lid = drive.paths[name][1]
    green_profile = drive.params.get("box_rgbd_geometry", {}).get("boxes", {}).get(name)
    if green_profile:
        bounds = np.asarray(green_profile["lid_bounds_m"])
        top = np.r_[bounds[:, :2].mean(axis=0), bounds[1, 2]]
        closed = np.asarray(green_profile["body_from_closed_lid"])
    else:
        # The tagged and markerless stations use the same machined lid.
        closed = np.asarray(drive.params["green_body_from_closed_lid"])
        top = np.array([.0625, .0625, .002])
    surface = apply(body @ closed, top)
    up = body[:3, 2]
    planner = drive.sync_scene(0, lid)
    arm.set_gap(planner, PUSH_GAP_M)
    vertices = finger_points_in_flange(drive.stage, arm.robot, arm_home(drive.stage, arm.robot.root), PUSH_GAP_M)

    def approach():
        for yaw in (0., 90., 45., -45., 180., -90.):
            axis = np.deg2rad(yaw)
            attitude = downward_attitude(np.array([np.cos(axis), np.sin(axis), 0.]))
            pad = leading_pad(vertices, attitude, -up)
            touch = surface - attitude @ pad
            above = touch + .025 * up
            for seed in (arm.q(), drive.sequence.observe1, drive.opening.candidate["approach_joints_rad"]):
                try:
                    paths = drive.hover_joints(0, above, attitude, seed, -up, planner)
                    near = planner.cartesian(paths[-1][-1], touch + .003 * up, attitude, arm.gap(), fine=True)
                    planner.cartesian(near[-1], touch - stroke * up, attitude, arm.gap(),
                                      fine=True, fingers_touch=True)
                except MotionError:
                    continue
                return [*paths, near], attitude, pad, touch
        raise MotionError("No collision-free fingertip approach to the middle of the closed lid.")

    paths, attitude, pad, touch = planner.collision.prefer_clear_path(approach)
    drive.contacts.lid_history.clear()
    drive.contacts.watch_box_contacts((lid,))
    drive.contacts.lid_mode = "seat_approach"
    # The qualified closed-lid fingertip target is independent of the payload's support-load limit.
    from isaac_lid_drive import SEATED_LID_TARGET_N

    target_n = SEATED_LID_TARGET_N
    contact_witness = None
    try:
        for path in paths:
            arm.run_path(path, .32)
        arm.settle(.20)
        baseline = arm.joint_efforts()
        drive.contacts.lid_mode = "seat_press"

        def load():
            q = arm.q()
            point = apply(arm.robot.flange(q), pad)
            linear, _ = arm.robot.point_jacobians(q, point)
            vertical = linear.T @ up
            if not np.isfinite(vertical).all() or np.linalg.norm(vertical) < .025:
                raise MotionError("The wrist cannot resolve downward seating force in this pose.")
            result = -float(vertical @ (arm.joint_efforts() - baseline)) / float(vertical @ vertical)
            if not np.isfinite(result):
                raise MotionError("The wrist effort sample for the seating press is invalid.")
            return result

        # The rigid support produced a contact spike at a 0.126 mm step in commissioning.
        heights = np.r_[np.linspace(.003, .0004, 21), np.arange(.000394, -stroke, -.000006)]
        first_contact = None
        last_floor_check = np.inf
        for height in heights:
            planner = drive.sync_scene(0, lid)
            path = planner.cartesian(arm.q(), touch + height * up, attitude, arm.gap(), fine=True, fingers_touch=True)
            arm.run_path(path, .13, settle=.08)
            estimate = load()
            with journal.open("a") as stream:
                print(json.dumps({"t_s": drive.clock.steps * arm.dt, "height_m": height,
                                  "rotary_downward_N": estimate}), file=stream)
            if estimate > 3.:
                record_or_raise(drive, "press_force",
                                MotionError("The seating press exceeded the green lid's 3 N contact limit."), estimated_N=estimate)
            if estimate >= target_n:
                arm.settle(.10)
                held = load()
                if held > 3.:
                    record_or_raise(drive, "press_force",
                                    MotionError("The seating press exceeded the green lid's 3 N contact limit."), estimated_N=held)
                if held >= target_n:
                    if first_contact is None:
                        first_contact = height
                    if first_contact - height < seating_travel:
                        if not drive.markerless or last_floor_check - height < .5 * tolerance:
                            continue
                        last_floor_check = height
                        measured = drive.vision.estimate_body(name, drive.views(), seed=body, minimum_views=2)
                        if measured is None or max(abs(floor_errors(measured, move.support, after_press=False,
                                                                   tolerance=tolerance))) > tolerance:
                            continue
                    report["estimated_downward_N"] = [estimate, held]
                    report["contact_height_m"] = float(height)
                    break
        else:
            raise MotionError("Rotary effort did not confirm a gentle lid press within the calibrated stroke.")
        contact_witness = float(drive.contacts.lid_feedback())
        path = planner.cartesian(arm.q(), touch + .025 * up, attitude, arm.gap(), fine=True, fingers_touch=True)
        arm.run_path(path, .20)
    finally:
        # The independent witness is retained for both successes and interrupted approaches.
        with (drive.sequence.output / "seating_press_audit.json").open("w") as stream:
            json.dump({"held_contact_N": contact_witness,
                       "last_physics_contact_N": float(drive.contacts.lid_force),
                       "peak_physics_lid_contact_N": drive.contacts.max_force.get("lid", 0.),
                       "physics_step": drive.clock.steps}, stream)
        drive.contacts.lid_mode = None
        drive.contacts.watch_box_contacts(())
    drive.settle(.25)
    inspect("after")
    report["verified"] = True
