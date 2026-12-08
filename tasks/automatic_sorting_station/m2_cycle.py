"""Drive one physical gripper through the same local cycle used in the GPU prescreen."""

import numpy as np
from m2_jaw import LostCarriedTube, set_width_target, smooth_fraction, travel_samples


def cycle(
    world,
    arm,
    robot,
    plan,
    hz,
    sample,
    arm_gravity_control=False,
    lift_only=False,
    hold_s=0.1,
    observe_step=None,
    stop_on_missed_pickup=False,
    insertion_agent=None,
    recover_grip=False,
):
    axes = [arm.dof_names.index(i) for i in robot.arm_names]
    jaws = [
        arm.dof_names.index(i) for i in ("gripper", "gripper_joint1", "gripper_joint2")
    ]
    pre, contact, lift = (
        np.array(plan[key])
        for key in ("pregrasp_joints", "grasp_joints", "lift_joints")
    )
    if robot.padded_jaw:
        robot.padded_jaw.check_route(plan)
    opened = robot.opening(plan.get("entry_gap_m", 0.030))
    closed = robot.opening(plan.get("closed_gap_m", 0.007))
    clamp = np.zeros((1, 2))
    refined = "descent" in plan
    if refined:
        # The vertical command slider has no real moving counterpart. Keep the
        # calibrated six arm drives intact outside the separate diagnostic control.
        driven = (axes if arm_gravity_control else []) + jaws[:1]
        limits = arm.get_max_efforts(joint_indices=driven)

    independent = bool(robot.padded_jaw and robot.padded_jaw.direct_finger_drives)
    metered = independent and robot.padded_jaw.slider_effort_limit_n is not None
    if metered:
        arm.set_max_efforts(
            np.full((1, 2), robot.padded_jaw.slider_effort_limit_n, dtype=np.float32),
            joint_indices=jaws[1:],
        )

    def advance(n):
        if refined:
            gravity = arm.get_generalized_gravity_forces(joint_indices=driven)
            sliders = (
                arm.get_generalized_gravity_forces(joint_indices=jaws[1:])
                if metered
                else clamp
            )
            arm.set_joint_efforts(
                np.concatenate((np.clip(gravity, -limits, limits), sliders), axis=1),
                joint_indices=driven + jaws[1:],
            )
        for _ in range(n):
            world.step(render=False)
            if observe_step is not None:
                observe_step()

    def follow(points, trace=None, widths=None, monitor=None, inspect=None):
        subdivisions = min(8, hz // 30) if independent else 1
        if widths is not None:
            points = np.column_stack((points, widths))
        for tick, target in enumerate(
            travel_samples(np.asarray(points), subdivisions, metered), 1
        ):
            if widths is not None:
                jaw(target[-1])
                target = target[:-1]
            arm.set_joint_position_targets(target[None], joint_indices=axes)
            advance(hz // (30 * subdivisions))
            if monitor is not None and tick % subdivisions == 0:
                monitor()
            if trace is not None and tick % subdivisions == 0:
                row = measured(target)
                row["commanded_joints"] = target.tolist()
                trace.append(row)
            if inspect is not None and tick % subdivisions == 0 and inspect(target):
                return target

    def move(a, b, ticks):
        if "descent" in plan:
            if np.array_equal(a, pre):
                points = plan["descent"]
            elif np.array_equal(b, pre):
                points = plan["descent"][::-1]
            elif np.array_equal(a, lift):
                points = plan["lift"][::-1]
            else:
                points = plan["lift"]
            follow(points)
            return
        for t in range(1, ticks + 1):
            u = t / ticks
            target = a + (b - a) * u * u * (3 - 2 * u)
            arm.set_joint_position_targets(target[None], joint_indices=axes)
            advance(hz // 30)

    def jaw(value):
        set_width_target(arm, jaws, np.array([[value]]), robot.padded_jaw)

    def jaw_width():
        left, right = arm.get_joint_positions(joint_indices=jaws[1:])[0]
        return float(left - right)

    def measured(target):
        row = sample()
        q = arm.get_joint_positions(joint_indices=axes)[0]
        slides = arm.get_joint_positions(joint_indices=jaws)[0]
        row.update(
            q_rad=q.tolist(),
            jaw_positions_m=slides.tolist(),
            slider_width_mm=float(1000 * (slides[1] - slides[2])),
            flange_error_mm=(
                1000 * (robot.flange(q)[:3, 3] - robot.flange(target)[:3, 3])
            ).tolist(),
        )
        return row

    arm.set_joint_positions(pre[None], joint_indices=axes)
    arm.set_joint_velocities(np.zeros((1, 6)), joint_indices=axes)
    arm.set_joint_position_targets(pre[None], joint_indices=axes)
    arm.set_joint_positions(
        np.array([[opened, opened / 2, -opened / 2]]), joint_indices=jaws
    )
    jaw(opened)
    pickup_decision = None
    if recover_grip:
        from m2_pick_recovery import recover_grasp

        advance(1)

        def move_open(points):
            follow(points)
            advance(hz // 8)

        plan, pickup_decision = recover_grasp(
            insertion_agent,
            plan,
            lambda: arm.get_joint_positions(joint_indices=axes)[0],
            move_open,
        )
        if plan is None:
            return {
                "pickup_agent": pickup_decision,
                "cleared_mouth_while_gripped": False,
                "held_throughout": False,
                "lift_mm": 0.0,
            }
        pre, contact, lift = (
            np.asarray(plan[key])
            for key in ("pregrasp_joints", "grasp_joints", "lift_joints")
        )
    capture_widths = None
    if "descent_widths_m" in plan:
        capture_widths = [robot.opening(gap) for gap in plan["descent_widths_m"]]
        follow(plan["descent"], widths=capture_widths)
    else:
        move(pre, contact, 7)
    at_entry = opened if capture_widths is None else capture_widths[-1]
    if metered:
        advance(hz // 8)
        for tick in range(1, 61):
            jaw(at_entry + (closed - at_entry) * smooth_fraction(tick / 60))
            advance(hz // 120)
    else:
        jaw(closed)
    if "descent" in plan and not robot.padded_jaw:
        from v4_sequence import GRASP_EFFORT_N

        force = GRASP_EFFORT_N / 2
        clamp[:] = [-force, force]
    advance(hz // 8 if metered else (18 if refined else 5) * (hz // 30))
    start = measured(contact)
    trace = []
    if metered and refined:
        follow(plan["lift"], trace)
    else:
        move(contact, lift, 9)
    hold = []
    held_widths = []
    remaining = max(1, round(hz * hold_s))
    while remaining:
        steps = min(hz // 30, remaining)
        advance(steps)
        hold.append(sample())
        held_widths.append(jaw_width())
        remaining -= steps
    apex = measured(lift)
    result = {
        "gravity_feedforward": refined,
        "arm_gravity_control": arm_gravity_control,
        "applied_pad_effort_N": clamp[0].tolist(),
        "lift_mm": 1000 * (apex["tube_z_m"] - start["tube_z_m"]),
        "at_close": start,
        "at_apex": apex,
        "cleared_mouth_while_gripped": apex["bottom_over_mouth_m"] > 0
        and len(apex["contact_fingers"]) == 2
        and (not robot.padded_jaw or len(apex["contact_pad_fingers"]) == 2),
    }
    if pickup_decision is not None:
        result["pickup_agent"] = pickup_decision
    if trace:
        result["lift_trace"] = trace
    if robot.padded_jaw and robot.padded_jaw.direct_finger_drives:
        result["hold_s"] = hold_s
        result["hold_z_range_mm"] = float(1000 * np.ptp([r["tube_z_m"] for r in hold]))
        result["held_throughout"] = all(
            r["bottom_over_mouth_m"] > 0
            and len(r["contact_pad_fingers"]) == 2
            and all(load > 0 for load in r["pad_normal_load_N"].values())
            for r in hold
        )
        result["cleared_mouth_while_gripped"] &= result["held_throughout"]
    if robot.padded_jaw:
        result["padded_jaw"] = robot.padded_jaw.report()
        result["supplemental_slider_effort_N"] = result.pop("applied_pad_effort_N")
    print(
        "measured lift mm",
        result["lift_mm"],
        "apex contacts",
        apex["contact_fingers"],
        flush=True,
    )
    if lift_only or (
        stop_on_missed_pickup and not result["cleared_mouth_while_gripped"]
    ):
        return result
    if insertion_agent is not None:

        def check_carried():
            # A tube between the two pads keeps the sliders apart. Compare
            # their readback with the unloaded close command at the precision
            # actually observed during this pickup's stationary hold.
            width = jaw_width()
            if width <= closed + max(np.ptp(held_widths), np.spacing(np.float32(closed))):
                raise LostCarriedTube(
                    f"The jaw reached its empty close width ({1000 * width:.4f} mm)"
                )
            return width

        def move_loaded(path):
            follow(path, monitor=check_carried)
            advance(hz // 8)
            check_carried()
            return arm.get_joint_positions(joint_indices=axes)[0]

        plan, decision = insertion_agent(plan, np.asarray(apex["q_rad"]), move_loaded)
        result["insertion_agent"] = decision
        if plan is None:
            return result
    if independent and refined:
        # The default return leaves the tube 2 mm above its original seat.
        # Open before the position drive can press the tube into its floor.
        return_trace = []
        if insertion_agent is not None:
            from m2_insertion_feedback import guided_feed

            plan = guided_feed(
                insertion_agent,
                plan,
                decision,
                follow,
                lambda: arm.get_joint_positions(joint_indices=axes)[0],
                move_loaded,
                check_carried,
                return_trace,
            )
            if plan is None:
                result["return_trace"] = return_trace
                return result
            return_path = plan["return_path"]
        else:
            return_path = plan.get("return_path", plan["lift"][:0:-1])
            start_index = 0
            if "observation_moves" in plan:
                result["observation_replay"] = []
                for view in plan["observation_moves"]:
                    stop = view["stop"]
                    follow(return_path[start_index : stop + 1])
                    advance(hz // 8)
                    result["observation_replay"].append(measured(return_path[stop]))
                    start_index = stop
            trace = return_trace if metered else None
            if "replay_alignment_end" in plan:
                stop = plan["replay_alignment_end"]
                if not start_index <= stop < len(return_path) - 1:
                    raise ValueError("Recorded alignment stop is outside the return path")
                # The recorded feed had its own speed ramp after wrist alignment.
                follow(return_path[start_index : stop + 1], trace)
                start_index = stop
            follow(return_path[start_index:], trace)
        if return_trace:
            result["return_trace"] = return_trace
        result["before_release"] = measured(return_path[-1])
    else:
        move(lift, contact, 9)
    if "descent" in plan:
        clamp.fill(0)
    withdraw_widths = (
        capture_widths[-2::-1]
        if capture_widths is not None and "withdrawal" not in plan
        else None
    )
    release_width = opened if withdraw_widths is None else withdraw_widths[0]
    if metered:
        for tick in range(1, 31):
            jaw(closed + (release_width - closed) * smooth_fraction(tick / 30))
            advance(hz // 120)
    else:
        jaw(release_width)
        advance(4 * (hz // 30))
    if independent and refined:
        follow(plan.get("withdrawal", plan["descent"][-2::-1]), widths=withdraw_widths)
    else:
        move(contact, pre, 7)
    result["at_withdrawal"] = measured(pre)
    return result
