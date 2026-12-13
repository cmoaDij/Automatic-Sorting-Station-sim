"""Drive one physical gripper through the same local cycle used in the GPU prescreen."""

import numpy as np
from m2_jaw import LostCarriedTube, set_width_target, smooth_fraction, travel_samples


SCANNER_TRANSFER_PHASES = (
    "scanner_entry",
    "scanner_low_wrist_limit",
    "scanner_high_wrist_limit",
    "scanner_heading_restored",
    "back_above_source_slot",
)


def finish_physics_steps(world, steps):
    while True:
        try:
            next(steps)
        except StopIteration as result:
            return result.value
        world.step(render=False)


def cycle(world, *args, **kwargs):
    return finish_physics_steps(world, cycle_steps(world, *args, **kwargs))


def cycle_steps(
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
    target_contact=None,
    control_hz=240,
    command_array=np.asarray,
    record_control=None,
    pickup_overlay=None,
    at_pregrasp=False,
):
    axes = [arm.dof_names.index(i) for i in robot.arm_names]
    jaws = [
        arm.dof_names.index(i) for i in ("gripper", "gripper_joint1", "gripper_joint2")
    ]
    pre, contact, lift = (
        np.array(plan[key])
        for key in ("pregrasp_joints", "grasp_joints", "lift_joints")
    )
    phases = tuple(view.get("phase") for view in plan.get("observation_moves", ()))
    scanner_trial = any(phase is not None for phase in phases)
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
    if command_array is np.asarray:
        clip, concatenate = np.clip, np.concatenate
    else:
        import torch

        clip, concatenate = torch.clamp, torch.cat
    if scanner_trial:
        if (
            phases != SCANNER_TRANSFER_PHASES
            or target_contact is None
            or not independent
            or not refined
            or insertion_agent is not None
        ):
            raise ValueError(
                "A scanner replay requires the ordered wrist sweep and physical target contact reports"
            )
        returning = plan["return_path"]
        stops = [view["stop"] for view in plan["observation_moves"]]
        boundaries = [0, *stops, len(returning) - 1]
        if not np.allclose(returning[0], lift) or np.any(np.diff(boundaries) <= 0):
            raise ValueError(
                "The scanner route must connect the lift apex to an insertion after the sweep"
            )
    if metered:
        effort = plan.get("pickup_effort_limit_n", robot.padded_jaw.slider_effort_limit_n)
        arm.set_max_efforts(
            command_array(np.full((1, 2), effort, dtype=np.float32)),
            joint_indices=jaws[1:],
        )
    carrying = False
    lost_contact_step = None

    def advance(n):
        nonlocal lost_contact_step
        if refined:
            gravity = arm.get_generalized_gravity_forces(joint_indices=driven)
            sliders = (
                arm.get_generalized_gravity_forces(joint_indices=jaws[1:])
                if metered
                else command_array(clamp)
            )
            arm.set_joint_efforts(
                concatenate((clip(gravity, -limits, limits), sliders), axis=1),
                joint_indices=driven + jaws[1:],
            )
        for step in range(n):
            if record_control is not None and step % (hz // control_hz) == 0:
                record_control()
            yield
            if observe_step is not None:
                observe_step()
            if carrying and lost_contact_step is None and not target_contact():
                lost_contact_step = world.current_time_step_index

    def follow(points, trace=None, widths=None, monitor=None, inspect=None, rate_scale=1, pickup_phase=None):
        subdivisions = min(control_hz // 30, hz // 30) if independent else 1
        if widths is not None:
            points = np.column_stack((points, widths))
        for tick, target in enumerate(
            travel_samples(np.asarray(points), subdivisions * rate_scale, metered), 1
        ):
            if pickup_phase:
                width = opened if pickup_phase == "descent" else closed
                if widths is not None:
                    width, target = target[-1], target[:-1]
                target, width = pickup_overlay(target, width, pickup_phase)
                jaw(width)
            elif widths is not None:
                jaw(target[-1])
                target = target[:-1]
            arm.set_joint_position_targets(command_array(target[None]), joint_indices=axes)
            yield from advance(hz // (30 * subdivisions))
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
            yield from follow(points)
            return
        for t in range(1, ticks + 1):
            u = t / ticks
            target = a + (b - a) * u * u * (3 - 2 * u)
            arm.set_joint_position_targets(command_array(target[None]), joint_indices=axes)
            yield from advance(hz // 30)

    def follow_now(*args, **kwargs):
        # The existing recovery and insertion callbacks run synchronously.
        return finish_physics_steps(world, follow(*args, **kwargs))

    def jaw(value):
        set_width_target(arm, jaws, command_array([[value]]), robot.padded_jaw)

    def pickup_hold(width, ticks, phase):
        for _ in range(ticks):
            target, corrected_width = pickup_overlay(contact, width, phase)
            arm.set_joint_position_targets(command_array(target[None]), joint_indices=axes)
            jaw(corrected_width)
            yield from advance(hz // control_hz)

    def jaw_width():
        left, right = arm.get_joint_positions(joint_indices=jaws[1:])[0]
        return float(left - right)

    def measured(target):
        row = sample()
        q = np.asarray(row["q_rad"]) if command_array is not np.asarray else arm.get_joint_positions(joint_indices=axes)[0]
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

    if not at_pregrasp:
        arm.set_joint_positions(command_array(pre[None]), joint_indices=axes)
        arm.set_joint_velocities(command_array(np.zeros((1, 6))), joint_indices=axes)
        arm.set_joint_position_targets(command_array(pre[None]), joint_indices=axes)
        arm.set_joint_positions(
            command_array([[opened, opened / 2, -opened / 2]]), joint_indices=jaws
        )
    jaw(opened)
    pickup_decision = None
    if recover_grip:
        from m2_pick_recovery import recover_grasp

        yield from advance(1)

        def move_open(points):
            follow_now(points)
            finish_physics_steps(world, advance(hz // 8))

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
    if pickup_overlay is not None:
        yield from follow(plan["descent"], widths=capture_widths, pickup_phase="descent")
    elif capture_widths is not None:
        yield from follow(plan["descent"], widths=capture_widths)
    else:
        yield from move(pre, contact, 7)
    at_entry = opened if capture_widths is None else capture_widths[-1]
    if metered:
        if pickup_overlay is None:
            yield from advance(hz // 8)
            for tick in range(1, 61):
                jaw(at_entry + (closed - at_entry) * smooth_fraction(tick / 60))
                yield from advance(hz // 120)
        else:
            yield from pickup_hold(at_entry, control_hz // 8, "settle")
            for tick in range(1, 61):
                width = at_entry + (closed - at_entry) * smooth_fraction(tick / 60)
                yield from pickup_hold(width, 1, "squeeze")
    else:
        jaw(closed)
    if "descent" in plan and not robot.padded_jaw:
        from v4_sequence import GRASP_EFFORT_N

        force = GRASP_EFFORT_N / 2
        clamp[:] = [-force, force]
    if pickup_overlay is None:
        yield from advance(hz // 8 if metered else (18 if refined else 5) * (hz // 30))
    else:
        yield from pickup_hold(closed, control_hz // 8, "squeeze")
    start = measured(contact)
    trace = []
    if metered and refined:
        yield from follow(plan["lift"], trace, rate_scale=plan.get("lift_time_scale", 1),
                          pickup_phase="lift" if pickup_overlay is not None else None)
    else:
        yield from move(contact, lift, 9)
    hold = []
    held_widths = []
    remaining = max(1, round(hz * hold_s))
    while remaining:
        steps = min(hz // 30, remaining)
        yield from advance(steps)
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
    if metered:
        result["pickup_effort_limit_n"] = effort
    print(
        "measured lift mm",
        result["lift_mm"],
        "apex contacts",
        apex["contact_fingers"],
        flush=True,
    )
    if lift_only:
        return result
    if not result["cleared_mouth_while_gripped"] and (stop_on_missed_pickup or scanner_trial):
        if scanner_trial:
            result["scanner_transfer"] = {
                "outcome": "blocked",
                "phase": "pickup",
                "reason": "The tube did not clear the mouth under opposed pad contact",
            }
        return result
    carrying = target_contact is not None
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
            follow_now(path, monitor=check_carried)
            finish_physics_steps(world, advance(hz // 8))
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
                follow_now,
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

                def check_scanner_contact():
                    if lost_contact_step is not None:
                        raise LostCarriedTube(
                            f"Scanner round trip lost target pad contact at step {lost_contact_step}"
                        )

                for view in plan["observation_moves"]:
                    stop = view["stop"]
                    if scanner_trial:
                        start_step = world.current_time_step_index
                        print("Scanner replay started", view["phase"], flush=True)
                    try:
                        yield from follow(
                            return_path[start_index : stop + 1],
                            monitor=check_scanner_contact if scanner_trial else None,
                        )
                        yield from advance(hz // 8)
                        if scanner_trial:
                            check_scanner_contact()
                    except LostCarriedTube as exc:
                        result["scanner_transfer"] = dict(
                            outcome="blocked", phase=view["phase"], reason=str(exc),
                            last_sample=measured(return_path[stop]),
                        )
                        print(str(exc), flush=True)
                        return result
                    checkpoint = measured(return_path[stop])
                    if scanner_trial:
                        checkpoint.update(
                            phase=view["phase"], start_step=start_step,
                            end_step=world.current_time_step_index,
                        )
                        print("Scanner replay finished", view["phase"], flush=True)
                    result["observation_replay"].append(checkpoint)
                    start_index = stop
                if scanner_trial:
                    result["scanner_transfer"] = dict(outcome="completed")
            trace = return_trace if metered else None
            if "replay_alignment_end" in plan:
                stop = plan["replay_alignment_end"]
                if not start_index <= stop < len(return_path) - 1:
                    raise ValueError("Recorded alignment stop is outside the return path")
                # The recorded feed had its own speed ramp after wrist alignment.
                yield from follow(return_path[start_index : stop + 1], trace)
                start_index = stop
            yield from follow(return_path[start_index:], trace)
        if return_trace:
            result["return_trace"] = return_trace
        result["before_release"] = measured(return_path[-1])
    else:
        yield from move(lift, contact, 9)
        result["before_release"] = measured(contact)
    carrying = False
    if target_contact is not None:
        before = result["before_release"]
        contact_field = "contact_pad_fingers" if robot.padded_jaw else "contact_fingers"
        result["first_target_contact_loss_step"] = lost_contact_step
        result["grip_retained_until_release"] = (
            lost_contact_step is None and len(before[contact_field]) == 2
        )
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
            yield from advance(hz // 120)
    else:
        jaw(release_width)
        yield from advance(4 * (hz // 30))
    if independent and refined:
        yield from follow(plan.get("withdrawal", plan["descent"][-2::-1]), widths=withdraw_widths)
    else:
        yield from move(contact, pre, 7)
    result["at_withdrawal"] = measured(pre)
    return result
