"""Move a full box to a reachable overhang while its weight remains on the table."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from green_box_placement import CENTER
from station_geometry import MotionError, apply
from transfer_monitor import record_or_raise


def slide_to_overhang(drive, edge_x, *, center_margin_m):
    move = drive.moves["GreenBox", "Dock_B"]
    support = drive.support["GreenBox"]["WhiteTable"]
    origin_command = drive.body_goal.copy()
    pad_heights = np.array([local[2, 3] for local in drive.local_grips])
    height_trim = np.zeros(2)
    drive.clamp_target_n = 11.9
    ledger = drive.sequence.output / "supported_slide.jsonl"

    def see():
        sample = drive.box_telemetry("GreenBox")
        seen = drive.vision.estimate_body("GreenBox", sample.frames, seed=drive.body_goal, minimum_views=2)
        if seen is None:
            raise MotionError("RGB-D lost the box during the supported tabletop slide.")
        return seen, sample

    def balance(command, target_z):
        loads = drive.pad_load_feedback()
        height_trim[:] += np.clip(.000025 * (target_z - loads[:, 1]), -.000055, .000055)
        if max(abs(height_trim)) > .0024:
            record_or_raise(drive, "slide_trim",
                            MotionError("The supported slide reached the screened 2.4 mm grip adjustment."))
        for local, height in zip(drive.local_grips, pad_heights + height_trim, strict=True):
            local[2, 3] = height
        step = np.clip(.000018 * (drive.clamp_target_n - loads[:, 0]), -.000085, .000085)
        drive.inset = np.clip(drive.inset + step, -.012, .006)
        drive.servo(command, adjust=False)
        drive.hold_commands()
        drive.settle(.085)

    target_z = 1.75
    stable = 0
    for tick in range(90):
        balance(origin_command, target_z)
        loads = drive.pad_load_feedback()
        stable = stable + 1 if max(abs(loads[:, 1] - target_z)) < .24 and min(loads[:, 0]) > 8.4 else 0
        if (tick % 5 == 0 or stable == 5) and not support.contains(see()[0]):
            record_or_raise(drive, "slide_support",
                            MotionError("The box left its starting support during slide preparation."))
        if stable >= 5:
            break
    else:
        record_or_raise(drive, "slide_load",
                        MotionError("The two arms did not take their share of the tabletop load."))
    origin, sample = see()
    center = apply(origin, CENTER)
    pads = apply(np.linalg.inv(origin), drive.measured_pads)
    rotations = [g[:3, :3].T @ origin[:3, :3] for g in sample.world_from_grippers]
    jaw = np.array(sample.jaw_gap_m)

    def sliding(label):
        seen, sample = see()
        delta = apply(seen, CENTER) - center
        drift = np.linalg.norm(drive.measured_pads - apply(seen, pads), axis=1)
        angles = [np.rad2deg(Rotation.from_matrix(seen[:3, :3].T @ g[:3, :3] @ r).magnitude())
                  for g, r in zip(sample.world_from_grippers, rotations, strict=True)]
        with ledger.open("a") as file:
            print(json.dumps({"stage": label, "t_s": drive.clock.steps * drive.main.dt, "delta_m": delta.tolist(),
                              "relative_pad_m": drift.tolist(), "rotation_deg": angles,
                              "estimated_vertical_N": list(sample.arm_vertical_forces_n)}), file=file)
        if max(drift) > drive.box_slip_limit_m or max(angles) > move.max_rotation_slip_deg:
            record_or_raise(drive, "slide_slip",
                            MotionError("The box slipped relative to its initial tabletop grasp."))
        if max(abs(sample.jaw_gap_m - jaw)) > move.max_gap_change_m:
            record_or_raise(drive, "slide_gap",
                            MotionError("The jaw aperture left its initial tabletop grasp tolerance."))
        if (abs(delta[1]) > .0025 or abs(delta[2]) > .002 or sample.residual_vertical_load_n >= move.min_airborne_load_n
                or center[0] + delta[0] < edge_x + .014):
            record_or_raise(drive, "slide_support",
                            MotionError("The box lost its supported position during the slide."))
        return seen, sample, max(drift)

    # The far start tracked approximately 1.6 mm behind the wrists during the measured slide.
    stroke = min(0., max(edge_x + .014 - center[0], edge_x + center_margin_m - center[0] - .0016))
    count = max(1, int(np.ceil(abs(stroke) / .0002)))
    for tick, dx in enumerate(np.linspace(0., stroke, count + 1)[1:], 1):
        target = origin_command.copy()
        target[0, 3] += dx
        balance(target, target_z)
        if tick % 3 == 0:
            drift = sliding("slide")[2]
            if drive.transfer_monitor is None and drift > .00165:
                drive.hold_commands()
                drive.settle(.18)
                drift = sliding("settled_slide")[2]
            if drift >= .00175:
                target_z = 1.84
    reached, _, _ = sliding("edge_reached")
    for tick in range(80):
        balance(drive.body_goal, .10)
        if tick % 4 == 0 and sliding("unload")[1].residual_vertical_load_n < .60:
            break
    else:
        record_or_raise(drive, "slide_unload",
                        MotionError("The table did not take the weight of the stopped box."))
    drive.hold_commands()
    drive.settle(.25)
    settled, sample, _ = sliding("supported")
    if (np.linalg.norm(apply(reached, CENTER) - apply(settled, CENTER)) > .00075
            or sample.residual_vertical_load_n > move.max_supported_load_n):
        record_or_raise(drive, "slide_unload",
                        MotionError("The tabletop position or individual hand loads did not settle."))

    def on_table():
        seen, sample = see()
        if (np.linalg.norm(apply(seen, CENTER) - apply(settled, CENTER)) > drive.box_slip_limit_m
                or sample.residual_vertical_load_n >= move.min_airborne_load_n):
            record_or_raise(drive, "slide_release",
                            MotionError("The supported box moved while the side fingers withdrew."))
        return seen, sample

    initial = drive.inset.copy()
    for tick, fraction in enumerate(np.linspace(0., 1., 48)[1:], 1):
        drive.inset = (1. - fraction) * initial - .012 * fraction
        drive.servo(drive.body_goal, adjust=False)
        if tick % 5 == 0:
            on_table()
    drive.hold_commands()
    drive.settle(.25)
    seen, sample = on_table()
    if sample.residual_vertical_load_n > move.max_supported_load_n:
        record_or_raise(drive, "slide_release",
                        MotionError("The table did not retain the box when both grips opened."))
    for i, arm in enumerate(drive.arms):
        outward = -(drive.body_goal[:3, :3] @ drive.inward[i])
        flange = arm.robot.flange(arm.q())
        planner = drive.sync_scene(i, drive.paths["GreenBox"][0])
        for retreat, rise in ((0., 0.), (.008, .016), (.012, .028), (.018, .020), (.026, 0.), (.010, .042)):
            nodes = None
            try:
                end = arm.q()
                if retreat or rise:
                    nodes = planner.cartesian(end, flange[:3, 3] + retreat * outward + [0., 0., rise],
                                              flange[:3, :3], arm.gap())
                    end = nodes[-1]
                for width in np.linspace(arm.gap()[0], drive.target_mixed_openings[i], 17):
                    planner.collision.require_clear(end, float(width))
            except MotionError:
                continue
            if nodes is not None:
                arm.run_path(nodes, .30)
                drive.settle(.09)
            break
        else:
            raise MotionError("No clear withdrawal permits the underside aperture change.")
        seen, _ = on_table()
    drive.sequence.report["supported_table_slide"] = {"original_pose": origin.tolist(), "edge_pose": seen.tolist(),
                                                      "measured_translation_m": (apply(seen, CENTER) - center).tolist()}
    return seen
