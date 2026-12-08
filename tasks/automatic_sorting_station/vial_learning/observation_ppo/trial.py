"""Execute and score one observation-to-observation pick or held placement in native PhysX."""

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from motion import MotionError, Planner, apply
from place_vial import InsertionCalibration, guarded_descent
from simulation.config import State
from station_skills import StationError
from station_vision import Keyframe, held_vial_bottom, matching_color_opening, metric_opening
from vial_learning.goal_pick_native import episode, judge_state
from vial_learning.goal_pick_observation import rim_at, survey_rack
from vial_learning.goal_pick_policy import HEIGHT_M, load_policy
from vial_learning.lk_circle import TrackingLost
from vial_learning.native_skill import GRIP
from vial_learning.rgb_circle import measure_rgb, rgb_history
from vision import slot_center

from .policy import PHASES, read_policy
from .slot_flow import SlotFlow, paint
from .held_tool import estimate_bottom
from .grip_geometry import choose_grip
from .heading import select_heading
from .pick_flow import RegisteredPick
from .vacancy import through_opening


def color_frame(s, renders=1):
    return Keyframe(s.cameras[0].capture(renders), None, s.task.flange(), s.simulation_time())


def checked_goal(s, point):
    actual = s.task.flange()
    error = float(np.linalg.norm(actual[:3, 3] - point))
    angle = float(np.rad2deg(Rotation.from_matrix(s.vertical.T @ actual[:3, :3]).magnitude()))
    if error > .00034 or angle > .45:
        raise MotionError(f"Observation pose error {1000*error:.3f} mm, {angle:.3f} degrees.")
    return dict(position_error_mm=error * 1000., rotation_error_deg=angle)


class FixedOrientationPlanner(Planner):
    """Enforce a continuous fixed attitude between adjacent Cartesian IK solutions."""

    def joint(self, start, end, opening, **contact):
        if np.max(np.abs(end-start)) > np.deg2rad(1.):
            mid = self.robot.flange((start+end)/2.)[:3, :3]
            initial = self.robot.flange(start)[:3, :3]
            if Rotation.from_matrix(initial.T @ mid).magnitude() > np.deg2rad(.8):
                raise MotionError("The inverse kinematics would rotate the fixed wrist between waypoints.")
        return super().joint(start, end, opening, **contact)


def commission(s, config, *, placing=False):
    # Obtain the fixed rack registration before the scored task, with the empty tool.
    views = []
    for q in (s.observe1, s.observe2):
        s.move_j(q)
        views.append((s.cameras[0].capture(8), s.task.flange()))
    rack, rms = survey_rack(s.vision, views)
    # This empty-hand commissioning view is retained only as an independent
    # vacancy cross-check. The policy locks the target anew with a held wrist.
    occupancy = s.vision.inspect_both(*views[0], rack)
    s.report["survey_destination"] = occupancy["Rack_B/" + s.args.destination]
    s.slot_occupancy = occupancy
    home = apply(s.world_from_base, np.asarray(config["base_xyz_m"]))
    yaw = config.get("fixed_yaw_deg")
    s.release_limit = None
    if "initial_yaw_options_deg" in config:
        yaw, s.release_limit = select_heading(s, rack, home, config["initial_yaw_options_deg"], placing=placing)
    if yaw is None or config.get("fixed_pitch_deg", 0.) or config.get("fixed_roll_deg", 0.):
        raise MotionError("This station requires an upright wrist at the scored observation.")
    s.vertical = s.vertical @ Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    s.task.set_gap(.013)
    s.move_j(s.model.solve(home, s.vertical, s.task.q()))
    start = checked_goal(s, home)
    s.planner = s.task.planner = FixedOrientationPlanner(s.model, s.planner.collision)
    s.report["observation_pose"] = dict(world_xyz_m=home.tolist(), orientation=s.vertical.tolist(),
                                        initial_yaw_deg=yaw, planned_release_limit_m=s.release_limit,
                                        optical_rms_px=rms, optical_rack=rack.tolist(), **start)
    return rack, home


class Decisions:
    def __init__(self, model, skill, mode, directory, record):
        self.model, self.skill, self.sample = model, skill, mode == "sample"
        self.directory, self.record = directory, record
        self.prior = None
        self.rows = []
        self.record["decisions"] = []

    def action(self, name, frame, pixel, outline=None):
        image, marked = paint(frame.bgr, pixel, 8, outline)
        history = rgb_history(self.prior, image)
        self.prior = image
        phase = PHASES[self.skill].index(name)
        with torch.inference_mode():
            action, logp, value = self.model.act(torch.from_numpy(history[None]),
                                                torch.tensor([phase]), self.sample)
        raw = action[0].numpy()
        self.rows.append(dict(image=history, phase=phase, action=raw, logp=logp.item(),
                              value=value.item(), reward=-.03, terminal=False))
        entry = dict(phase=name, time_s=frame.captured_at, target_px=None if pixel is None else pixel.tolist(),
                     raw_action=raw.tolist(), flange=frame.world_from_flange.tolist())
        self.record["decisions"].append(entry)
        stem = self.directory / f"{len(self.rows):02d}_{name}"
        for suffix, img in (("_raw.jpg", frame.bgr), ("_marked.jpg", marked)):
            if not cv2.imwrite(str(stem) + suffix, img):
                raise OSError(f"Could not save {stem}{suffix}")
        return np.tanh(raw[:3]), bool(raw[3])

    def finish(self, success):
        if self.rows:
            self.rows[-1]["reward"] += 1. if success else -1.
            self.rows[-1]["terminal"] = True
            np.savez_compressed(self.directory / "waypoints.npz",
                                **{k: np.stack([r[k] for r in self.rows]) for k in self.rows[0]})


def move(s, point, *, touch=False):
    s.move_l(np.asarray(point), s.vertical, touch=touch, percent=30)


def measured_source(s, frame, registered, axes):
    uv = s.vision.project(registered[None], frame.world_from_flange)[0]
    try:
        center, _ = measure_rgb(s.vision, frame, uv, registered[2])
        if np.linalg.norm(center - registered) <= .0025:
            return center
    except MotionError:
        pass
    _, center = s.vision.inner_rim_ellipse(frame.bgr, frame.world_from_flange, registered, axes)
    if np.linalg.norm(center - registered) > .0025:
        raise MotionError("The observed source rim disagrees with its registered cell.")
    return center


def refine_tight_entry(s, rack, address, marker, report, point, requested_width, width, gap, step):
    plan = report["grasp_plan"]
    lip_z = marker.plane_z - (s.vertical @ marker.fingertip)[2]
    clearance_z = lip_z + HEIGHT_M[1]
    neighbor = plan["neighbor_clearance_mm"]
    if (neighbor is None or neighbor >= plan["observed_margin_mm"] or "entry_reobservation" in report
            or point[2] > lip_z or s.task.flange()[2, 3] <= clearance_z
            or marker.hardware_held or marker.center is None):
        return point, width, gap
    # The actor chose to descend. Its near-clearance exposure can refine the
    # same optical cap and gripper aperture before either jaw enters the rack.
    old_center, old_tip = marker.center.copy(), marker.fingertip.copy()
    near = point.copy()
    near[2] = clearance_z
    task = s.task
    telemetry = report["entry_reobservation"] = dict(start_time_s=s.simulation_time(), previous_plan=plan,
                                                      clearance_z_m=clearance_z, temporary_track_losses=0)
    stream = task.wrist_frame_callback

    def clearance_frame():
        try:
            stream()
        except TrackingLost:
            if (task.flange()[2, 3] < clearance_z or task.contacts.unfiltered_jaw_force() >= .12
                    or marker.hardware_held):
                raise
            telemetry["temporary_track_losses"] += 1

    if stream is not None:
        task.wrist_frame_callback = clearance_frame
    try:
        move(s, near)
    finally:
        task.wrist_frame_callback = stream
    if task.contacts.unfiltered_jaw_force() >= .12 or marker.hardware_held:
        raise MotionError("Jaw contact occurred above the observed cap-entry plane.")
    frame = color_frame(s, 6)
    current_center = measured_source(s, frame, marker.rim, rack[:3, :2])
    # Both views identified the same still-seated cap, before any jaw contact.
    center = .5 * (marker.observed + current_center)
    tip, new_gap, new_plan = choose_grip(s, rack, address, center, frame)
    point = point + center - old_center - s.vertical @ (tip - old_tip)
    marker.rebind_at_clearance(frame, center, tip)
    s.optical_grip_center = tip
    telemetry.update(time_s=frame.captured_at, new_plan=new_plan,
                     view_disagreement_mm=float(1000. * np.linalg.norm(current_center - marker.observed)),
                     optical_shift_mm=((center-old_center)*1000.).tolist())
    step["near_clearance_z_m"] = float(near[2])
    return point, min(requested_width, new_gap), new_gap


def score_pick(s, args, rack, home, model, mode, directory, report):
    directory.mkdir()
    agent = Decisions(model, "pick", mode, directory, report)
    goal = rim_at(s.vision, rack, args.source)
    tip = s.model.grasp_in_flange
    anchor = goal - s.vertical @ tip
    jitter = np.random.default_rng(args.seed).uniform(-.00125, .00125, 2)
    anchor[:2] += jitter
    task = s.task
    report.update(start_time_s=s.simulation_time(), start=checked_goal(s, home), source=args.source)
    ok = False
    entry_gap = None
    try:
        task.state = State.APPROACH_PICK
        for name in ("approach", "pregrasp"):
            for _ in range(4):
                frame = color_frame(s, 4)
                uv = s.vision.project(goal[None], frame.world_from_flange)[0]
                in_view = np.all((uv > 8) & (uv < np.array(s.vision.resolution) - 8))
                pixel = None
                if in_view:
                    try:
                        pixel, _ = s.vision.inner_rim_ellipse(frame.bgr, frame.world_from_flange, goal, rack[:3, :2])
                    except MotionError:
                        pass
                residual, advance = agent.action(name, frame, pixel)
                target = anchor.copy()
                if name == "approach":
                    # The upstream local pickup uses an optical approach 46 mm
                    # above the rim-referenced flange. A uniform base height
                    # runs out of arm reach at the far corners.
                    target[2] += .040 + .004 * residual[2]
                else:
                    target[2] += .020 + .003 * residual[2]
                target[:2] += .002 * residual[:2]
                if not advance:
                    target = (target + frame.world_from_flange[:3, 3]) / 2.
                move(s, target)
                if advance:
                    break
            else:
                raise MotionError(f"Pickup {name} did not complete.")
            if name == "approach":
                frame = color_frame(s, 6)
                measured = measured_source(s, frame, goal, rack[:3,:2])
                tip, entry_gap, geometry = choose_grip(s, rack, args.source, measured, frame)
                s.optical_grip_center = tip
                report["grasp_plan"] = geometry
                anchor = measured - s.vertical @ tip
        task.state = State.ALIGN_PICK
        local = directory / "grasp"
        local.mkdir()
        marker = RegisteredPick(s.vision, rack, args.source, tip, measured)
        options = SimpleNamespace(mode=mode, free_attitude=False, image_actor=True, source=args.source,
                                  horizon=8, output=local, noise_scale=.20)
        def refine(point, requested, width, gap, step):
            return refine_tight_entry(s, rack, args.source, marker, report, point, requested, width, gap, step)
        result = episode(s, options, args.grasp_policy, marker, entry_gap=entry_gap, refine_entry=refine)
        result["registered_rim_updates"] = marker.registered_updates
        report["local_grasp"] = result
        if not result["success"]:
            raise MotionError(result.get("error", "Local grasp failed."))
        task.state = State.LIFT
        for _ in range(4):
            frame = color_frame(s, 3)
            residual, advance = agent.action("return", frame, None)
            # The return endpoint is the same commissioned pose; the policy chooses
            # the loaded transit waypoint and when to finish the return.
            waypoint = s.height(home, .247 + .006 * residual[2])
            waypoint[:2] += .004 * residual[:2]
            if not advance:
                waypoint = (waypoint + frame.world_from_flange[:3, 3]) / 2.
            move(s, waypoint)
            if advance:
                move(s, home)
                break
        else:
            raise MotionError("The held return did not finish.")
        report["return_pose"] = checked_goal(s, home)
        marker.confirm_shaft(color_frame(s, 4), s.vial_radius_m)
        _, _, outcome = judge_state(s)
        report["return_grip"] = outcome
        ok = outcome["held"] and not outcome["wrong_tube"] and outcome["lift_mm"] >= 47. and outcome["other_drift_mm"] <= .6
        if not ok:
            raise MotionError("The nominated tube failed the physical return-grip check.")
        return True
    finally:
        task.wrist_frame_callback = None
        report.update(success=bool(ok), end_time_s=s.simulation_time())
        agent.finish(ok)


def verify_opening(s, flow, frame):
    centers = []
    for dr, dc in flow.neighbors:
        offset = flow.pitch * (flow.axes @ [dr, dc])
        nominal = flow.nominal + offset
        try:
            depth = metric_opening(s.vision, frame, nominal, flow.axes)
            color = matching_color_opening(s.vision, frame, nominal, flow.axes, depth)
        except MotionError:
            continue
        if np.linalg.norm(depth - nominal) <= .0025 and np.linalg.norm(color - offset - flow.center) <= .002:
            centers.append(depth - offset)
            if len(centers) == 5:
                break
    if centers:
        return np.median(np.stack(centers), axis=0)
    raise MotionError("Color and depth could not confirm the instructed divider geometry.")


def check_vacancy(s, flow, frame, report, label):
    flow.update(frame)
    visible = flow.pixel is not None and through_opening(s.vision, frame, flow.nominal,
                                                          flow.axes, s.vial_radius_m)
    report.setdefault("vacancy_views", []).append(dict(view=label, time_s=frame.captured_at, clear=visible))
    return visible


def observe_aperture(s, flow, high, report):
    # The held vial can obscure the selected hole. Move the camera laterally
    # at the commissioned clearance until it looks through that same cell.
    camera_offset = s.vertical @ s.vision.flange_from_camera[:3, 3]
    overhead = high.copy()
    overhead[:2] = flow.nominal[:2] - camera_offset[:2]
    for fraction in (.5, 1.):
        viewpoint = s.height(high + fraction * (overhead - high), .250)
        try:
            s.planner.cartesian(s.task.q(), viewpoint, s.vertical, s.task.jaws(), holding=s.task.held)
        except MotionError:
            continue
        move(s, viewpoint)
        if check_vacancy(s, flow, s.keyframe(), report, "clearance_side_view"):
            move(s, high)
            return
    raise MotionError("The held camera could not see through the instructed cell from clearance.")


def verify_insertion(s, flow, end, directory, report, attempt):
    check = s.keyframe()
    flow.update(check)
    record = dict(time_s=check.captured_at, viewpoint=check.world_from_flange[:3,3].tolist())
    report.setdefault("insertion_views", []).append(record)
    path = directory / f"preinsert_{attempt:02d}.npz"
    np.savez_compressed(path, bgr=check.bgr, depth_m=check.depth_m, world_from_flange=check.world_from_flange)
    try:
        if flow.pixel is None:
            raise MotionError("Lost the addressed dividers before insertion.")
        opening = verify_opening(s, flow, check)
        bottom, shaft_in_flange = held_vial_bottom(s.vision, check, s.optical_grip_center,
                                                   s.vial_radius_m, with_axis=True)
        tip = end + s.vertical @ bottom
        direction = s.world_from_base[:3,2]
        at_rim = tip + direction * ((opening[2] - tip[2]) / direction[2])
        shaft_up = -s.vertical @ shaft_in_flange
        shaft_at_rim = tip + shaft_up * ((opening[2] - tip[2]) / shaft_up[2])
        miss = (tip - opening) @ flow.axes
        rim_error = (at_rim - opening) @ flow.axes
        shaft_error = (shaft_at_rim - opening) @ flow.axes
        allowed = s.vision.rack["clear_width_m"] / 2. - s.vial_radius_m
        record.update(error_mm=(miss*1000.).tolist(), rim_error_mm=(rim_error*1000.).tolist(),
                      shaft_error_mm=(shaft_error*1000.).tolist(), metric_shaft_in_flange=shaft_in_flange.tolist(),
                      clearance_mm=allowed*1000.,
                      metric_opening=opening.tolist(), rgb_opening=flow.center.tolist(),
                      surveyed_opening=flow.nominal.tolist(), metric_bottom=bottom.tolist(),
                      planned_flange=end.tolist())
        if np.max(np.abs([miss, rim_error, shaft_error])) >= allowed:
            raise MotionError("The independently measured tube bottom would cross a divider.")
    except MotionError as error:
        record["error"] = str(error)
        raise
    report["preinsert"] = record


def score_place(s, args, rack, home, model, directory, report):
    import omni.replicator.core as rep

    directory.mkdir()
    agent = Decisions(model, "place", args.mode, directory, report)
    # Depth is attached after the real pickup; only the separate verification
    # routines below receive it. Rendering and tracking always use raw color.
    camera = s.cameras[0]
    camera.depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    camera.depth.attach([camera.product.path])
    camera.has_depth = True
    nominal = apply(rack, slot_center(s.vision.rack, "Rack_B", args.destination))
    flow = SlotFlow(s.vision, rack, args.destination, nominal)
    task = s.task
    report.update(start_time_s=s.simulation_time(), start=checked_goal(s, home),
                  slot=args.destination, start_grip=GRIP.held(s.insertion_feedback()))
    cal = InsertionCalibration(.07, .015, .65, .04, .005, coincidence_window_s=.20,
                               release_height_m=.188 if args.destination == "H2" else .193)
    ok = False
    tool_readings = []
    try:
        if not report["start_grip"]:
            raise MotionError("The placement did not start with a physical grip.")
        first = s.keyframe()
        cv2.imwrite(str(directory / "observation.jpg"), first.bgr)
        np.savez_compressed(directory / "observation_rgbd.npz", depth_m=first.depth_m,
                            world_from_flange=first.world_from_flange)
        vacancy = check_vacancy(s, flow, first, report, "observation")
        if flow.pixel is None:
            raise MotionError("The dividers did not identify the nominated cell in the held observation.")
        report["vacancy_confirmed"] = vacancy
        task.wrist_frame_callback = lambda: flow.update(color_frame(s))
        for name in PHASES["place"]:
            for attempt in range(4):
                frame = color_frame(s, 3)
                flow.update(frame)
                residual, advance = agent.action(name, frame, flow.pixel, flow.outline)
                here = frame.world_from_flange[:3, 3]
                if name in ("approach", "align", "insert"):
                    task.state = State.ALIGN_PLACE
                    if flow.pixel is None:
                        raise MotionError(f"The instructed opening was unresolved before {name}.")
                    # Express the RGB target in the release plane rather than in
                    # the oblique plane of the current jaw image.
                    bottom, evidence = estimate_bottom(s.vision, frame.bgr, s.optical_grip_center,
                                                       task.vial_length_m, s.vial_radius_m)
                    if evidence["observed"]:
                        tool_readings.append(bottom)
                    if tool_readings:
                        bottom = np.median(tool_readings, axis=0)
                    agent.record["decisions"][-1]["held_bottom_rgb"] = {**evidence, "in_flange_m": bottom.tolist()}
                    # The registered rim is level in the lab. The commissioned
                    # insertion axis is slightly tilted relative to that plane.
                    # Center the portion of the shaft between its released
                    # bottom and the wall tops, across the full swept aperture.
                    crossing = flow.center - s.vertical @ bottom
                    crossing[:2] += residual[:2] * (.002 if name == "approach" else .0009)
                    end = s.height(crossing, cal.release_height_m)
                    half_run = .5 * (crossing - end)[:2]
                    end = s.height(end + np.r_[half_run, 0.], cal.release_height_m)
                    high = end + (.250 - cal.release_height_m) * s.world_from_base[:3, 2]
                    if name == "approach":
                        high += .004 * residual[2] * s.world_from_base[:3, 2]
                    if name == "approach" and not vacancy and advance:
                        move(s, (here + high) / 2.)
                        vacancy = check_vacancy(s, flow, s.keyframe(), report, "approach_midpoint")
                    if name == "insert" and advance:
                        try:
                            verify_insertion(s, flow, end, directory, report, attempt)
                        except MotionError:
                            if attempt == 3:
                                raise
                            # Expose the same divider and shaft from a nearby
                            # clearance view before asking the RGB actor again.
                            offset = (.002, -.002, .002)[attempt] * flow.axes[:, attempt//2]
                            move(s, s.height(high + offset, .250))
                            continue
                    move(s, high if advance else (here + high) / 2.)
                    if name == "approach" and not vacancy:
                        vacancy = check_vacancy(s, flow, s.keyframe(), report, "approach")
                        if advance and not vacancy:
                            observe_aperture(s, flow, high, report)
                            vacancy = True
                    report["vacancy_confirmed"] = vacancy
                    if name == "insert" and advance:
                        flow.update(color_frame(s, 3))
                        if flow.pixel is None:
                            raise MotionError("Lost the target before descent.")
                        task.state = State.INSERT
                        s.insertion_mode("insert")
                        report["descent"] = guarded_descent(s, end, s.vertical, .250, cal, GRIP)
                elif name == "release":
                    if advance:
                        task.state = State.RELEASE
                        s.insertion_mode("release")
                        release = .030 + .002 * residual[2]
                        if s.release_limit is not None:
                            release = s.release_limit - .001 * (1. - residual[2])
                        s.release_vial(release)
                    else:
                        s.settle(.07)
                else:
                    task.state = State.RETREAT
                    up = s.height(here, cal.release_height_m + .030 + .004 * residual[2])
                    move(s, up if advance else (here + up) / 2.)
                if advance:
                    break
            else:
                raise MotionError(f"Placement {name} did not complete.")
        task.wrist_frame_callback = None
        s.insertion_mode("free")
        s.settle(.35)
        cv2.imwrite(str(directory / "outcome.jpg"), color_frame(s, 6).bgr)
        placed = task.check_vial_placement()
        report["outcome"] = task.report["outcome"]
        ok = placed and report["outcome"]["other_vials_max_displacement_mm"] <= .6
        return bool(ok)
    finally:
        task.wrist_frame_callback = None
        report.update(success=bool(ok), end_time_s=s.simulation_time(), lk_frames=flow.lk_frames,
                      grid_frames=flow.grid_frames, frames=flow.frames)
        (directory / "tracking.json").write_text(json.dumps(flow.log) + "\n")
        agent.finish(ok)


def rollout(s, args, report):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    args.grasp_policy = load_policy(args.grasp).eval()
    s.task.contacts.unfiltered_pads = {}
    s.task.state = State.APPROACH_PICK
    config = args.observation
    if "skill_poses" in config:
        config = config["skill_poses"][args.skill]
    rack, home = commission(s, config, placing=args.skill == "place")
    report["pick"] = {}
    pick = read_policy(args.pick, "pick")
    score_pick(s, args, rack, home, pick, args.mode if args.skill == "pick" else "eval",
               args.output / "pick", report["pick"])
    if args.skill == "place":
        report["place"] = {}
        return score_place(s, args, rack, home, read_policy(args.place, "place"),
                           args.output / "place", report["place"])
    return True
