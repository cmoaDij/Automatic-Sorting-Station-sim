"""Roll out the marked-vial PPO actor on the commissioned Isaac station."""

import json
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from motion import MotionError, angle_to_down, apply
from simulation.config import State
from station_skills import StationError
from v4_sequence import GRASP_EFFORT_N, grasp_width
from vial_learning.atomic_servo import fixture_planner
from vial_learning.goal_pick_deploy import bounded_command, free_command, relative_attitude, target_relative_action
from vial_learning.goal_pick_observation import MarkedPick, rim_at, survey_rack
from vial_learning.goal_pick_policy import load_policy
from vial_learning.lk_circle import CirclePick, GripReleased, TrackingLost
from vial_learning.rgb_circle import RgbCirclePick, rgb_history
from station_vision import Keyframe
from vial_learning.grasp_clearance import ENTRY_GAP_MM, entry_width_cost, ranked_grasps
from vial_learning.native_skill import GRIP


def shared_start(s, pair, scene_seed):
    views = []
    for q in (s.observe1, s.observe2):
        s.move_j(q)
        views.append((s.cameras[0].capture(8), s.task.flange()))
    rack, rms = survey_rack(s.vision, views)
    occupancy = s.vision.inspect_both(*views[0], rack)
    centers = [rim_at(s.vision, rack, slot) for slot in pair]
    mid = np.mean(centers, axis=0)
    rng = np.random.default_rng(scene_seed)
    jitter = rng.uniform(-.00125, .00125, 2)
    static = fixture_planner(s, envelope=False)
    scores = [dict(ranked_grasps(occupancy, slot, rack[:3, :2], s.vertical[:, :2],
                                 s.vision.rack["pitch_m"], ENTRY_GAP_MM)) for slot in pair]
    angles = sorted(scores[0], key=lambda a: -min(2., scores[0][a], scores[1][a]) + .003 * abs(a))
    jaws = s.task.jaws()
    for yaw in angles:
        for extra in (0., 180.):
            attitude = s.vertical @ Rotation.from_euler("z", yaw + extra, degrees=True).as_matrix()
            anchor = mid - attitude @ s.model.grasp_in_flange
            anchor[:2] += jitter
            anchor[2] += .020
            try:
                high = anchor + [0., 0., .026]
                q = s.model.solve(high, attitude, s.task.q())
                static.joint(s.task.q(), q, jaws)
                static.cartesian(q, anchor, attitude, jaws)
                # Select a common reachable heading for both possible instructions.
                for center in centers:
                    grasp = center - attitude @ s.model.grasp_in_flange - [0., 0., .0035]
                    q_grasp = s.model.solve(grasp, attitude, q)
                    static.collision.require_clear(q_grasp, s.model.opening(.0072))
            except MotionError:
                continue
            s.vertical = attitude
            s.move_j(q)
            s.move_l(anchor, attitude)
            s.report["shared_start"] = {"pair": list(pair), "scene_seed": scene_seed,
                "yaw_deg": yaw + extra, "flange": s.task.flange().tolist(), "jitter_m": jitter.tolist(),
                "optical_rms_px": rms, "optical_rack": rack.tolist()}
            return rack
    raise MotionError(f"No common upright approach found for {pair}.")


def judge_state(s):
    task = s.task
    poses = task.tube_poses()
    target = poses[s.source_path]
    lift = target[2, 3] - task.initial_tubes[s.source_path][2, 3]
    other = {key: p[:3, 3] - task.initial_tubes[key][:3, 3] for key, p in poses.items()
             if key != s.source_path}
    drift = max(np.linalg.norm(delta) for delta in other.values())
    wrong = any(delta[2] >= .047 for delta in other.values())
    top = apply(target, [0., 0., task.vial_length_m])
    tip = apply(task.flange(), s.model.grasp_in_flange)
    delta = tip - top
    held = GRIP.held(s.insertion_feedback()) is True and len(task.contacts.touched_jaws) == 2
    state = np.array([*(delta[:2] / .01), (delta[2] + .0035) / .052,
                      lift / .047, float(held), min(drift / .0006, 4.)], dtype=np.float32)
    xy_distance = np.linalg.norm(delta[:2])
    reach = np.exp(-xy_distance / .006 - abs(delta[2] + .0035) / .014)
    potential = float(.9 * np.exp(-xy_distance / .003) + 1.4 * reach
                      + 2. * held + 3. * np.clip(lift / .047, 0., 1.))
    result = dict(lift_mm=float(lift * 1000.), other_drift_mm=float(drift * 1000.),
                  held=bool(held), wrong_tube=bool(wrong), target=s.source_path)
    return state, potential, result


def entry_cost(s, point, width, judge, attitude=None):
    """Charge a cap-entry attempt against true neighboring bodies, in the reward only."""
    # Judge Z is the current height above the target engagement point. A command
    # can enter the cap plane at any decision, including after a failed approach.
    flange = s.task.flange()
    heading = s.vertical if attitude is None else attitude
    tip = s.model.grasp_in_flange
    tip_dz = point[2] - flange[2, 3] + ((heading - flange[:3, :3]) @ tip)[2]
    height_above_engagement = float(judge[2]) * .052
    if judge[4] or height_above_engagement <= .0035 or height_above_engagement + tip_dz > .0035:
        return 0.
    poses = s.task.tube_poses()
    center = poses[s.source_path][:3, 3]
    offsets = np.array([p[:3, 3] - center for key, p in poses.items() if key != s.source_path])
    near = offsets[np.linalg.norm(offsets[:, :2], axis=1) < 2. * s.vision.rack["pitch_m"]]
    neighbors = near @ heading[:, :2] * 1000.
    margin = s.planner.collision.request.security_margin * 1000.
    return entry_width_cost(neighbors, width * 1000., margin)["cost"]


def move_free(s, point, attitude):
    """Interpolate the measured fingertip and full attitude together under the standard guards."""
    task = s.task
    flange = task.flange()
    orientation = flange[:3, :3]
    delta = Rotation.from_matrix(orientation.T @ attitude).as_rotvec()
    pivot = s.model.grasp_in_flange
    start = apply(flange, pivot)
    end = point + attitude @ pivot
    n = max(1, int(np.ceil(np.linalg.norm(end - start) / .0007)),
            int(np.ceil(np.linalg.norm(delta) / np.deg2rad(1.5))))
    poses = []
    for fraction in np.linspace(0., 1., n + 1)[1:]:
        rotation = orientation @ Rotation.from_rotvec(fraction * delta).as_matrix()
        poses.append((start + fraction * (end - start) - rotation @ pivot, rotation))
    route = s.planner.follow(task.q(), poses, task.jaws(), holding=task.held, fingers_touch=True)
    task.drive(route, percent=10)
    error = Rotation.from_matrix(task.flange()[:3, :3].T @ attitude).magnitude()
    if np.rad2deg(error) > .45:
        raise MotionError(f"Measured wrist missed the commanded attitude by {np.rad2deg(error):.3f} degrees.")


def execute(s, point, width, previous_gap, attitude=None):
    task = s.task
    s.insertion_mode("grasp")
    close = grasp_width(s.model)
    if width != previous_gap:
        if width > close + .0001 and (task.pad_effort or s.model.padded_jaw and task.held is not None):
            task.held = None
            task.set_pad_effort(0.)
            task.observe_tubes()
        task.set_gap(width, touch=True)
        if width <= close + .0001 and not task.pad_effort:
            task.set_pad_effort(GRASP_EFFORT_N / 2.)
            s.settle(.16)
    # Capture the payload transform solely for the station collision/slip guard.
    # It does not feed the policy, the marker or the commanded waypoint.
    if task.held is None and task.contacts.unfiltered_jaw_force() >= GRIP.min_force_n:
        gap = task.jaws()[0] + s.model.closed_gap
        if GRIP.min_held_gap_m <= gap <= GRIP.max_held_gap_m and width <= close + .0001:
            task.held = task.current_payload()
            task.observe_tubes()
    if attitude is None:
        s.move_l(point, s.vertical, touch=True)
    else:
        move_free(s, point, attitude)


def wrist_frame(s, marker, renders=6):
    camera = s.cameras[0]
    if isinstance(marker, RgbCirclePick):
        if camera.depth is not None:
            raise RuntimeError("The color-only pickup must run without a depth annotator.")
        return Keyframe(camera.capture(renders), None, s.task.flange(), s.simulation_time())
    if renders == 6:
        return s.keyframe()
    image, depth = camera.capture_rgbd(renders)
    return Keyframe(image, depth, s.task.flange(), s.simulation_time())


def recover_circle(s, marker, free=False):
    task = s.task
    reference = marker.last_visible_frame
    if reference is None or marker.reacquisitions or task.contacts.unfiltered_jaw_force() >= .12:
        raise TrackingLost("The last optical view cannot be recovered independently.")
    target = reference.world_from_flange[:3, 3]
    here = task.flange()[:3, 3]
    if target[2] < here[2] - .0005:
        raise TrackingLost("Reacquisition would require descending without a target.")
    stream = task.wrist_frame_callback
    task.wrist_frame_callback = None
    try:
        task.stop_arm()
        upright = here.copy()
        upright[2] = max(here[2], target[2])
        if free:
            if upright[2] - here[2] > .0002:
                move_free(s, upright, task.flange()[:3, :3])
            move_free(s, target, reference.world_from_flange[:3, :3])
        else:
            if upright[2] - here[2] > .0002:
                s.move_l(upright, s.vertical, touch=True)
            s.move_l(target, s.vertical, touch=True)
        marker.reacquire(wrist_frame(s, marker), task.jaws()[0] + s.model.closed_gap, task.contacts.unfiltered_jaw_force())
    finally:
        task.wrist_frame_callback = stream


def episode(s, args, policy, marker, *, entry_gap=None, refine_entry=None):
    task = s.task
    judge, score, outcome = judge_state(s)
    rows = []
    record = {"success": False, "decisions": [], "source": args.source}
    noise_scale = getattr(args, "noise_scale", 1.)
    if args.mode == "sample":
        record["noise_scale"] = noise_scale
    circle = isinstance(marker, CirclePick)
    free = args.free_attitude
    nominal = task.flange()[:3, :3].copy()
    trace = []
    tilts = []
    gravity_tilts = []

    def camera_frame():
        frame = wrist_frame(s, marker, 1)
        axis, vertical = frame.world_from_flange[:3, 2], s.vertical[:, 2]
        tilts.append(float(np.rad2deg(np.arctan2(np.linalg.norm(np.cross(axis, vertical)), axis @ vertical))))
        gravity_tilts.append(angle_to_down(axis))
        try:
            marker.push(frame, task.jaws()[0] + s.model.closed_gap, task.contacts.unfiltered_jaw_force())
        finally:
            trace.append((frame.captured_at, marker.binding,
                          marker.last_visible_pixel.tolist() if marker.circle is not None else None))

    prior_width = .013
    previous_rgb = None
    for _ in range(args.horizon):
        flange = task.flange()
        gap = task.jaws()[0] + s.model.closed_gap
        frame = wrist_frame(s, marker)
        try:
            rgb, state, z, track = marker.observe(frame, gap, task.contacts.unfiltered_jaw_force(), prior_width)
        except GripReleased as error:
            task.wrist_frame_callback = None
            task.stop_arm()
            record.update(error=str(error), failure_kind="grip_release")
            if rows:
                rows[-1]["reward"] -= 1.5
            break
        except TrackingLost as error:
            record["tracking_stops"] = record.get("tracking_stops", 0) + 1
            try:
                recover_circle(s, marker, free)
                frame = marker.frame
                flange = frame.world_from_flange
                gap = task.jaws()[0] + s.model.closed_gap
                rgb, state, z, track = marker.observe(frame, gap, task.contacts.unfiltered_jaw_force(), prior_width)
                judge, score, outcome = judge_state(s)
                if rows:
                    rows[-1]["reward"] -= .6
            except (MotionError, StationError) as recovery:
                task.wrist_frame_callback = None
                task.stop_arm()
                record.update(error=str(error), recovery_error=str(recovery), failure_kind="tracking")
                if rows:
                    rows[-1]["reward"] -= 1.5
                break
        if circle:
            task.wrist_frame_callback = camera_frame
            cv2.imwrite(str(args.output / f"decision_{len(rows):02d}_rgb.jpg"), frame.bgr)
        if free:
            state = relative_attitude(state, nominal, flange)
        if args.image_actor:
            current = rgb
            rgb = rgb_history(previous_rgb, current)
            previous_rgb = current
        with torch.no_grad():
            inputs = (torch.from_numpy(rgb[None]), torch.from_numpy(state[None]))
            if args.mode == "eval":
                action = policy(inputs[0]) if args.image_actor else policy(*inputs)
                logp, value = 0., 0.
            else:
                action, old_logp = policy.action(*inputs, False, noise_scale)
                logp = old_logp.item()
                value = policy.value(inputs[1], torch.from_numpy(judge[None])).item()
        act = action[0].numpy()
        travel = target_relative_action(act, state[:2]) if args.image_actor else act
        lateral = not circle or (marker.circle is not None and not getattr(marker, "hardware_held", False))
        attitude = None
        if free:
            point, attitude, width = free_command(travel, flange, z, s.base_from_world, s.model.grasp_in_flange, lateral=lateral)
        else:
            point, width = bounded_command(travel, flange, z, s.base_from_world, lateral=lateral)
        requested_width = width
        if entry_gap is not None and not getattr(marker, "hardware_held", False):
            width = min(width, entry_gap)
        aperture_cost = entry_cost(s, point, width, judge, attitude)
        row = dict(image=rgb, state=state, judge=judge, action=act, logp=logp,
                   value=value, reward=-2. * aperture_cost, terminal=False)
        if args.mode == "sample":
            row["noise_scale"] = np.float32(noise_scale)
        rows.append(row)
        step = {"waypoint_m": point.tolist(), "width_mm": width * 1000., "marker": track["binding"],
                "pixel": track["target_px"], "entry_width_cost": aperture_cost, "time_s": s.simulation_time()}
        if entry_gap is not None:
            step["requested_width_mm"] = requested_width * 1000.
        if circle:
            step.update(camera_frames=marker.frames, circle_px=track["circle_px"])
        if free:
            step.update(rotation_increment_rad=act[4:].tolist(), commanded_attitude=attitude.tolist())
        record["decisions"].append(step)
        try:
            if refine_entry is not None:
                point, width, entry_gap = refine_entry(point, requested_width, width, entry_gap, step)
                step.update(waypoint_m=point.tolist(), width_mm=width * 1000.)
            execute(s, point, width, prior_width, attitude)
            prior_width = width
            judge, new_score, outcome = judge_state(s)
            row["reward"] += new_score - score - .04
            score = new_score
            step.update(outcome)
            if outcome["wrong_tube"] or outcome["other_drift_mm"] > .6:
                raise MotionError("Another vial moved beyond the task tolerance.")
            observed_gap = task.jaws()[0] + s.model.closed_gap
            if marker.at_lift_height(task.flange(), observed_gap, task.contacts.unfiltered_jaw_force()):
                frame = wrist_frame(s, marker)
                shaft = marker.confirm_shaft(frame, s.vial_radius_m)
                if isinstance(marker, RgbCirclePick):
                    step["rgb_shaft"] = shaft
                cv2.imwrite(str(args.output / "outcome_wrist.png"), frame.bgr)
                step["public_lift_confirmed"] = True
                if not outcome["held"] or outcome["lift_mm"] < 47.:
                    raise MotionError("The sensor stop did not lift the nominated vial to clearance.")
                row["reward"] += 5.
                record["success"] = True
                break
        except (MotionError, StationError) as error:
            _, _, outcome = judge_state(s)
            step.update(outcome)
            if isinstance(error, GripReleased):
                record["failure_kind"] = "grip_release"
            if isinstance(error, TrackingLost):
                record["tracking_stops"] = record.get("tracking_stops", 0) + 1
                try:
                    recover_circle(s, marker, free)
                    prior_width = width
                    judge, score, outcome = judge_state(s)
                    row["reward"] -= .6
                    continue
                except (MotionError, StationError) as recovery:
                    step["recovery_error"] = str(recovery)
                    record["failure_kind"] = "tracking"
            record["error"] = str(error)
            row["reward"] -= 1.5
            task.wrist_frame_callback = None
            task.stop_arm()
            break
    if circle:
        task.wrist_frame_callback = None
        record.update(camera_frames=marker.frames, prompt_count=marker.seeds, lk_updates=marker.flow_updates,
                      occluded_frames=marker.hidden_frames, reacquisitions=marker.reacquisitions,
                      camera_warmup_reads=s.cameras[0].warmup_reads)
        record.update(peak_axis_tilt_deg=max(tilts, default=0.),
                      mean_axis_tilt_deg=float(np.mean(tilts)) if tilts else 0.,
                      peak_tilt_from_gravity_deg=max(gravity_tilts, default=angle_to_down(nominal[:, 2])))
        (args.output / "tracking.json").write_text(json.dumps(trace))
        if record.get("failure_kind") == "tracking" and marker.frame is not None:
            f = marker.frame
            fields = dict(bgr=f.bgr, flange=f.world_from_flange, plane_z=marker.plane_z,
                          pixel=marker.last_visible_pixel if marker.last_visible_pixel is not None else [])
            if not isinstance(marker, RgbCirclePick):
                fields["depth"] = f.depth_m
            np.savez_compressed(args.output / "tracking_loss.npz", **fields)
    if rows:
        rows[-1]["terminal"] = True
    if not record["success"] and "error" not in record:
        record["error"] = "decision horizon"
        rows[-1]["reward"] -= 1.
    record.update(outcome)
    if rows:
        np.savez_compressed(args.output / "rollout.npz", **{k: np.stack([r[k] for r in rows]) for k in rows[0]})
    return record


def rollout(s, args, report):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    policy = (torch.jit.load(str(args.pick_checkpoint)).eval() if args.mode == "eval" and args.pick_checkpoint.suffix == ".ts"
              else load_policy(args.pick_checkpoint).eval())
    task = s.task
    task.contacts.unfiltered_pads = {}
    task.state = State.APPROACH_PICK
    if args.rgb_only:
        report["depth_annotator"] = s.cameras[0].depth is not None
    task.set_gap(.013)
    rack = shared_start(s, args.pair, args.scene_seed)
    observer = RgbCirclePick if args.rgb_only else CirclePick if args.lk_circle else MarkedPick
    marker = observer(s.vision, rack, args.source, s.model.grasp_in_flange)
    task.state = State.ALIGN_PICK
    report["pick"] = episode(s, args, policy, marker)
    report["task_success"] = report["pick"]["success"]
