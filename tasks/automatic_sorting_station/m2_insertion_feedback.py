"""Use wrist and encoder displacement to supervise the contact portion of insertion."""

import json

import numpy as np
from m2_insertion_plan import (
    fit_carried_tube,
    fitted_descent,
    rate_limited_waypoints,
    refine_cap_pose,
    view_path,
)
from m2_jaw import LostCarriedTube
from motion import MotionError, apply
from perception.vision import red_mask
from scipy.spatial.transform import Rotation


def visible_tube(vision, bgr, depth, flange, seed):
    """Follow the exposed cap even when the divider hides the shaft."""
    tube_from_camera = np.linalg.solve(seed, flange @ vision.flange_from_camera)
    v, u = np.nonzero(red_mask(bgr) & np.isfinite(depth) & (depth > 0))
    rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(vision.K).T
    points = 1000 * apply(tube_from_camera, rays * depth[v, u, None])
    radius = np.linalg.norm(points[:, :2], axis=1)
    near = abs(points[:, 2] - 43.6) < 500 * vision.rack["pitch_m"]
    points, radius = points[near], radius[near]
    heights = np.sort(points[(radius > 3.60) & (radius < 4.25), 2])
    if len(heights) >= 8:
        end = np.searchsorted(heights, heights + 0.18)
        start = np.argmax(end - np.arange(len(end)))
        shift = np.median(heights[start : end[start]]) - 43.6
        points[:, 2] -= shift
        camera_z = apply(
            np.linalg.inv(tube_from_camera), [0, 0, (43.6 + shift) / 1000]
        )[2]
        try:
            tip, axis, _ = refine_cap_pose(points, 1000 * camera_z / vision.K[0, 0])
        except MotionError:
            pass  # The full shaft and cap can still be fitted from a side view.
        else:
            tip[2] += shift
            rot, _ = Rotation.align_vectors([axis], [[0, 0, 1]])
            result = seed.copy()
            result[:3, 3] = apply(seed, tip / 1000)
            result[:3, :3] = seed[:3, :3] @ rot.as_matrix()
            return result, "visible cap"
    result, _ = fit_carried_tube(vision, bgr, depth, flange, seed)
    return result, "shaft and cap"


def obstruction(history, clearance):
    """Require persistent lack of progress or increasing lateral tilt inside the slot."""
    if len(history) < 3:
        return None
    a, b, c = history[-3:]
    if c["floor_gap_m"] <= clearance:
        return None
    if len({r["optical"] for r in (a, b, c)}) != 1:
        return None
    if c["optical"] and all(
        p["floor_gap_m"] - q["floor_gap_m"] <= clearance for p, q in ((a, b), (b, c))
    ):
        return "command advanced but tube stopped above the floor"
    tilt = [r["tilt_tangent"] for r in (a, b, c)]
    if c["optical"] and c["engagement_m"] == 0 and "tip_offset_xy_mm" in c:
        # A tilting tube can miss the mouth before the first divider touches it.
        lateral = [np.linalg.norm(r["tip_offset_xy_mm"]) * .001 for r in (a, b, c)]
        if min(np.diff(lateral)) > clearance and min(np.diff(tilt)) > 0:
            return "observed tube progressively tilted and moved away from the opening"
    if a["optical"] and c["engagement_m"] * min(np.diff(tilt)) > clearance:
        return "observed tube progressively tilted during engagement"
    return None


def guided_feed(
    agent, plan, decision, follow, read_joints, move_loaded, check_grip, trace
):
    target = np.array(decision["observed_center_world_m"])
    up = np.cross(agent.axes[:, 0], agent.axes[:, 1])
    rack = agent.vision.rack
    clearance = rack["clear_width_m"] / 2 - rack["shaft_radius_m"]
    floor_z = target @ up - agent.collision.seated_depth_m
    feedback = []
    decision["feed_attempts"] = feedback
    skip = decision["already_executed_waypoints"]

    def save_decision():
        pending = agent.output / "agent_decision.tmp"
        pending.write_text(json.dumps(decision, indent=2))
        pending.replace(agent.output / "agent_decision.json")

    for attempt in range(3):
        record = {"observations": []}
        feedback.append(record)
        path = np.array(plan["return_path"])
        aligned = plan["alignment_end"]
        held = np.array(plan["measured_held_in_flange"])
        command_held = np.array(plan["measured_held_at_commanded_flange"])
        last_height = None
        measured = None

        def observe(command, command_held=command_held, record=record):
            nonlocal held, last_height, measured
            width = check_grip()
            height = (agent.model.flange(command) @ command_held)[:3, 3] @ up
            # Compare complete 2 mm command intervals, the path planner's sampling distance.
            if last_height is not None and last_height - height < 0.002:
                return False
            last_height = height
            flange = agent.model.flange(read_joints())
            predicted = flange @ held
            frame, depth = agent.camera.capture_rgbd(2)
            try:
                measured, source = visible_tube(
                    agent.vision, frame, depth, flange, predicted
                )
                held = np.linalg.solve(flange, measured)
                optical = True
            except MotionError as unavailable:
                measured, source, optical = predicted, str(unavailable), False
            axis = measured[:3, 2]
            gap = float(measured[:3, 3] @ up - floor_z)
            record["observations"].append(
                {
                    "command_height_m": float(height),
                    "floor_gap_m": gap,
                    "tip_offset_xy_mm": (
                        1000 * ((measured[:3, 3] - target) @ agent.axes)
                    ).tolist(),
                    "engagement_m": max(0, agent.collision.seated_depth_m - gap),
                    "tilt_tangent": float(
                        np.linalg.norm(np.cross(axis, up)) / max(axis @ up, 1e-8)
                    ),
                    "optical": optical,
                    "measured_jaw_width_mm": 1000 * width,
                    "pose_source": source,
                }
            )
            reason = obstruction(record["observations"], clearance)
            if reason:
                record["obstruction"] = reason
            save_decision()
            return reason is not None

        try:
            follow(path[skip : aligned + 1], trace, monitor=check_grip)
            observe(path[aligned])
            # After entering the pocket the slot can support part of the load.
            # A momentary unloaded pad is not evidence of a jam.
            stop = follow(path[aligned:], trace, inspect=observe)
            if stop is None:
                record["outcome"] = "feed finished"
                return plan
            if attempt == 2:
                raise MotionError(
                    "Insertion remained obstructed after two realignments"
                )
            # Retract one checked planning interval, refit the payload, and solve
            # against the wrist-measured opening retained before engagement.
            attached = np.linalg.solve(agent.model.flange(stop), measured)
            retreat = view_path(
                agent,
                stop,
                0.002 * up,
                attached,
                agent.model.opening(plan["closed_gap_m"]),
            )
            retreat = rate_limited_waypoints(retreat, agent.max_joint_speed)
            joints = move_loaded(retreat)
            flange = agent.model.flange(joints)
            frame, depth = agent.camera.capture_rgbd(4)
            tube, record["reobservation"] = visible_tube(
                agent.vision, frame, depth, flange, flange @ held
            )
            rejected = []
            candidate = fitted_descent(
                agent, plan, retreat[-1], joints, tube, target, (0,), rejected
            )
            if candidate is None:
                raise MotionError(
                    "No checked realignment from the refitted tube: "
                    + "; ".join(dict.fromkeys(rejected))
                )
            plan, skip = candidate, 0
            record["outcome"] = "replanned from wrist"
        except (MotionError, LostCarriedTube) as exc:
            decision.update(outcome="blocked", reason=str(exc))
            record["outcome"] = str(exc)
            return None
        finally:
            save_decision()
