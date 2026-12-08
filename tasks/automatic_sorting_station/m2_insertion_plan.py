"""Plan a simulated insertion from wrist RGB-D, measured joints and the addressed fixture."""

import json
from collections import Counter
from itertools import pairwise

import cv2
import numpy as np
from m2_jaw import LostCarriedTube
from m2_place_refit import refit
from m2_target_check import bounded_close_hint
from m2_verify_pick import verify_return
from motion import MotionError, apply
from perception.active_target import fit_target
from perception.vision import red_mask
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp
from simulation.config import ARM_SPEED_SCALE, INSERT_FEED_M_S
from station_geometry import inside_slot_opening


def observed_wall_face(position, camera, local_faces):
    """The first surface of a solid wall faces the incident depth ray."""
    local = local_faces[0] if camera < position else local_faces[-1]
    return {
        "observed_world_coordinate_m": float(position),
        "matched_local_face_m": float(local),
    }


def wall_center(vision, depth, flange, opening, axes, planes, history):
    """Fit the pocket from depth on visible CAD faces, including the outer shell at edges."""
    half = vision.rack["clear_width_m"] / 2
    valid = np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(vision.K).T
    world = apply(flange @ vision.flange_from_camera, rays * depth[valid, None])
    normal = np.cross(axes[:, 0], axes[:, 1])
    delta = world - opening
    height = delta @ normal
    xy = delta[(height < -0.0005) & (height > -half * 2)] @ axes
    centers = []
    measures = []
    origin = opening @ axes
    camera = (flange @ vision.flange_from_camera)[:3, 3] @ axes
    for dim in (0, 1):
        inside_face = xy[np.abs(xy[:, 1 - dim]) < half * 0.7, dim]
        for side, sign in enumerate((-1, 1)):
            offset = inside_face - sign * half
            # Include both surfaces even on the thicker external shell.
            offsets = planes[dim][side] - sign * half
            band = offset[
                (offset > offsets.min() - 0.0015) & (offset < offsets.max() + 0.0015)
            ]
            if len(band) < 4:
                continue
            # Sub-pixel D435 depths on one flat face agree along its normal.
            orders = np.sort(band)
            stop = np.searchsorted(orders, orders + 0.00009)
            start = int(np.argmax(stop - np.arange(len(orders))))
            cluster = orders[start : stop[start]]
            if len(cluster) >= 4 and len(cluster) * 2 >= len(band):
                position = origin[dim] + sign * half + np.median(cluster)
                history[dim][side].append(
                    observed_wall_face(position, camera[dim], planes[dim][side])
                )
    if not all(any(sides) for sides in history):
        raise MotionError(
            "The wrist needs depth on slot walls in both horizontal directions"
        )
    for dim, sides in enumerate(history):
        matches = [record for side in sides for record in side]
        estimates = [
            m["observed_world_coordinate_m"] - m["matched_local_face_m"]
            for m in matches
        ]
        centers.append(np.median(estimates) - origin[dim])
        measures.append(matches)
    return opening + axes @ centers, measures


def exposed_floor(vision, depth, flange, center, axes, seated_depth):
    """Resolve a connected floor patch beneath the central part of a seated shaft."""
    valid = np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(vision.K).T
    offsets = apply(flange @ vision.flange_from_camera, rays * depth[v, u, None]) - center
    pixel = depth[v, u] / vision.K[0, 0]
    up = np.cross(axes[:, 0], axes[:, 1])
    # A loaded upright tube occupies this part of the floor even at the limits
    # of its play in the pocket. One isolated depth return cannot confirm it.
    radius = vision.rack["shaft_radius_m"]
    play = vision.rack["clear_width_m"] / 2 - radius
    on_floor = (abs(offsets @ up + seated_depth) <= pixel) & (
        np.linalg.norm(offsets @ axes, axis=1) < radius - play - pixel
    )
    patch = np.zeros(depth.shape, np.uint8)
    patch[v[on_floor], u[on_floor]] = 1
    return int(cv2.erode(patch, np.ones((2, 2), np.uint8)).sum())


def refine_cap_pose(points, pixel_mm):
    """Find the flat annulus of the scanned 4.5 mm cap, in the coarse tube frame (mm)."""
    r = np.linalg.norm(points[:, :2], axis=1)
    band = points[(r > 3.60) & (r < 4.25) & (abs(points[:, 2] - 43.6) < 0.16)]
    if len(band) < 8:
        raise MotionError("The wrist needs another view of the flat cap surface")
    design = np.column_stack((band[:, :2], np.ones(len(band))))
    plane = least_squares(
        lambda x: design @ x - band[:, 2], [0, 0, 43.6], loss="soft_l1", f_scale=0.01
    )
    normal = np.r_[-plane.x[:2], 1.0]
    normal /= np.linalg.norm(normal)
    height = points[:, 2] - (points[:, :2] @ plane.x[:2] + plane.x[2])
    on_top = points[
        (r < 5) & (abs(height) < max(0.022, 3 * np.median(abs(plane.fun)))), :2
    ]
    if len(on_top) < 8:
        raise MotionError("The wrist cannot resolve the carried cap rim")
    hull = cv2.convexHull(on_top.astype(np.float32)).reshape(-1, 2)
    outer = hull[np.linalg.norm(hull, axis=1) > 4.0]
    if len(outer) < 3 or cv2.pointPolygonTest(outer, (0.0, 0.0), False) < 0:
        raise MotionError("The visible cap rim does not surround its center")
    circle = least_squares(
        lambda x: np.linalg.norm(outer.astype(float) - x[:2], axis=1) - x[2],
        [0, 0, 4.5],
        loss="soft_l1",
        f_scale=0.02,
    )
    if abs(circle.x[2] - 4.5) > pixel_mm:
        raise MotionError("The observed rim does not match the carried cap")
    xy = circle.x[:2]
    center = np.r_[xy, xy @ plane.x[:2] + plane.x[2]]
    return center - 43.6 * normal, normal, len(outer)


def fit_carried_tube(vision, bgr, depth, flange, seed):
    """Fit the shaft and cap in a frame moving with the pickup. The wrist may be oblique."""
    valid = np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(vision.K).T
    tube_from_camera = np.linalg.solve(seed, flange @ vision.flange_from_camera)
    points = 1000 * apply(tube_from_camera, rays * depth[valid, None])
    red = red_mask(bgr)[valid]
    radius = 1000 * vision.rack["shaft_radius_m"]
    axial = points[:, 2]
    radial = np.linalg.norm(points[:, :2], axis=1)
    shaft = (axial > 8) & (axial < 29) & (abs(radial - radius) < 3.5)
    body = points[shaft]
    if len(body) < 50 or np.ptp(body[:, 2]) < 12:
        raise MotionError("The wrist cannot resolve the carried shaft")

    def errors(x, data):
        center = np.array([x[0], x[1], 17.5])
        axis = np.array([x[2], x[3], 1.0])
        axis /= np.linalg.norm(axis)
        delta = data - center
        return np.linalg.norm(delta - (delta @ axis)[:, None] * axis, axis=1) - radius

    # Reflections color sections of the shaft red. Fit the full surface, a
    # color-filtered version and the upper shaft clear of the foot and label.
    # Weight axial bands equally so one bright section cannot set the tilt.
    bands = [
        mask
        for lower in (8, 13.25, 18.5, 23.75)
        if (mask := (body[:, 2] > lower) & (body[:, 2] <= lower + 5.25)).any()
    ]
    proposals = []
    for selection in (shaft, shaft & ~red, shaft & (axial > 13)):
        sample = points[selection]
        if len(sample) < 50 or np.ptp(sample[:, 2]) < 12:
            continue
        sample = sample[:: max(1, len(sample) // 1200)]
        fit = least_squares(
            errors, np.zeros(4), args=(sample,), loss="soft_l1", f_scale=0.07
        )
        residuals = np.minimum(np.abs(errors(fit.x, body)), 0.3)
        proposals.append((np.mean([residuals[b].mean() for b in bands]), fit.x))
    guess = min(proposals, key=lambda item: item[0])[1]
    inliers = np.abs(errors(guess, body)) < 0.32
    if inliers.sum() < 50 or np.ptp(body[inliers, 2]) < 12:
        raise MotionError("No continuous shaft surface at the held-tube prediction")
    for _ in range(2):
        sample = body[inliers][:: max(1, inliers.sum() // 2200)]
        fit = least_squares(errors, guess, args=(sample,), loss="soft_l1", f_scale=0.07)
        guess = fit.x
        inliers = np.abs(errors(guess, body)) < 0.28
    axis = np.r_[fit.x[2:], 1.0]
    axis /= np.linalg.norm(axis)
    center = np.r_[fit.x[:2], 17.5]
    cap = points[red & (axial > 33) & (axial < 51) & (radial < 10)]
    h = (cap - center) @ axis
    r = np.linalg.norm(cap - center - h[:, None] * axis, axis=1)
    # At the annular top these rays cannot fall inside the eight-lobe socket.
    top = h[(r > 3.45) & (r < 4.4)]
    if len(top) < 8:
        raise MotionError("The wrist cannot resolve the top annulus of the carried cap")
    # The annular top is a plane. A few foreground pixels can sit several
    # millimetres above it where a finger crosses the edge of the cap.
    heights = np.sort(top)
    end = np.searchsorted(heights, heights + 0.18)
    begin = int(np.argmax(end - np.arange(len(heights))))
    if end[begin] - begin < 8:
        raise MotionError("No planar depth support on the carried cap")
    cap_height = np.median(heights[begin : end[begin]])
    tip = center + (cap_height - 43.6) * axis
    rotation, _ = Rotation.align_vectors([axis], [[0, 0, 1]])
    coarse = rotation.as_matrix()
    local = (points - tip) @ coarse
    cap_camera_z = apply(np.linalg.inv(tube_from_camera), (tip + 43.6 * axis) * 0.001)[
        2
    ]
    correction, normal, outer_samples = refine_cap_pose(
        local, 1000 * cap_camera_z / vision.K[0, 0]
    )
    tip += coarse @ correction
    cap_rotation, _ = Rotation.align_vectors([normal], [[0, 0, 1]])
    tube = seed.copy()
    tube[:3, 3] = apply(seed, tip * 0.001)
    tube[:3, :3] = seed[:3, :3] @ coarse @ cap_rotation.as_matrix()
    return tube, {
        "shaft_inliers": int(inliers.sum()),
        "shaft_median_residual_mm": float(np.median(abs(fit.fun))),
        "cap_samples": len(top),
        "cap_outline_samples": outer_samples,
        "tip_world_m": tube[:3, 3].tolist(),
        "tube_axis_world": tube[:3, 2].tolist(),
    }


def view_path(agent, start, delta, held, width, yaw_deg=0):
    model = agent.model
    first = model.flange(start)
    ordered = [np.array(start)]
    # Clear the outer rim before moving sideways with the loaded fingers.
    for motion in ([0, 0, delta[2]], [delta[0], delta[1], 0]):
        displacement = np.asarray(motion)
        count = int(np.ceil(np.linalg.norm(displacement) / 0.002))
        origin = model.flange(ordered[-1])[:3, 3]
        for index in range(1, count + 1):
            q = model.solve(
                origin + displacement * index / count, first[:3, :3], ordered[-1]
            )
            if np.max(abs(q - ordered[-1])) > 0.35:
                raise MotionError("Discontinuous wrist reobservation")
            for check in np.linspace(ordered[-1], q, 5)[1:]:
                agent.collision.require_clear(check, width, holding=held)
            ordered.append(q)
    if yaw_deg:
        flange = model.flange(ordered[-1])
        tip = (flange @ held)[:3, 3]
        for angle in np.linspace(0, yaw_deg, 1 + int(np.ceil(abs(yaw_deg) / 3)))[1:]:
            rotate = Rotation.from_euler("z", angle, degrees=True).as_matrix()
            attitude = rotate @ flange[:3, :3]
            q = model.solve(tip - attitude @ held[:3, 3], attitude, ordered[-1])
            if np.max(abs(q - ordered[-1])) > 0.35:
                raise MotionError("Discontinuous loaded wrist rotation")
            for check in np.linspace(ordered[-1], q, 5)[1:]:
                agent.collision.require_clear(check, width, holding=held)
            ordered.append(q)
    return np.asarray(ordered)


def pivot_view(agent, start, delta, held, width, pitch_deg, yaw_deg):
    """Move the tube tip and rotate together when straight-up motion hits a joint limit."""
    model = agent.model
    first = model.flange(start)
    tip = (first @ held)[:3, 3]
    # Tilt about the horizontal axis of the current wrist image.
    horizontal = (first @ agent.vision.flange_from_camera)[:3, 0]
    rotate = Rotation.from_euler("z", yaw_deg, degrees=True) * Rotation.from_rotvec(
        horizontal * np.deg2rad(pitch_deg)
    )
    rotations = Slerp([0.0, 1.0], Rotation.concatenate([Rotation.identity(), rotate]))
    count = max(
        1,
        int(
            np.ceil(
                max(np.linalg.norm(delta) / 0.002, rotate.magnitude() / np.deg2rad(3))
            )
        ),
    )
    path = [np.asarray(start)]
    for t in np.linspace(0, 1, count + 1)[1:]:
        attitude = rotations(t).as_matrix() @ first[:3, :3]
        q = model.solve(tip + t * delta - attitude @ held[:3, 3], attitude, path[-1])
        if np.max(abs(q - path[-1])) > 0.35:
            raise MotionError("Discontinuous loaded view pivot")
        for check in np.linspace(path[-1], q, 5)[1:]:
            agent.collision.require_clear(check, width, holding=held)
        path.append(q)
    return np.asarray(path)


def wrist_frame(agent, name, joints, commanded, held):
    frame, depth = agent.camera.capture_rgbd(4)
    cv2.imwrite(str(agent.output / f"agent_wrist_{name}.jpg"), frame)
    np.savez_compressed(
        agent.output / f"agent_wrist_{name}.npz",
        bgr=frame,
        depth_m=depth,
        measured_q=joints,
        commanded_q=commanded,
        predicted_held=held,
    )
    return frame, depth


def rate_limited_waypoints(path, max_joint_speed, tip_positions=None):
    """Keep the joint path and bound joint speed and insertion feed on the cubic ramp."""
    path = np.asarray(path)
    points = [path[0]]
    durations = np.max(np.abs(np.diff(path, axis=0)) / max_joint_speed, axis=1)
    if tip_positions is not None:
        travel = np.linalg.norm(np.diff(tip_positions, axis=0), axis=1)
        durations = np.maximum(durations, travel / (INSERT_FEED_M_S * ARM_SPEED_SCALE))
    # The maximum slope of 3t² - 2t³ is 1.5. Each interval lasts 1/30 s.
    for (a, b), duration in zip(pairwise(path), durations, strict=True):
        count = max(1, int(np.ceil(45 * duration)))
        points.extend(np.linspace(a, b, count + 1)[1:])
    return np.asarray(points)


def fitted_descent(agent, plan, command, joints, tube, target, yaws, blocked):
    rotation = np.column_stack(
        (agent.axes, np.cross(agent.axes[:, 0], agent.axes[:, 1]))
    )
    apex = {
        "q_rad": joints,
        "tube_world_xyz_m": tube[:3, 3],
        "tube_world_quat_wxyz": Rotation.from_matrix(tube[:3, :3]).as_quat(
            scalar_first=True
        ),
        "box_world_quat_wxyz": Rotation.from_matrix(rotation).as_quat(
            scalar_first=True
        ),
        "slot_world_xyz_m": target,
    }
    for height in (0.002, 0.0061, 0.0122, 0.0183):
        for yaw in yaws:
            try:
                route = refit(
                    agent.model,
                    agent.collision,
                    agent.cell,
                    dict(plan, lift_joints=command),
                    apex,
                    height,
                    yaw_deg=yaw,
                )
                stop = route["alignment_end"]
                path = route["return_path"]
                align = rate_limited_waypoints(path[: stop + 1], agent.max_joint_speed)
                held = np.asarray(route["measured_held_at_commanded_flange"])
                tips = [(agent.model.flange(q) @ held)[:3, 3] for q in path[stop:]]
                descend = rate_limited_waypoints(
                    path[stop:], agent.max_joint_speed, tips
                )
                route["return_path"] = np.concatenate((align[:-1], descend)).tolist()
                route["alignment_end"] = len(align) - 1
                route["withdrawal"] = rate_limited_waypoints(
                    route["withdrawal"], agent.max_joint_speed
                ).tolist()
                verify_return(agent.model, agent.collision, route)
            except MotionError as exc:
                blocked.append(str(exc))
                continue
            return route
    return None


def choose_insertion(agent, plan, joints, move):
    cell = agent.cell
    model = agent.model
    seed = np.eye(4)
    seed[:3, 3] = cell - [0, 0, agent.collision.seated_depth_m]
    held = np.linalg.solve(model.flange(plan["grasp_joints"]), seed)
    prefix = [np.array(plan["lift_joints"])]
    view_moves = []
    retraced = False
    pitch = agent.vision.rack["pitch_m"]
    attempts = []
    wall_history = [[[], []], [[], []]]
    decision = {
        "sensor": "wrist RGB-D and measured joints",
        "views": attempts,
        "registered_anchor_world_m": agent.anchor.tolist(),
        "requested_bias_mm": (1000 * agent.bias_m).tolist(),
    }

    def blocked_motion(reason):
        decision.update(outcome="blocked", reason=reason)
        (agent.output / "agent_decision.json").write_text(
            json.dumps(decision, indent=2)
        )
        return None, decision

    offsets = [
        (0, 0, 0),
        (0, 0, 0),
        (pitch, 0, 0),
        (-pitch, 0, 0),
        (0, pitch, 0),
        (0, -pitch, 0),
        (0, 0, 45),
        (0, 0, -90),
    ]
    for index, (dx, dy, yaw) in enumerate(offsets):
        trial = {"view": index, "view_offset_xy_m": [dx, dy], "view_rotation_deg": yaw}
        attempts.append(trial)
        if index:
            carried = model.flange(joints) @ held
            tip = carried[:3, 3]
            command_held = np.linalg.solve(model.flange(prefix[-1]), carried)
            try:
                agent.collision.require_clear(
                    prefix[-1],
                    model.opening(plan["closed_gap_m"]),
                    holding=command_held,
                )
            except MotionError as exc:
                trial["loaded_start_rejection"] = str(exc)
                return blocked_motion(
                    f"The loaded start of the wrist move is obstructed: {exc}"
                )
            target = cell[:2] + (agent.axes @ [dx, dy])[:2]
            delta = np.r_[target - tip[:2], max(0, agent.rim_z + pitch - tip[2])]
            try:
                path = view_path(
                    agent,
                    prefix[-1],
                    delta,
                    command_held,
                    model.opening(plan["closed_gap_m"]),
                    yaw,
                )
            except MotionError as exc:
                trial["straight_view_rejection"] = str(exc)
                # At the end of the vertical workspace, the wrist can still look
                # into the cell by tilting or moving sideways at a lower height.
                path = None
                for fraction, angles in (
                    (1.0, (0,)),
                    (0.5, (12, -12, 0)),
                    (0.0, (12, -12, 0)),
                ):
                    for angle in angles:
                        adjustment = delta * [1, 1, fraction]
                        if not (angle or yaw or np.linalg.norm(adjustment) > 0.0001):
                            continue
                        try:
                            path = pivot_view(
                                agent,
                                prefix[-1],
                                adjustment,
                                command_held,
                                model.opening(plan["closed_gap_m"]),
                                angle,
                                yaw,
                            )
                        except MotionError as blocked:
                            trial["blocked_motion"] = str(blocked)
                            continue
                        trial.update(
                            view_pitch_deg=angle, view_move_world_m=adjustment.tolist()
                        )
                        trial.pop("blocked_motion", None)
                        break
                    if path is not None:
                        break
                if path is None:
                    continue
            if len(path) > 1:
                path = rate_limited_waypoints(path, agent.max_joint_speed)
                try:
                    joints = move(path)
                except LostCarriedTube as exc:
                    trial["carry_loss"] = str(exc)
                    return blocked_motion(str(exc))
                prefix.extend(path[1:])
                view_moves.append(
                    {
                        "stop": len(prefix) - 1,
                        "held_at_commanded_flange": command_held.tolist(),
                    }
                )
        frame, depth = wrist_frame(agent, index, joints, prefix[-1], held)
        flange = model.flange(joints)
        try:
            hint, applied, valid = bounded_close_hint(
                agent.vision,
                flange,
                cell,
                agent.axes,
                agent.anchor,
                agent.registered_axes,
                agent.bias_m,
            )
            trial["applied_bias_mm"] = (applied * 1000).tolist()
            trial["hint_world_m"] = hint.tolist()
            trial["hint_uv"] = agent.vision.project(hint[None], flange)[0].tolist()
            if not valid:
                raise MotionError(
                    "The projected marker is outside the addressed slot in this view"
                )
            tube, measured = fit_carried_tube(
                agent.vision, frame, depth, flange, flange @ held
            )
            held = np.linalg.solve(flange, tube)
            trial["tube_fit"] = measured
            try:
                target = fit_target(
                    agent.vision, frame, depth, flange, agent.anchor, hint,
                    agent.registered_axes, True,
                )
            except MotionError as hidden:
                # The fingers can obscure the middle scanline from above while
                # depth still shows all four pocket walls and its exposed floor.
                sides = [[[], []], [[], []]]
                target, faces = wall_center(
                    agent.vision, depth, flange, agent.anchor, agent.axes,
                    agent.wall_planes, sides,
                )
                if not all(side for dimension in sides for side in dimension):
                    raise hidden
                pixels = exposed_floor(
                    agent.vision, depth, flange, target, agent.axes, agent.collision.seated_depth_m
                )
                if not pixels:
                    raise hidden
                trial["visible_floor_patches_2x2"] = pixels
                trial["opening_source"] = "four depth walls and exposed interior floor"
            else:
                target, faces = wall_center(
                    agent.vision, depth, flange, target, agent.axes, agent.wall_planes, wall_history
                )
            if not inside_slot_opening(
                target, cell, agent.axes, agent.vision.rack["clear_width_m"]
            ):
                raise MotionError(
                    "The observed opening center falls outside the addressed fixture cell"
                )
            trial["opening_outline_world_m"] = target.tolist()
            trial["wall_center_world_m"] = target.tolist()
            trial["matched_wall_faces"] = faces
        except MotionError as exc:
            trial["visibility"] = str(exc)
            continue
        # A tilted view can see the pocket but leave little joint travel for
        # straightening the tube. Keep the observed opening, retrace the loaded
        # viewing motion and measure the tube again from the pickup attitude.
        if (
            not retraced
            and len(prefix) > 1
            and any(v.get("view_pitch_deg") for v in attempts)
        ):
            retraced = True
            back = np.asarray(prefix[::-1])
            command_held = np.linalg.solve(model.flange(prefix[-1]), tube)
            width = model.opening(plan["closed_gap_m"])
            try:
                for a, b in pairwise(back):
                    for check in np.linspace(a, b, 5):
                        agent.collision.require_clear(
                            check, width, holding=command_held
                        )
            except MotionError as exc:
                trial["pickup_attitude_rejection"] = str(exc)
            else:
                try:
                    joints = move(back)
                except LostCarriedTube as exc:
                    trial["carry_loss"] = str(exc)
                    return blocked_motion(str(exc))
                prefix.extend(back[1:])
                view_moves.append(
                    {
                        "stop": len(prefix) - 1,
                        "held_at_commanded_flange": command_held.tolist(),
                    }
                )
                frame, depth = wrist_frame(
                    agent, f"{index}_aligned", joints, prefix[-1], held
                )
                flange = model.flange(joints)
                try:
                    tube, measured = fit_carried_tube(
                        agent.vision, frame, depth, flange, flange @ held
                    )
                except MotionError as exc:
                    trial["aligned_tube_visibility"] = str(exc)
                    continue
                held = np.linalg.solve(flange, tube)
                trial["aligned_tube_fit"] = measured
                trial["retained_opening_world_m"] = target.tolist()
        # Complete substantial rotations and cross-slot moves above the opening.
        # The tube can lag the commanded wrist during a turn. Refit its actual
        # pose after the turn and retain the empty pocket measured from the side.
        blocked = []
        route = fitted_descent(
            agent,
            plan,
            prefix[-1],
            joints,
            tube,
            target,
            (0, 22.5, -22.5, 45, -45, 90, -90),
            blocked,
        )
        if route is None:
            trial["rejected_routes"] = dict(Counter(blocked))
            continue
        yaw = route["insertion_yaw_adjustment_deg"]
        if yaw or not inside_slot_opening(
            tube[:3, 3], target, agent.axes, agent.vision.rack["clear_width_m"]
        ):
            above = np.array(route["return_path"][: route["alignment_end"] + 1])
            try:
                joints = move(above)
            except LostCarriedTube as exc:
                trial["carry_loss"] = str(exc)
                return blocked_motion(str(exc))
            prefix.extend(above[1:])
            view_moves.append(
                {
                    "stop": len(prefix) - 1,
                    "held_at_commanded_flange": route[
                        "measured_held_at_commanded_flange"
                    ],
                }
            )
            frame, depth = wrist_frame(
                agent, f"{index}_over_slot", joints, prefix[-1], held
            )
            flange = model.flange(joints)
            trial["turn_above_opening_deg"] = yaw
            try:
                tube, measured = fit_carried_tube(
                    agent.vision, frame, depth, flange, flange @ held
                )
            except MotionError as exc:
                trial["over_slot_visibility"] = str(exc)
                continue
            held = np.linalg.solve(flange, tube)
            trial["over_slot_tube_fit"] = measured
            trial["retained_opening_world_m"] = target.tolist()
            route = fitted_descent(
                agent, plan, prefix[-1], joints, tube, target, (0,), blocked
            )
            if route is None:
                trial["rejected_routes"] = dict(Counter(blocked))
                continue
        route["lift_joints"] = plan["lift_joints"]
        route["observation_moves"] = view_moves.copy()
        route["alignment_end"] += len(prefix) - 1
        route["return_path"] = [q.tolist() for q in prefix[:-1]] + route["return_path"]
        try:
            verify_return(model, agent.collision, route)
        except MotionError as exc:
            trial["combined_path_rejection"] = str(exc)
            continue
        decision.update(
            collision_reference_cell_world_m=cell.tolist(),
            observed_center_world_m=target.tolist(),
            center_source="wrist wall fit",
            outcome="planned",
            already_executed_waypoints=len(prefix) - 1,
            insertion_yaw_adjustment_deg=yaw,
            release_above_floor_mm=route["release_above_floor_mm"],
        )
        (agent.output / "agent_route.json").write_text(json.dumps([route], indent=2))
        (agent.output / "agent_decision.json").write_text(
            json.dumps(decision, indent=2)
        )
        return route, decision
    return blocked_motion(
        "No observed and collision-checked insertion from the reachable views"
    )
