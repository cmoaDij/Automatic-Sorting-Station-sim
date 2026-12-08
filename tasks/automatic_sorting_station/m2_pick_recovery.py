"""Reframe an unsuccessful pickup using the current wrist image and the checked seed."""

import json
from itertools import pairwise, product

import cv2
import numpy as np
from m2_insertion_feedback import visible_tube
from m2_insertion_plan import rate_limited_waypoints, view_path
from m2_target_check import bounded_close_hint
from m2_verify_pick import replay
from motion import MotionError, apply
from perception.active_target import fit_target
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def seated_cap_center(vision, depth, flange, center, axes):
    """Fit the top annulus using foreground-to-background depth edges at its rim."""
    valid = np.isfinite(depth) & (depth > 0)
    v,u = np.nonzero(valid)
    rays = np.column_stack((u,v,np.ones(len(v)))) @ np.linalg.inv(vision.K).T
    local = 1000 * (apply(flange @ vision.flange_from_camera, rays * depth[v,u,None])-center)
    up = np.cross(axes[:,0],axes[:,1])
    xy,z = local @ axes, local @ up
    radial = np.linalg.norm(xy,axis=1)
    annulus = (radial>3.45) & (radial<4.4) & (abs(z)<500*vision.rack["pitch_m"])
    heights = np.sort(z[annulus])
    if len(heights)<8:
        raise MotionError("Insufficient depth on the seated cap annulus")
    ends=np.searchsorted(heights,heights+.18)
    start=int(np.argmax(ends-np.arange(len(ends))))
    top=np.median(heights[start:ends[start]])
    pixel=1000*np.median(depth[v[annulus],u[annulus]])/vision.K[0,0]
    plane=np.zeros(depth.shape,np.uint8)
    lower=np.zeros_like(plane)
    plane[v,u]=(abs(z-top)<pixel/2) & (radial<5.5)
    lower[v,u]=z < top-pixel
    kernel=np.ones((3,3),np.uint8)
    boundary=(plane>0) & (cv2.erode(plane,kernel)==0) & (cv2.dilate(lower,kernel)>0)
    rim=xy[boundary[v,u] & (radial>3.5) & (radial<5.25)]
    if len(rim)<8:
        raise MotionError("The exposed cap rim has too few depth pixels")
    fitted=least_squares(lambda v: np.linalg.norm(rim-v[:2],axis=1)-v[2],
                         [0.,0.,4.5],loss="soft_l1",f_scale=pixel/4)
    origin=fitted.x[:2]
    hull=cv2.convexHull(rim.astype(np.float32))
    if (abs(fitted.x[2]-4.5)>pixel or
            cv2.pointPolygonTest(hull,tuple(origin),False)<0 or np.median(abs(fitted.fun))>pixel):
        raise MotionError("The depth contour does not surround the measured cap")
    point=center+(axes@origin+up*top)*.001
    return point, {"method":"depth rim over recessed background","rim_pixels":len(rim),
                   "fitted_radius_mm":float(fitted.x[2]),"median_error_mm":float(np.median(abs(fitted.fun)))}


def reframe(agent, plan, observed, yaw, *, source_top=None, tangent_m=0., deeper_m=0.):
    model = agent.model
    nominal = agent.cell + [0, 0, agent.collision.cap_over_cell_m] if source_top is None else source_top
    yaw_matrix = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    attitude = yaw_matrix @ model.flange(plan["grasp_joints"])[:3, :3]
    correction = tangent_m * attitude[:, 1] - np.array([0., 0., deeper_m])
    result = dict(plan)
    for field in (
        "return_path",
        "withdrawal",
        "observation_moves",
        "fine_replay",
        "pick_lift_path",
    ):
        result.pop(field, None)
    seed = np.asarray(plan["pregrasp_joints"])
    for name in ("descent", "lift"):
        path = []
        for original in plan[name]:
            flange = model.flange(original)
            xyz = observed + correction + yaw_matrix @ (flange[:3, 3] - nominal)
            seed = model.solve(xyz, yaw_matrix @ flange[:3, :3], seed)
            path.append(seed.tolist())
        result[name] = path
    result.update(
        pregrasp_joints=result["descent"][0],
        grasp_joints=result["descent"][-1],
        lift_joints=result["lift"][-1],
        pick_yaw_delta_deg=yaw,
        depth_m=plan["depth_m"] + deeper_m,
        offset_tool_mm=[plan["offset_tool_mm"][0], plan["offset_tool_mm"][1] - 1000*tangent_m],
    )
    points = np.asarray(result["descent"] + result["lift"])
    for q, following in pairwise(points):
        if (
            np.max(abs(following - q)) > 0.35
            or np.linalg.cond(
                np.vstack(model.point_jacobians(q, model.flange(q)[:3, 3]))
            )
            > 30
        ):
            raise MotionError("Discontinuous or ill-conditioned reframed pickup")
    verified = replay(model, agent.collision, agent.cell, result)
    if not verified["passed"]:
        raise MotionError(verified["reason"])
    result.update(pick_lift_path=True, fine_replay=verified)
    return result


def grasp_variants(plan):
    # A larger turn can hit a neighboring cap at an edge. Try small turns
    # as well as moving the cap toward the middle of the inner finger face.
    toward_middle = np.sign(plan["offset_tool_mm"][1])
    for yaw in (12., -12., 4., -4., 2., -2., 1., -1., 0., 22.5, -22.5, 45., -45., 90., -90.):
        yield yaw, 0., 0.
    for tangent, depth, yaw in product((.0005,.001,.002,0.), (.0005,.001,0.), (0.,2.,-2.,4.,-4.)):
        if tangent or depth:
            yield yaw, toward_middle*tangent, depth


def recover_grasp(agent, plan, read_joints, move):
    """All unloaded view moves start and end at the original pregrasp pose."""
    model, vision = agent.model, agent.vision
    pre = np.asarray(plan["pregrasp_joints"])
    width = model.opening(plan["entry_gap_m"])
    pitch = vision.rack["pitch_m"]
    top = np.array([0.0, 0.0, agent.collision.cap_over_cell_m])
    nominal, registered = agent.cell + top, agent.anchor + top
    decision = {"views": [], "grip_candidates": []}
    observed = None
    for ix, offset in enumerate(
        ([0, 0, 0], [0, 0, 1], [1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1])
    ):
        note = {"offset_pitch_units": list(offset)}
        decision["views"].append(note)
        path = None
        try:
            if any(offset):
                delta = pitch * (agent.axes @ offset[:2] + [0, 0, offset[2]])
                path = view_path(agent, pre, delta, None, width)
                path = rate_limited_waypoints(path, agent.max_joint_speed)
                move(path)
            joints = read_joints()
            flange = model.flange(joints)
            bgr, depth = agent.camera.capture_rgbd(4)
            cv2.imwrite(str(agent.output / f"pickup_wrist_{ix}.png"), bgr)
            np.savez_compressed(
                agent.output / f"pickup_wrist_{ix}.npz",
                depth_m=depth,
                measured_q=joints,
            )
            hint, applied, valid = bounded_close_hint(
                vision,
                flange,
                nominal,
                agent.axes,
                registered,
                agent.registered_axes,
                agent.bias_m,
            )
            note["applied_bias_mm"] = (1000 * applied).tolist()
            if not valid:
                raise MotionError("The cue pixel falls outside the addressed cap plane")
            center = fit_target(
                vision,
                bgr,
                depth,
                flange,
                registered,
                hint,
                agent.registered_axes,
                False,
            )
            try:
                cap,note["depth_fit"] = seated_cap_center(vision,depth,flange,registered,agent.axes)
            except MotionError as hidden:
                note["seated_rim_rejection"] = str(hidden)
                seed = np.eye(4)
                seed[:3, 3] = center - [0, 0, 0.0436]
                tube, note["depth_fit"] = visible_tube(vision, bgr, depth, flange, seed)
                cap = tube[:3, 3] + 0.0436 * tube[:3, 2]
            if (
                np.max(abs((cap - registered) @ agent.registered_axes))
                >= vision.rack["clear_width_m"] / 2
            ):
                raise MotionError("The refitted cap is outside the requested cell")
            observed = cap
            note["cap_world_m"] = cap.tolist()
            break
        except MotionError as exc:
            note["reason"] = str(exc)
        finally:
            if path is not None:
                move(path[::-1])
    chosen = None
    if observed is not None:
        # The previous azimuth failed on hardware-shaped contacts. Try both
        # turning directions about the *observed* cap while retaining jaw width.
        for yaw, tangent, deeper in grasp_variants(plan):
            note = {"yaw_delta_deg": yaw, "along_pad_mm": 1000*tangent, "deeper_mm": 1000*deeper}
            decision["grip_candidates"].append(note)
            try:
                candidate = reframe(agent, plan, observed, yaw, tangent_m=tangent, deeper_m=deeper)
                end = np.array(candidate["pregrasp_joints"])
                count = max(1, int(np.ceil(np.max(abs(end - pre)) / 0.025)))
                bridge = np.linspace(pre, end, count + 1)
                for q in bridge:
                    agent.collision.require_clear(q, width)
                move(rate_limited_waypoints(bridge, agent.max_joint_speed))
            except MotionError as exc:
                note["reason"] = str(exc)
                continue
            chosen = candidate
            break
    decision["outcome"] = "reframed" if chosen else "blocked"
    if not chosen:
        decision["reason"] = (
            "No checked regrasp from the observed cap"
            if observed is not None
            else "No reachable wrist view resolved the addressed cap"
        )
    (agent.output / "pickup_decision.json").write_text(json.dumps(decision, indent=2))
    if chosen:
        (agent.output / "pickup_route.json").write_text(json.dumps([chosen]))
    return chosen, decision
