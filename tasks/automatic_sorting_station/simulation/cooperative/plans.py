"""Validate the cooperative trial mode, gripper contacts and carry waypoints."""

import json

import numpy as np
from cooperative_scene import ARM_PATHS, BODY_EXTRACT_M


def validate_mode(args, params, table, *, replacement, returning, has_open_lid):
    if args.act_policy and (args.record_demo or args.close_only):
        raise ValueError("Learned policy tests are separate from expert demonstration collection.")
    if args.act_contact_executor and not args.act_policy:
        raise ValueError("The contact executor requires a learned ACT policy.")
    if args.lerobot_policy and (not replacement or args.record_demo):
        raise ValueError("The LeRobot policy is evaluated on a complete replacement without expert recording.")
    if replacement and (not table or table.get("yellow_parked_center_xy_m") or not has_open_lid or args.close_only):
        raise ValueError("A replacement requires a loaded open box in the dock and a green box on the table.")
    if replacement and args.act_policy:
        raise ValueError("Use a replacement-compatible policy to control both transfers.")
    if args.vision_torque_residual or args.record_vision_torque:
        if not (replacement or returning) or (args.act_policy and not args.act_contact_executor):
            raise ValueError("The vision-and-torque residual requires the guarded green-box transport.")
        if not (params.get("box_rgbd_geometry") or params.get("d435_box_tags")):
            raise ValueError("The residual requires a calibrated box RGB-D scene.")
        args.side_d455 = True


def read_grips(path, nominal):
    grips = [group[0] for group in json.loads(path.read_text())] if path else nominal["grip"]
    if [arm["robot"] for arm in grips] != list(ARM_PATHS):
        raise ValueError("The grip plan must list the two station arms in their scene order.")
    return grips


def read_route(path, reverse, rise):
    plan = json.loads(path.read_text()) if path else None
    minimum = max(BODY_EXTRACT_M, rise + 0.020)
    height = float(plan["height_m"]) if plan else (0.072 if reverse else minimum)
    if not np.isfinite(height) or height < minimum:
        raise ValueError("The carry route needs a finite lift height above the source and destination.")
    if plan:
        waypoints = plan.get("via_xy_m", [])
        at_height = plan.get("via_xy_and_lift_m", [])
        if any(np.asarray(xy).shape != (2,) or not np.isfinite(xy).all() for xy in waypoints):
            raise ValueError("Carry waypoints need finite world XY coordinates.")
        if any(np.asarray(node).shape != (3,) or not np.isfinite(node).all() or node[2] < minimum
               for node in at_height):
            raise ValueError("Carry waypoints need finite XY and a lift above the source and destination.")
        hover = float(plan.get("goal_hover_lift_m", height))
        if not np.isfinite(hover) or hover < minimum:
            raise ValueError("The carry route must hover above the destination before lowering.")
    return plan, height
