"""Sensor-only inference and lift completion for a human-operated hardware integration."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from station_geometry import MotionError, apply
from vial_learning.goal_pick_observation import MarkedPick
from vial_learning.goal_pick_policy import command


def bounded_command(action, flange, engagement_z, base_from_world, *, lateral=True, pivot_shift=None):
    point, width = command(action, flange[:3, 3], engagement_z)
    if not lateral:
        point[:2] = flange[:2, 3]
    if pivot_shift is not None:
        point += pivot_shift
    base_z = apply(base_from_world, point)[2]
    point += base_from_world[2, :3] * (np.clip(base_z, .177, .250) - base_z)
    return point, width


def relative_attitude(state, nominal, flange):
    angle = Rotation.from_matrix(nominal.T @ flange[:3, :3]).as_rotvec()
    return np.r_[state, angle].astype(np.float32)


def free_command(action, flange, engagement_z, base_from_world, fingertip, *, lateral=True):
    action = np.asarray(action)
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("A free-pose action needs four grasp components and three finite rotation components.")
    goal = flange[:3, :3] @ Rotation.from_rotvec(action[4:]).as_matrix()
    shift = (flange[:3, :3] - goal) @ fingertip
    point, width = bounded_command(action[:4], flange, engagement_z, base_from_world, lateral=lateral, pivot_shift=shift)
    return point, goal, width


def target_relative_action(action, observed_xy):
    """Express the actor's lateral offset around this optical goal in station coordinates."""
    travel = np.array(action, copy=True)
    travel[:2] += observed_xy
    return travel


class InstructedPickup:
    """Return a bounded waypoint, or hold after a sensor-confirmed lift."""

    def __init__(self, actor_path, vision, surveyed_rack, address, fingertip, body_radius,
                 base_from_world, horizon=8, *, observation=None, initial_circle=None):
        metadata = {"observation.txt": "", "attitude.txt": "", "actor_inputs.txt": ""}
        self.actor = torch.jit.load(str(actor_path), map_location="cpu", _extra_files=metadata).eval()
        expected = (metadata["observation.txt"] or b"projected").decode()
        if observation is not None and observation != expected:
            raise ValueError(f"This actor was exported for {expected} observations.")
        observation = expected
        self.free = metadata["attitude.txt"] == b"free"
        self.image_only = metadata["actor_inputs.txt"] == b"image"
        self.previous_rgb = None
        self.nominal = None
        self.fingertip = np.asarray(fingertip)
        self.continuous = observation in ("lk-circle", "lk-circle-rgb")
        if self.continuous:
            from vial_learning.lk_circle import CirclePick
            from vial_learning.rgb_circle import RgbCirclePick
            observer = RgbCirclePick if observation == "lk-circle-rgb" else CirclePick
            self.marker = observer(vision, surveyed_rack, address, fingertip, initial_circle=initial_circle)
        elif observation == "projected":
            self.marker = MarkedPick(vision, surveyed_rack, address, fingertip)
        else:
            raise ValueError(f"Unknown pickup observation {observation}")
        self.body_radius = body_radius
        self.base_from_world = base_from_world
        self.remaining = horizon
        self.finished = False
        self.last_decision_frames = None

    def update_frame(self, frame, gap_m, force_n):
        """Call at camera cadence, including during waypoint and jaw motion."""
        if self.continuous and not self.finished:
            self.marker.push(frame, gap_m, force_n)

    def reacquire(self, frame, gap_m, force_n):
        """Call after a tracking stop and a checked return to the last visible view."""
        if not self.continuous or self.marker.reacquisitions or force_n >= .12:
            raise MotionError("A visual retry is unavailable at this grasp.")
        self.marker.reacquire(frame, gap_m, force_n)

    def next_command(self, frame, gap_m, force_n, last_commanded_gap_m):
        flange = frame.world_from_flange
        if self.finished:
            return None
        if self.continuous and self.marker.frames == self.last_decision_frames:
            raise MotionError("Feed wrist frames during the previous movement before requesting a new action.")
        if self.continuous:
            self.marker.push(frame, gap_m, force_n)
        if self.marker.at_lift_height(flange, gap_m, force_n):
            self.marker.confirm_shaft(frame, self.body_radius)
            self.finished = True
            return None
        if self.remaining == 0:
            raise MotionError("Pickup decision horizon reached without a confirmed lift.")
        rgb, state, z, _ = self.marker.observe(frame, gap_m, force_n, last_commanded_gap_m)
        if self.free and not self.image_only:
            if self.nominal is None:
                self.nominal = flange[:3, :3].copy()
            state = relative_attitude(state, self.nominal, flange)
        if self.continuous:
            self.last_decision_frames = self.marker.frames
        with torch.inference_mode():
            if self.image_only:
                from vial_learning.rgb_circle import rgb_history
                image = rgb_history(self.previous_rgb, rgb)
                self.previous_rgb = rgb.copy()
                raw = self.actor(torch.from_numpy(image[None]))[0].numpy()
                action = target_relative_action(raw, state[:2])
            else:
                action = self.actor(torch.from_numpy(rgb[None]), torch.from_numpy(state[None]))[0].numpy()
        self.remaining -= 1
        lateral = not self.continuous or (self.marker.circle is not None and not getattr(self.marker, "hardware_held", False))
        if self.free:
            return free_command(action, flange, z, self.base_from_world, self.fingertip,
                                lateral=lateral)
        return bounded_command(action, flange, z, self.base_from_world, lateral=lateral)
