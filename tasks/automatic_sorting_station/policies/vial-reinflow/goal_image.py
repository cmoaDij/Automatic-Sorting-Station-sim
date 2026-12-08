"""Draw the nominated slot and forward/backward-checked wrist LK tracks."""

import cv2
import numpy as np

from real_visual import LKTubeTracker, MotionError


# Static tool registration at clearance, in flange coordinates. Re-measure
# this TCP on hardware before using a place policy trained in the goal frame.
VIAL_BOTTOM_TCP_M = np.array([-.00559, .00050, .152485])


def atomic_setup_features(report, skill):
    """Public upright wrist yaw and commanded grasp point from the optical rack survey."""
    pickup = report["skills"].get("pick", report.get("setup_pick", {}))
    plan = pickup.get("grasp_plan", {})
    hint = plan.get("tip_in_flange_m", report["gripper"]["calibrated_clamp_center_in_flange_m"])
    yaw = plan.get("yaw_deg", 0.)
    if skill == "place":
        yaw += report["skills"]["place"].get("placement_yaw_change_deg", 0.)
        hint = plan.get("seated_tip_in_flange_m", hint)
    radians = np.deg2rad(yaw)
    return np.array([np.sin(radians), np.cos(radians), hint[0] * 100., hint[1] * 100.], dtype=np.float32)


def opening_frame_xy_mm(pixel, intrinsics, flange_from_camera, world_from_flange,
                        world_from_base, rack_plane_z, release_height):
    """Express the RGB marker's origin at the release plane in SDK waypoint coordinates."""
    camera = world_from_flange @ flange_from_camera
    ray = camera[:3, :3] @ np.linalg.solve(intrinsics, [*pixel, 1.])
    if abs(ray[2]) < 1e-9:
        raise ValueError("The marked ray is parallel to the calibrated rack plane.")
    opening = camera[:3, 3] + ray * ((rack_plane_z - camera[2, 3]) / ray[2])
    base_from_world = np.linalg.inv(world_from_base)
    xy = (opening - world_from_flange[:3, :3] @ VIAL_BOTTOM_TCP_M)[:2]
    height = base_from_world[2]
    z = (release_height - height[3] - height[:2] @ xy) / height[2]
    return (np.r_[xy, z] - world_from_flange[:3, 3]) @ world_from_base[:3, :2] * 1000.


class GoalImage:
    def __init__(self, skill, nominal, rack_axes, vision):
        self.skill = skill
        self.nominal = np.array(nominal)
        self.axes = np.asarray(rack_axes)
        self.vision = vision
        self.tracker = None

    def render(self, bgr, flange):
        pitch = self.vision.rack["pitch_m"]
        points = np.stack((self.nominal, self.nominal + pitch * self.axes[:, 0],
                           self.nominal + pitch * self.axes[:, 1]))
        uv = self.vision.project(points, flange)
        forecast = uv[0]
        gate = .46 * np.min(np.linalg.norm(uv[1:] - forecast, axis=1))
        center = forecast.copy()
        source = "projection"
        if self.tracker is not None:
            try:
                tracked = self.tracker.track(bgr)
                if np.linalg.norm(tracked - forecast) < gate:
                    center, source = tracked, "lk"
                else:
                    self.tracker = None
            except MotionError:
                self.tracker = None
        if self.tracker is None:
            try:
                if self.skill == "pick":
                    feature, _ = self.vision.inner_rim_ellipse(bgr, flange, self.nominal, self.axes)
                else:
                    opening, _ = self.vision.opening_center(bgr, flange, self.nominal, self.axes, check_occupancy=False)
                    feature = self.vision.project(opening[None], flange)[0]
                if np.linalg.norm(feature - forecast) < gate:
                    center, source = feature, "detection"
                    mask = None
                    if self.skill == "place":
                        # The empty center has no corners. The target's four
                        # physical dividers stay fixed when the held vial moves.
                        corners = np.array([[-1,-1], [1,-1], [1,1], [-1,1]]) * pitch / 2.
                        quad = self.vision.project(opening + corners @ self.axes.T, flange)
                        mask = np.zeros(bgr.shape[:2], np.uint8)
                        cv2.polylines(mask, [np.rint(quad).astype(np.int32)], True, 255, 5)
                    self.tracker = LKTubeTracker(bgr, center, radius=max(5, min(22, round(gate))),
                                                 feature_mask=mask)
            except MotionError:
                pass
        painted = bgr.copy()
        height, width = painted.shape[:2]
        u, v = np.rint(center).astype(int)
        point = (int(np.clip(u, 6, width - 7)), int(np.clip(v, 6, height - 7)))
        # Orange outlines retain identity through occlusion. Cyan/green is used
        # only for an image-supported target and actual accepted feature tracks.
        color = (0, 156, 255) if source == "projection" else (255, 224, 0)
        cv2.circle(painted, point, 12, color, 3, cv2.LINE_AA)
        cv2.drawMarker(painted, point, color, cv2.MARKER_CROSS, 13, 2, cv2.LINE_AA)
        count = 0
        if self.tracker is not None and source == "lk":
            for prev, curr in self.tracker.last_flow:
                start, end = tuple(np.rint(prev).astype(int)), tuple(np.rint(curr).astype(int))
                cv2.line(painted, start, end, (0, 255, 65), 3, cv2.LINE_AA)
                cv2.circle(painted, end, 2, (145, 255, 75), -1, cv2.LINE_AA)
                count += 1
        return painted, center, {"binding": source, "target_px": center.tolist(),
                                 "projected_px": forecast.tolist(), "lk_vectors": count}


def policy_rgb(painted_bgr):
    # Preserve the full field of view. Mark features on the native RGB before reducing it.
    return cv2.cvtColor(cv2.resize(painted_bgr, (160, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
