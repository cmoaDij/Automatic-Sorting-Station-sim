"""Build the pickup observation using wrist RGB, calibration and robot feedback."""

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from station_geometry import MotionError, apply, transform
from station_vision import held_vial_bottom
from vial_learning.cap_measurement import depth_rim_center
from vial_learning.goal_pick_policy import XY_SCALE_M
from vision import slot_center


def survey_rack(vision, views):
    """Fit a level rack from fiducials in multiple measured camera poses."""
    initial = vision.acquire_rack(*views[0], (4, 3))[0]
    corners_xy = np.array([[-1., -1.], [-1., 1.], [1., 1.], [1., -1.]])
    corners_xy *= vision.rack["marker_side_m"] / 2.
    measurements = []
    for image, flange in views:
        corners, ids, _ = vision.markers.detectMarkers(image)
        for corners_px, marker in zip(corners, ids.ravel() if ids is not None else ()):
            if marker not in (3, 4):
                continue
            xy = np.roll(corners_xy, 2, axis=0) if marker == 4 else corners_xy
            xy = xy + vision.rack["markers"][str(marker)]
            points = np.column_stack((xy, np.full(4, vision.rack["marker_z_m"])))
            measurements.append((points, flange, corners_px.reshape(4, 2)))

    def pose(values):
        return transform(Rotation.from_euler("z", values[3]).as_matrix(), values[:3])

    def residual(values):
        rack = pose(values)
        return np.concatenate([(vision.project(apply(rack, p), f) - uv).ravel()
                               for p, f, uv in measurements])

    start = [*initial[:3, 3], np.arctan2(initial[1, 0], initial[0, 0])]
    fit = least_squares(residual, start)
    rms = float(np.sqrt(np.mean(fit.fun ** 2) * 2.))
    if not fit.success or rms > 1.8:
        raise MotionError(f"Optical rack registration failed ({rms:.2f} px).")
    return pose(fit.x), rms


def rim_at(vision, rack, address):
    point = slot_center(vision.rack, "Rack_A", address)
    point[2] = vision.rack["tube_top_m"]
    return apply(rack, point)


class MarkedPick:
    def __init__(self, vision, rack, address, fingertip):
        self.vision = vision
        self.rim = rim_at(vision, rack, address)
        self.fingertip = np.array(fingertip)
        self.measured_xy = []

    def at_lift_height(self, flange, gap, force):
        tip_z = apply(flange, self.fingertip)[2]
        return .004 <= gap <= .009 and force >= .12 and tip_z - (self.rim[2] - .0035) >= .047

    def confirm_shaft(self, frame, radius):
        if getattr(frame, "depth_m", None) is None:
            raise MotionError("A fresh aligned depth frame is needed to confirm a held vial.")
        return held_vial_bottom(self.vision, frame, self.fingertip, radius)

    def observe(self, frame, gap, force, previous_gap):
        flange, bgr = frame.world_from_flange, frame.bgr
        pinch = apply(flange, self.fingertip)
        binding = "projection"
        if getattr(frame, "depth_m", None) is not None and force < .12 and pinch[2] > self.rim[2] + .004:
            try:
                measured = depth_rim_center(self.vision, frame, self.rim)
            except MotionError:
                pass
            else:
                self.measured_xy.append(measured[:2])
                binding = "depth_rim"
        center = self.rim.copy()
        if self.measured_xy:
            center[:2] = np.median(self.measured_xy[-4:], axis=0)
        uv = self.vision.project(center[None], flange)[0]
        marked = bgr.copy()
        extent = np.array([bgr.shape[1], bgr.shape[0]])
        if np.any(uv < 0.) or np.any(uv >= extent):
            binding = "offscreen_projection"
        pixel = tuple(np.clip(np.rint(uv), 6, extent - 7).astype(int))
        color = (255, 224, 0) if binding == "depth_rim" else (0, 156, 255)
        cv2.circle(marked, pixel, 12, color, 3, cv2.LINE_AA)
        cv2.drawMarker(marked, pixel, color, cv2.MARKER_CROSS, 13, 2, cv2.LINE_AA)
        info = {"binding": binding, "target_px": uv.tolist()}
        desired = center - flange[:3, :3] @ self.fingertip
        engagement_z = desired[2] - .0035
        error = (desired[:2] - flange[:2, 3]) / XY_SCALE_M
        state = np.array([*error, (flange[2, 3] - engagement_z) / .052,
                          gap / .013, np.clip(force, 0., 2.), previous_gap / .013,
                          float(binding != "projection"),
                          (uv[0] / bgr.shape[1] - .5) * 2., (uv[1] / bgr.shape[0] - .5) * 2.],
                         dtype=np.float32)
        rgb = cv2.cvtColor(cv2.resize(marked, (80, 60), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return rgb, state, engagement_z, info
