"""Reacquire the designated, still-seated cap using optical rack registration."""

import numpy as np

from station_geometry import MotionError, apply
from vial_learning.lk_circle import TrackingLost, fit_outline
from vial_learning.rgb_circle import RgbCirclePick, measure_rgb


class RegisteredPick(RgbCirclePick):
    def __init__(self, vision, rack, address, fingertip, observed):
        super().__init__(vision, rack, address, fingertip)
        self.observed = observed.copy()
        self.registered_updates = 0

    def registered_rim(self, vision, frame, plane_z, cause):
        for origin in (self.rim, self.observed):
            uv = vision.project(origin[None], frame.world_from_flange)[0]
            try:
                center, outline = measure_rgb(vision, frame, uv, plane_z)
            except MotionError:
                continue
            if np.linalg.norm(center - self.rim) <= .0025:
                self.registered_updates += 1
                return center, outline
        raise TrackingLost(str(cause)) from cause

    def bind_seated_contour(self, frame, center, outline):
        pixel = self.vision.project(center[None], frame.world_from_flange)[0]
        self.tracker = None
        try:
            self.bind_features(frame, pixel, outline)
        except MotionError:
            # A smooth visible contour needs another independent fit next time.
            pass
        self.center, self.circle, self.binding = center, outline, "registered_circle"
        self.last_visible_frame = self.frame = frame
        self.last_visible_pixel, self.last_visible_circle = pixel.copy(), outline.copy()
        pinch = apply(frame.world_from_flange, self.fingertip)
        aim = self.vision.project(np.r_[pinch[:2], self.plane_z][None], frame.world_from_flange)[0]
        self.aligned_frames = self.aligned_frames + 1 if np.linalg.norm(pixel - aim) <= 3. else 0
        self.aligned = self.aligned_frames >= 2

    def rebind_at_clearance(self, frame, measured, fingertip):
        if self.hardware_held or np.linalg.norm(measured - self.rim) > .0025:
            raise TrackingLost("The same seated target was not established at optical clearance.")
        center, outline = fit_outline(self.vision, frame, measured, anchored=True)
        if np.linalg.norm(center - self.rim) > .0025:
            raise TrackingLost("The clearance-view contour is outside the registered cell.")
        self.fingertip = fingertip
        self.tool_pixel = self.vision.project((fingertip - [0., 0., .0035])[None], np.eye(4))[0]
        self.contact_view, self.contact_views = None, 0
        self.bind_seated_contour(frame, center, outline)

    def measure_rim(self, vision, frame, prediction, plane_z):
        try:
            center, outline = super().measure_rim(vision, frame, prediction, plane_z)
        except MotionError as lost:
            if self.contact_view is not None or self.hardware_held:
                raise
            # The high wrist image and the two surveyed tag images registered
            # the same cell independently. Use them only as search origins.
            # Every returned contour still requires a fresh unpainted RGB fit.
            return self.registered_rim(vision, frame, plane_z, lost)
        # A strong highlight inside a cap can drag valid LK features several
        # millimetres while the upright tube is still seated in its cell.
        # Once there is a contact view the target may move with the jaws.
        if self.contact_view is None and not self.hardware_held and np.linalg.norm(center - self.rim) > .0025:
            return self.registered_rim(vision, frame, plane_z,
                                       TrackingLost("The tracked cap moved outside its registered cell."))
        return center, outline

    def push(self, frame, gap, force):
        try:
            return super().push(frame, gap, force)
        except TrackingLost as lost:
            if self.contact_view is not None or self.hardware_held or force >= .12:
                raise
            center, outline = self.registered_rim(self.vision, frame, self.plane_z, lost)
            self.bind_seated_contour(frame, center, outline)
