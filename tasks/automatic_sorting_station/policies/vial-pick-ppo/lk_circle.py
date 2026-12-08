"""Track a nominated vial mouth in unpainted, time-ordered wrist images."""

import cv2
import numpy as np

from real_visual import LKTubeTracker
from station_geometry import MotionError, apply
from vial_learning.cap_measurement import depth_rim_center
from vial_learning.goal_pick_observation import MarkedPick
from vial_learning.goal_pick_policy import XY_SCALE_M


ANGLES = np.arange(48) * (2 * np.pi / 48)
DIRECTIONS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
# Radial search interval from V4's real inner-rim measurement.
RADII = np.linspace(.0028, .0045, 25)


class TrackingLost(MotionError):
    pass


class GripReleased(MotionError):
    """The previously tracked tube moved with the jaws and was then released."""


def on_plane(vision, frame, pixel, plane_z):
    optical = frame.world_from_flange @ vision.flange_from_camera
    ray = optical[:3, :3] @ np.linalg.solve(vision.K, [*pixel, 1.])
    if abs(ray[2]) < 1e-6:
        raise TrackingLost('The tracked camera ray is parallel to the rack.')
    distance = (plane_z - optical[2, 3]) / ray[2]
    if distance <= 0:
        raise TrackingLost('The tracked rim lies behind the camera.')
    return optical[:3, 3] + distance * ray


def circumference(vision, frame, center, radius):
    points = np.tile(center, (len(DIRECTIONS), 1))
    points[:, :2] += DIRECTIONS * radius
    return vision.project(points, frame.world_from_flange)


def measure(vision, frame, prediction, plane_z):
    """All search windows originate at this frame's optical-flow prediction."""
    seed = on_plane(vision, frame, prediction, plane_z)
    center = seed.copy()
    depth_fit = False
    if frame.depth_m is not None:
        try:
            center = depth_rim_center(vision, frame, seed)
            depth_fit = True
        except MotionError:
            pass
    return fit_outline(vision, frame, center, anchored=depth_fit)


def fit_outline(vision, frame, center, *, anchored):
    """Fit the inner circumference using only radial color profiles at this optical center."""
    points = np.broadcast_to(center, (len(DIRECTIONS), len(RADII), 3)).copy()
    points[:, :, :2] += DIRECTIONS[:, None] * RADII[None, :, None]
    uv = vision.project(points.reshape(-1, 3), frame.world_from_flange).reshape(*points.shape[:2], 2)
    h, w = frame.bgr.shape[:2]
    if np.any(uv < 0.) or np.any(uv >= [w - 1, h - 1]):
        raise TrackingLost('The tracked vial mouth left the wrist image.')
    patch = cv2.remap(frame.bgr, uv[:, :, 0].astype('f'), uv[:, :, 1].astype('f'), cv2.INTER_LINEAR)
    red = patch[:, :, 2].astype(float)
    gradient = np.diff(red, axis=1)
    idx = gradient.argmax(axis=1)
    rows = np.arange(len(DIRECTIONS))
    strength = gradient[rows, idx]
    chroma = red.max(axis=1) - patch[:, :, 1].mean(axis=1)
    contrast = max(2.2, np.percentile(strength, 25))
    good = (strength > contrast) & (chroma > 12.)
    radii = .5 * (RADII[idx] + RADII[idx + 1])
    if np.count_nonzero(good) < 14 or np.count_nonzero(np.any(good.reshape(6, -1), axis=1)) < 4:
        raise TrackingLost('The tracked inner rim has insufficient visible arc.')
    contour = (DIRECTIONS[good] * radii[good, None] * 1000.).astype('f')
    offset, axes, _ = cv2.fitEllipse(contour)
    if min(axes) <= 0 or max(axes) / min(axes) > 1.5 or np.linalg.norm(offset) > 1.6:
        if anchored:
            # A highlighted wall can supply the strongest edge on individual
            # rays. An independently established center lets all rays vote for a single
            # physical radius, within a pixel of its projected circumference.
            midpoints = (RADII[:-1] + RADII[1:]) * .5
            metric_pixel = (RADII[-1] - RADII[0]) / np.linalg.norm(uv[:, -1] - uv[:, 0], axis=1)
            nearby = np.abs(midpoints[:, None, None] - midpoints[None, None, :]) <= metric_pixel[None, :, None]
            strength_at_radius = np.where(nearby, gradient[None], -np.inf).max(axis=2)
            votes = (strength_at_radius > contrast) & (chroma[None] > 12.)
            support = votes.sum(axis=1)
            sectors = votes.reshape(len(midpoints), 6, -1).any(axis=2).sum(axis=1)
            eligible = (support >= 14) & (sectors >= 4)
            if eligible.any():
                radius = midpoints[np.argmax(np.where(eligible, support, -1))]
                return center, circumference(vision, frame, center, radius)
        raise TrackingLost('The tracked arc is inconsistent with a vial mouth.')
    if not anchored:
        center[:2] += np.asarray(offset) / 1000.
    radius = np.clip(np.mean(axes) / 2000., RADII[0], RADII[-1])
    return center, circumference(vision, frame, center, radius)


class CirclePick(MarkedPick):
    """A single address prompt followed by FK-independent image association."""

    measure_rim = staticmethod(measure)

    def __init__(self, vision, rack, address, fingertip, *, initial_circle=None):
        super().__init__(vision, rack, address, fingertip)
        self.prompt = self.rim.copy()
        self.initial_circle = None if initial_circle is None else np.asarray(initial_circle, dtype=float)
        if self.initial_circle is not None and (self.initial_circle.shape != (3,) or
                not np.isfinite(self.initial_circle).all() or self.initial_circle[2] <= 0):
            raise ValueError('An initial circle needs a finite image center and positive pixel radius.')
        self.plane_z = self.rim[2]
        self.tracker = None
        self.frame = None
        self.circle = None
        self.center = None
        self.aligned = False
        self.aligned_frames = 0
        self.binding = 'uninitialized'
        self.frames = 0
        self.seeds = 0
        self.flow_updates = 0
        self.hidden_frames = 0
        self.unloaded_frames = 0
        self.reacquisitions = 0
        self.last_visible_frame = None
        self.last_visible_circle = None
        self.last_visible_pixel = None

    def bind_features(self, frame, pixel, outline):
        mask = np.zeros(frame.bgr.shape[:2], np.uint8)
        poly = np.rint(pixel + (outline - pixel) * 1.32).astype(np.int32)
        cv2.fillConvexPoly(mask, poly, 255)
        self.tracker = LKTubeTracker(frame.bgr, pixel, feature_mask=mask)

    def refresh_features(self, frame, pixel, outline):
        self.bind_features(frame, pixel, outline)

    def push(self, frame, gap, force):
        if self.binding == 'released':
            raise GripReleased('Bilateral grip ended before a confirmed lift.')
        if self.binding == 'lost':
            raise TrackingLost('Tracking is suspended pending visual reacquisition.')
        if self.frame is not None and frame.captured_at is not None and self.frame.captured_at is not None:
            if frame.captured_at < self.frame.captured_at:
                raise TrackingLost('Wrist timestamps went backwards.')
            if frame.captured_at == self.frame.captured_at:
                return
        self.frames += 1
        self.frame = frame
        pinch = apply(frame.world_from_flange, self.fingertip)
        held = .004 <= gap <= .009 and force >= .12
        close_to_rim = pinch[2] <= self.plane_z + .004
        if self.binding == 'held':
            self.hidden_frames += 1
            self.unloaded_frames = 0 if held else self.unloaded_frames + 1
            if self.unloaded_frames >= 2:
                # The tube moved during transport. Pre-contact LK features no longer
                # identify it, even if an identical rim is visible at their pixels.
                self.binding = 'released'
                raise GripReleased('Bilateral grip ended before a confirmed lift.')
            return
        if held and self.aligned and close_to_rim:
            self.circle, self.binding = None, 'held'
            self.hidden_frames += 1
            return
        try:
            initial = self.prompt is not None
            if initial:
                prediction = (self.vision.project(self.prompt[None], frame.world_from_flange)[0]
                              if self.initial_circle is None else self.initial_circle[:2])
                self.prompt = None
                self.seeds += 1
            elif self.tracker is not None:
                prediction = self.tracker.track(frame.bgr)
                self.flow_updates += 1
            else:
                raise TrackingLost('The instructed rim needs visual reacquisition.')
            center, outline = self.measure_rim(self.vision, frame, prediction, self.plane_z)
            pixel = self.vision.project(center[None], frame.world_from_flange)[0]
            if initial and self.initial_circle is not None and np.linalg.norm(pixel - prediction) > self.initial_circle[2]:
                raise TrackingLost('The measured rim lies outside the supplied first-frame circle.')
            # Replenish sparse features only within the currently measured circle.
            if self.tracker is None:
                self.bind_features(frame, pixel, outline)
            elif len(self.tracker.points) < 8 or self.frames % 8 == 0:
                self.refresh_features(frame, pixel, outline)
            self.tracker.center = pixel.copy()
            self.center, self.circle, self.binding = center, outline, 'lk_circle'
            self.last_visible_circle, self.last_visible_pixel = outline.copy(), pixel.copy()
            self.last_visible_frame = frame
            reference = np.r_[pinch[:2], self.plane_z]
            reference_px = self.vision.project(reference[None], frame.world_from_flange)[0]
            self.aligned_frames = self.aligned_frames + 1 if np.linalg.norm(pixel - reference_px) <= 3. else 0
            self.aligned = self.aligned_frames >= 2
        except MotionError as error:
            self.circle, self.binding = None, 'lost'
            if self.aligned and (close_to_rim or held):
                self.binding = 'held' if held else 'aligned_occlusion'
                self.hidden_frames += 1
                return
            raise TrackingLost(str(error)) from error

    def reacquire(self, frame, gap, force):
        """At the last visible view, match the old raw crop before resuming LK."""
        reference = self.last_visible_frame
        if self.binding in ('held', 'released'):
            raise GripReleased('Pre-contact pixels cannot reacquire a transported tube.')
        if reference is None:
            raise TrackingLost('There is no verified image for reacquisition.')
        previous = reference.world_from_flange
        current = frame.world_from_flange
        angle = np.arccos(np.clip((np.trace(previous[:3, :3].T @ current[:3, :3]) - 1.) / 2., -1., 1.))
        if np.linalg.norm(current[:3, 3] - previous[:3, 3]) > .0005 or angle > np.deg2rad(.45):
            raise TrackingLost('Reacquisition requires returning to the last measured view.')
        pixel = self.last_visible_pixel
        x, y = np.rint(pixel).astype(int)
        extent = np.ceil(np.max(np.abs(self.last_visible_circle - pixel), axis=0)).astype(int) + 2
        w, h = np.maximum(5, extent)
        rows, cols = frame.bgr.shape[:2]
        if x < w + 3 or y < h + 3 or x + w + 4 >= cols or y + h + 4 >= rows:
            raise TrackingLost('The previous rim crop is outside the image.')
        patch = reference.bgr[y-h:y+h+1, x-w:x+w+1]
        roi = frame.bgr[y-h-3:y+h+4, x-w-3:x+w+4]
        corr = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, loc = cv2.minMaxLoc(corr)
        if peak < .8:
            raise TrackingLost('The previous tube appearance could not be confirmed.')
        shift = np.array(loc) - 3
        self.bind_features(frame, pixel + shift, self.last_visible_circle + shift)
        self.frame = None
        self.binding = 'reacquiring'
        self.push(frame, gap, force)
        self.reacquisitions += 1

    def observe(self, frame, gap, force, previous_gap):
        self.push(frame, gap, force)
        pinch = apply(frame.world_from_flange, self.fingertip)
        z = self.plane_z - (frame.world_from_flange[:3, :3] @ self.fingertip)[2] - .0035
        marked = frame.bgr.copy()
        visible = self.circle is not None and self.binding in ('lk_circle', 'registered_circle')
        feature = np.zeros(2)
        error = np.zeros(2)
        pixel = None
        if visible:
            cv2.polylines(marked, [np.rint(self.circle).astype(np.int32)], True, (35, 230, 45), 3, cv2.LINE_AA)
            pixel = self.last_visible_pixel
            feature = pixel / [marked.shape[1], marked.shape[0]] * 2. - 1.
            error = (self.center[:2] - pinch[:2]) / XY_SCALE_M
        state = np.asarray([*error, (frame.world_from_flange[2, 3] - z) / .052, gap / .013,
                            np.clip(force, 0., 2.), previous_gap / .013, float(visible), *feature], dtype=np.float32)
        rgb = cv2.cvtColor(cv2.resize(marked, (80, 60), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        info = dict(binding=self.binding, target_px=None if pixel is None else pixel.tolist(), frames=self.frames,
                    circle_px=self.circle.tolist() if visible else None)
        return rgb, state, z, info

