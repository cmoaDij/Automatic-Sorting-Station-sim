"""Single-color-camera tube-mouth tracking and post-lift shaft observation."""

import cv2
import numpy as np

from station_geometry import MotionError
from station_vision import Keyframe
from vial_learning.lk_circle import CirclePick, GripReleased, TrackingLost, fit_outline, on_plane


_grid = np.arange(-3., 3.001, .3)
_offsets_mm = np.stack(np.meshgrid(_grid, _grid), axis=-1).reshape(-1, 2)
_angles = np.arange(24) * (np.pi / 12)
_directions = np.column_stack((np.cos(_angles), np.sin(_angles)))
_radii_mm = np.array([4.15, 4.40, 4.65])
_profile_mm = np.array([-.72, 0., .72])
_samples_mm = (_offsets_mm[:, None, None, None, :] +
               (_radii_mm[:, None, None, None] + _profile_mm[:, None, None]) * _directions)
_sampling_px = (60. + _samples_mm * (60. / 8.8)).reshape(-1, 24, 2).astype(np.float32)


def check_lip_center(vision, frame, seed, fitted):
    """Resolve a large LK-to-lip discrepancy using color evidence around the whole rim."""
    # Three rectified pixels span one station lip highlight. Two highlights
    # separate a reliable local peak from competing jaw or rack highlights.
    travel = np.linalg.norm((fitted - seed)[:2])
    if travel <= .0009:
        return fitted
    patch, _, axes = vision.patch(frame.bgr, frame.world_from_flange, seed, np.eye(3)[:, :2], .0088, size=121)
    samples = cv2.remap(patch, _sampling_px[:, :, 0], _sampling_px[:, :, 1], cv2.INTER_LINEAR)
    samples = samples.reshape(_samples_mm.shape[:-1] + (3,)).astype(np.float32)
    middle = samples[:, :, 1]
    contrast = middle[..., 2] - .5 * (samples[:, :, 0, :, 2] + samples[:, :, 2, :, 2])
    red = middle[..., 2] - np.maximum(middle[..., 0], middle[..., 1])
    contrast = np.where(red > 12., contrast, np.minimum(contrast, 0.))
    # One bright metal edge can dominate a mean. Give each angle one vote and
    # trim the four brightest and darkest of the 24 directional samples.
    contrast.sort(axis=-1)
    distances = np.linalg.norm(_offsets_mm, axis=1)
    score = contrast[..., 4:-4].clip(-12., 60.).mean(axis=-1) - .35 * distances[:, None]
    cell, radius = np.unravel_index(score.argmax(), score.shape)
    if score[cell, radius] > 0. and distances[cell] * .001 < travel:
        return seed + axes @ (_offsets_mm[cell] * .001)
    return fitted


def measure_rgb(vision, frame, prediction, plane_z):
    seed = on_plane(vision, frame, prediction, plane_z)
    # A matched filter for the highlighted outer lip gives a second color
    # measurement around this frame's LK prediction. The inner edge supplies
    # the displayed circumference. Both fits run on unpainted color pixels.
    try:
        center = vision.tube_center(frame.bgr, frame.world_from_flange, seed, np.eye(3)[:, :2],
                                    half=.0088, size=121, search=.003)
        center = check_lip_center(vision, frame, seed, center)
    except MotionError:
        # A jaw may cover the outer lip while the local inner edge still spans
        # enough angles to fit its own center. The LK pixel is only the search seed.
        return fit_outline(vision, frame, seed, anchored=False)
    return fit_outline(vision, frame, center, anchored=True)


def shaft_strips(vision, frame, fingertip, radius):
    """Sample color across the two predicted silhouette edges in the calibrated tool frame."""
    tip = np.asarray(fingertip)
    view = vision.flange_from_camera[:2, 3] - tip[:2]
    distance = np.linalg.norm(view)
    near = view / distance
    side = np.r_[-near[1], near[0], 0.]
    along = np.linspace(.010, .031, 22)
    cross = np.linspace(-1.8, 1.8, 73)
    center = tip + np.r_[near * radius**2 / distance, 0.]
    tangent = radius * np.sqrt(1. - (radius / distance)**2)
    points = center + along[:, None, None] * np.array([0., 0., 1.]) + cross[None, :, None] * tangent * side
    uv = vision.project(points.reshape(-1, 3), np.eye(4)).reshape(*points.shape[:2], 2)
    h, w = frame.bgr.shape[:2]
    if np.any(uv < 1) or np.any(uv >= [w - 1, h - 1]):
        raise MotionError("The shaft is outside the color-camera view.")
    return cv2.remap(frame.bgr, uv[:, :, 0].astype('f'), uv[:, :, 1].astype('f'), cv2.INTER_LINEAR)


def shaft_evidence(strip):
    """Fit two coextensive color edges to the known cylindrical shaft silhouette."""
    pixels = strip.astype(np.float32)
    gradient = np.zeros(pixels.shape[:2], np.float32)
    gradient[:, 2:-2] = np.linalg.norm(pixels[:, 4:] - pixels[:, :-4], axis=2)
    edges = cv2.dilate(gradient, np.ones((1, 3), np.uint8))
    body = np.median(pixels[:, 26:47], axis=1)
    bright = body.mean(1)
    neutral = (bright > 15.) & (np.ptp(body, axis=1) < 9. + .15 * bright)
    rows = np.arange(len(strip))
    # Translation and the small variation of apparent width are fitted jointly
    # down the shaft. An isolated rack divider cannot supply two parallel edges.
    offset, slope, width = np.meshgrid(np.arange(-6, 7, 2), [-5., -2.5, 0., 2.5, 5.],
                                      [18, 20, 22, 24], indexing="ij")
    center = np.rint(36 + offset.ravel()[:, None] + slope.ravel()[:, None] *
                     np.linspace(-.5, .5, len(strip))).astype(int)
    left, right = center - width.ravel()[:, None], center + width.ravel()[:, None]
    good = neutral & (edges[rows, left] > 20.) & (edges[rows, right] > 20.)
    best = good[good.sum(1).argmax()]
    indices = rows[best]
    return int(best.sum()), int(np.ptp(indices)) if len(indices) else 0


class RgbCirclePick(CirclePick):
    """LK association, inner-rim measurement, and lift verification from wrist RGB."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tool_pixel = self.vision.project((self.fingertip - [0., 0., .0035])[None], np.eye(4))[0]
        self.contact_view = None
        self.contact_views = 0
        self.hardware_held = False
        self.release_samples = 0

    def refresh_features(self, frame, pixel, outline):
        try:
            self.bind_features(frame, pixel, outline)
        except MotionError:
            # LK has already tracked these points forward and backward in the
            # current frame, and RGB has just measured its rim. A refresh with
            # few new corners does not invalidate existing on-rim tracks.
            contour = (pixel + 1.32 * (outline - pixel)).astype(np.float32)
            points = self.tracker.points
            inside = [cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0.
                      for x, y in points[:, 0]]
            if np.count_nonzero(inside) < 4:
                raise
            self.tracker.points = points[inside]

    def measure_rim(self, vision, frame, prediction, plane_z):
        if self.contact_view is not None and np.linalg.norm(prediction-self.tool_pixel) <= self.contact_view[1]:
            # A tube travelling with the jaws keeps its optical size. Use the
            # registered contact view for scale, and the live RGB for every edge.
            canonical = Keyframe(frame.bgr, None, self.contact_view[0], frame.captured_at)
            center, outline = measure_rgb(vision, canonical, prediction, plane_z)
            pixel = vision.project(center[None], canonical.world_from_flange)[0]
            return on_plane(vision, frame, pixel, plane_z), outline
        return measure_rgb(vision, frame, prediction, plane_z)

    def push(self, frame, gap, force):
        stamp = frame.captured_at
        if self.binding == 'released':
            raise GripReleased("Bilateral grip ended before a confirmed lift.")
        if self.frame is not None and stamp is not None and self.frame.captured_at is not None:
            if stamp < self.frame.captured_at:
                raise TrackingLost("Wrist timestamps went backwards.")
            if stamp == self.frame.captured_at:
                if self.binding == 'lost':
                    raise TrackingLost("Tracking is suspended pending visual reacquisition.")
                return
        # Grip feedback can stop a motion. It never paints or erases a pixel.
        if self.contact_view is not None:
            held = .004 <= gap <= .009 and force >= .12
            self.hardware_held |= held
            self.release_samples = self.release_samples + 1 if self.hardware_held and not held else 0
            if self.release_samples >= 2:
                self.binding, self.circle = 'released', None
                raise GripReleased("Bilateral grip ended before a confirmed lift.")
        if self.binding == 'visually_occluded':
            self.frames += 1
            self.hidden_frames += 1
            self.frame = frame
            return
        try:
            super().push(frame, .013, 0.)
        except TrackingLost:
            if self.contact_view is None:
                raise
            self.binding, self.circle = 'visually_occluded', None
            self.hidden_frames += 1
        if self.binding == 'aligned_occlusion' and self.contact_view is not None:
            self.binding = 'visually_occluded'
        if self.circle is not None and self.contact_view is None:
            radius = np.median(np.linalg.norm(self.circle - self.last_visible_pixel, axis=1))
            close = np.linalg.norm(self.last_visible_pixel - self.tool_pixel) <= radius / 3.
            self.contact_views = self.contact_views + 1 if close else 0
            if self.contact_views >= 2:
                self.contact_view = frame.world_from_flange.copy(), radius

    def reacquire(self, frame, gap, force):
        if self.hardware_held or self.binding == 'visually_occluded':
            raise GripReleased("Pre-contact pixels cannot reacquire a transported tube.")
        return super().reacquire(frame, gap, force)

    def observe(self, frame, gap, force, previous_gap):
        rgb, state, height, track = super().observe(frame, gap, force, previous_gap)
        # Preserve green as an unambiguous annotation in the policy image. Real
        # rack labels and reflections can also appear green in the raw camera.
        raw = cv2.resize(frame.bgr, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        unpainted = np.all(rgb == raw, axis=2)
        green = rgb[:, :, 1]
        np.minimum(green, np.maximum(rgb[:, :, 0], rgb[:, :, 2]), out=green, where=unpainted)
        return rgb, state, height, track

    def confirm_shaft(self, frame, radius):
        rows, span = shaft_evidence(shaft_strips(self.vision, frame, self.fingertip, radius))
        if rows < 12 or span < 12:
            raise MotionError("Wrist RGB does not resolve both sides of the held tube over 12 mm.")
        return dict(matched_sections=rows, axial_span_mm=span)


def rgb_history(previous, current):
    return np.concatenate((np.zeros_like(current) if previous is None else previous, current), axis=1)
