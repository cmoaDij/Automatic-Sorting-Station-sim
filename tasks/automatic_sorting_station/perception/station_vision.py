"""Sensor-only rack and vial observations from calibrated D435 keyframes."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from real_visual import CommissioningVision
from station_geometry import MotionError, apply, inside_slot_opening
from station_skills import Slot
from vision import red_mask, slot_center


# V4 vial body and cap lengths from the station's measured vial geometry.
V4_VIAL_LENGTH_M = .032 + .008


@dataclass(frozen=True)
class Keyframe:
    bgr: np.ndarray
    depth_m: np.ndarray | None
    world_from_flange: np.ndarray
    captured_at: float | None = None
    camera_name: str = "wrist"

    def jpeg(self):
        ok, encoded = cv2.imencode(".jpg", self.bgr, [cv2.IMWRITE_JPEG_QUALITY, 91])
        if not ok:
            raise MotionError("D435 keyframe could not be encoded.")
        return encoded.tobytes()


def save_rgbd_keyframes(path, frames):
    if not frames:
        return
    transforms = np.stack([frame.world_from_flange for frame in frames])
    if all(frame.bgr.shape == frames[0].bgr.shape for frame in frames):
        np.savez_compressed(path, bgr=np.stack([frame.bgr for frame in frames]),
                            depth_m=np.stack([frame.depth_m for frame in frames]),
                            world_from_flange=transforms)
        return
    arrays = {"world_from_flange": transforms, "camera_names": [f.camera_name for f in frames],
              "captured_at": [np.nan if f.captured_at is None else f.captured_at for f in frames]}
    for i, frame in enumerate(frames):
        arrays[f"{i}_bgr"] = frame.bgr
        arrays[f"{i}_depth_m"] = frame.depth_m
    np.savez_compressed(path, **arrays)


def oldest_capture_time(frames, fallback):
    times = [getattr(frame, "captured_at", None) for frame in frames]
    times = [fallback if stamp is None else stamp for stamp in times]
    if not np.isfinite(times).all():
        raise MotionError("The D435 supplied an invalid capture timestamp.")
    return min(times, default=fallback)


def visible_slot_interior(vision, frame, center, axes):
    """An empty cell exposes surfaces below its rim. A cover can also have no red cap."""
    half = vision.rack["clear_width_m"] / 2
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    pixels = vision.project(center + corners @ axes.T, frame.world_from_flange)
    height, width = frame.depth_m.shape
    if not np.isfinite(pixels).all() or (pixels < 0).any() or (pixels >= [width, height]).any():
        return False
    start = np.floor(pixels.min(axis=0)).astype(int)
    stop = np.minimum(np.ceil(pixels.max(axis=0)).astype(int) + 1, [width, height])
    depth = frame.depth_m[start[1]:stop[1], start[0]:stop[0]]
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(pixels - start).astype(np.int32), 1)
    rows, cols = np.nonzero(mask.astype(bool) & np.isfinite(depth) & (depth > 0))
    if not len(rows):
        return False
    rays = np.column_stack((cols + start[0], rows + start[1], np.ones(len(rows)))) @ np.linalg.inv(vision.K).T
    world = apply(frame.world_from_flange @ vision.flange_from_camera, rays * depth[rows, cols, None])
    return bool(np.median((world - center) @ np.cross(axes[:, 0], axes[:, 1])) < 0)


def vial_rim_height(vision, frame, opening, nominal_top_m, *, max_top_m=None):
    flange = frame.world_from_flange
    if max_top_m is None:
        low, high = nominal_top_m - .009, nominal_top_m + .014
        view_low = nominal_top_m - .004
    else:
        low, high = 0., max_top_m
        view_low = low
    corners = opening + np.array([[x, y, z] for x in (-.006, .006) for y in (-.006, .006)
                                  for z in (view_low, high)])
    px = vision.project(corners, flange)
    u0, v0 = np.maximum(np.floor(px.min(axis=0)).astype(int), 0)
    u1, v1 = np.minimum(np.ceil(px.max(axis=0)).astype(int) + 1, vision.resolution)
    if u1 <= u0 or v1 <= v0 or frame.depth_m.shape != frame.bgr.shape[:2]:
        raise MotionError("The expected vial top is outside the aligned D435 image.")
    depth = frame.depth_m[v0:v1, u0:u1]
    patch = frame.bgr[v0:v1, u0:u1]
    valid = red_mask(patch) & np.isfinite(depth) & (depth > 0.05)
    v, u = np.nonzero(valid)
    rays = np.column_stack((u + u0, v + v0, np.ones(len(u)))) @ vision.inv_intrinsics.T
    world = apply(flange @ vision.flange_from_camera, rays * depth[valid, None])
    xy = np.linalg.norm(world[:, :2] - opening[:2], axis=1)
    dz = world[:, 2] - opening[2]
    surface = world[(xy < .0052) & (dz > low) & (dz < high)]
    if len(surface) < 12:
        raise MotionError("Too few valid depth pixels to measure the vial rim height.")
    top = np.percentile(surface[:, 2], 85)
    plane = surface[np.abs(surface[:, 2] - top) <= .0011]
    if len(plane) < 10:
        raise MotionError("The vial rim is unresolved in the D435 depth image.")
    return float(np.median(plane[:, 2]))


def held_vial_bottom(vision, frame, tip_in_flange, radius_m, *, with_axis=False):
    """Fit the known vial cylinder to the D435 depth surface between tip and bottom."""
    tip = np.asarray(tip_in_flange)
    sections = tip[2] + np.array([.009, .033])
    end_z = tip[2] + .037
    origin_z = float(np.mean(sections))
    valid = np.isfinite(frame.depth_m) & (frame.depth_m > .05)
    v, u = np.nonzero(valid)
    rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(vision.K).T
    points = apply(vision.flange_from_camera, rays * frame.depth_m[valid, None])
    near = np.linalg.norm(points[:, :2] - tip[:2], axis=1) < radius_m + .003
    points = points[near & (sections[0] < points[:, 2]) & (points[:, 2] < sections[1])]
    if len(points) < 50 or np.ptp(points[:, 2]) < .012:
        raise MotionError("D435 depth does not resolve the held vial shaft.")
    points = points[::max(1, len(points) // 500)]
    z = points[:, 2] - origin_z

    def residual(values):
        xy = tip[:2] + values[:2] + z[:, None] * values[2:]
        return np.linalg.norm(points[:, :2] - xy, axis=1) - radius_m

    bounds = np.array([.003, .003, .11, .11])
    fit = least_squares(residual, np.zeros(4), bounds=(-bounds, bounds), loss="soft_l1", f_scale=.00035)
    inliers = np.abs(fit.fun) < .0008
    if (not fit.success or np.mean(inliers) < .70 or np.any(np.abs(fit.x) >= bounds * .98)
            or np.linalg.norm(fit.x[2:]) > .105):
        raise MotionError("D435 depth does not confirm a centered, nearly vertical held vial.")
    xy = tip[:2] + fit.x[:2] + (end_z - origin_z) * fit.x[2:]
    bottom = np.r_[xy, end_z]
    if with_axis:
        downward = np.r_[fit.x[2:], 1.]
        return bottom, downward / np.linalg.norm(downward)
    return bottom


def metric_opening(vision, frame, nominal, rack_axes):
    """Measure the visible divider tops in the rack plane using aligned depth."""
    valid = np.isfinite(frame.depth_m) & (frame.depth_m > .05) & ~red_mask(frame.bgr)
    v, u = np.nonzero(valid)
    rays = np.column_stack((u, v, np.ones(len(u)))) @ np.linalg.inv(vision.K).T
    world = apply(frame.world_from_flange @ vision.flange_from_camera, rays * frame.depth_m[valid, None])
    planar = world[np.abs(world[:, 2] - nominal[2]) < .0008]
    xy = (planar - nominal) @ rack_axes
    pitch = vision.rack["pitch_m"]
    correction = []
    for axis in (0, 1):
        edges = []
        near = np.abs(xy[:, 1 - axis]) < .0045
        for sign in (-1, 1):
            expected = sign * pitch / 2.0
            offsets = xy[near & (np.abs(xy[:, axis] - expected) < .0025), axis] - expected
            if len(offsets) < 12:
                continue
            counts, bins = np.histogram(offsets, bins=25, range=(-.0025, .0025))
            highest = int(np.argmax(counts))
            peak = (bins[highest] + bins[highest + 1]) / 2.0
            selected = offsets[np.abs(offsets - peak) < .00045]
            if len(selected) >= 12:
                edges.append(float(np.median(selected)))
        if not edges or np.ptp(edges) > .0012:
            raise MotionError("D435 depth does not resolve a divider on both axes of the selected opening.")
        # A visible single edge constrains the center through the calibrated grid pitch.
        correction.append(float(np.mean(edges)))
    return nominal + rack_axes @ correction


def matching_color_opening(vision, frame, nominal, axes, measured):
    """Check the divider middles or their visible ends against the independent depth opening."""
    for include_ends in (False, True):
        strip = {"strip_half_width_m": .53 * vision.rack["pitch_m"]} if include_ends else {}
        try:
            color, _ = vision.opening_center(frame.bgr, frame.world_from_flange, nominal, axes,
                                             check_occupancy=False, **strip)
        except MotionError:
            if include_ends:
                raise
            continue
        if np.linalg.norm(color - measured) <= .002:
            return color
    raise MotionError("D435 color and depth disagree on the selected opening.")


def inspect_held_opening(vision, keyframe, nominal, rack_axes, tip_in_flange, radius_m, *, revisit):
    """Inspect the hole from bounded views at the held-vial clearance height."""
    last_error = None
    for offset in (0., .002, -.002):
        if offset:
            revisit(rack_axes[:, 0] * offset)
        frame = keyframe()
        try:
            metric = metric_opening(vision, frame, nominal, rack_axes)
            center = matching_color_opening(vision, frame, nominal, rack_axes, metric)
            if np.linalg.norm(center - nominal) > .0025:
                raise MotionError("The close-view hole disagrees with the calibrated rack position.")
            tube_bottom = held_vial_bottom(vision, frame, tip_in_flange, radius_m)
            return metric, tube_bottom, frame
        except MotionError as error:
            last_error = error
    raise last_error


class StationVision(CommissioningVision):
    def __init__(self, data, rack_plane_z, *, vial_length_m=V4_VIAL_LENGTH_M):
        super().__init__(data)
        if not np.isfinite(vial_length_m) or vial_length_m <= 0:
            raise ValueError("Placement observation requires a positive calibrated vial length.")
        self.vial_length_m = vial_length_m
        self.rack_plane_z = rack_plane_z
        self.inv_intrinsics = np.linalg.inv(self.K)

    def locate_slots(self, frame):
        flange = frame.world_from_flange
        survey, _ = self.acquire_rack(frame.bgr, flange, (4, 3))
        occupancy = self.inspect_both(frame.bgr, flange, survey)
        plane, _ = self.locate_id4_on_plane(frame.bgr, flange, self.rack_plane_z)
        return plane, occupancy

    def inspect(self, frames, source_slot, target_slot, *, measure_top):
        rack, occupancy = self.locate_slots(frames[-1])
        slots = {}
        for name in (source_slot, target_slot):
            reading = occupancy[name]
            box, slot = name.split("/")
            center = apply(rack, slot_center(self.rack, box, slot))
            state = "unknown" if reading["review"] else reading["state"]
            if name == target_slot and state == "empty" and not visible_slot_interior(self, frames[-1], center, rack[:3, :2]):
                state = "unknown"
            if name == target_slot and state == "occupied" and measure_top:
                try:
                    axes = rack[:3, :2]
                    openings = np.array([metric_opening(self, frame, center, axes) for frame in frames])
                    for frame, opening in zip(frames, openings, strict=True):
                        if np.linalg.norm(opening - center) > .0025:
                            raise MotionError("D435 color and depth do not confirm the selected divider geometry.")
                        matching_color_opening(self, frame, center, axes, opening)
                    caps = np.array([self.vial_top(frame, opening, axes)
                                     for frame, opening in zip(frames, openings, strict=True)])
                except MotionError:
                    slots[name] = Slot(state=state, center_m=tuple(center))
                    continue
                relative = caps - openings
                # The resolved upright rim lies over this opening and its shaft crosses the divider plane.
                within_walls = inside_slot_opening(caps, openings, axes, self.rack["clear_width_m"])
                rim_height = relative @ rack[:3, 2]
                inserted = within_walls & (rim_height > 0.) & (rim_height < self.vial_length_m)
                z_error = relative[:, 2] - self.rack["tube_top_m"]
                xy_error = np.linalg.norm(relative[:, :2], axis=1)
                stable = (len(caps) >= 2 and np.ptp(caps[:, 2]) <= .0005
                          and np.linalg.norm(caps[-1, :2] - caps[0, :2]) <= .0008
                          and np.linalg.norm(openings[-1, :2] - openings[0, :2]) <= .0008)
                slots[name] = Slot(state, tuple(openings.mean(axis=0)), float(z_error[np.argmax(np.abs(z_error))]),
                                   float(xy_error.max()), bool(stable), vial_in_opening=bool(inserted.all()))
            else:
                slots[name] = Slot(state, tuple(center))
        return rack, slots

    def vial_top(self, frame, opening, rack_axes):
        """Measure a red rim's metric height and refine its XY in the rectified color frame."""
        center = opening.copy()
        center[2] = vial_rim_height(self, frame, opening, self.rack["tube_top_m"],
                                    max_top_m=self.vial_length_m + self.rack["tube_top_m"])
        return self.tube_center(frame.bgr, frame.world_from_flange, center, rack_axes)
