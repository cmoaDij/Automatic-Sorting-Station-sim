"""Register visible shell and lid surfaces from calibrated, synchronized RGB-D views."""

from dataclasses import dataclass

import cv2
import numpy as np
from box_vision import BoxVision
from scipy.spatial.transform import Rotation
from station_geometry import MotionError, apply, transform
from station_skills import Box


PLANE_FIT_TOLERANCE_M = .0013


@dataclass(frozen=True)
class Cloud:
    points: np.ndarray
    normals: np.ndarray
    hue: np.ndarray
    camera_name: str


def cloud(camera, frame, *, include_neutral=False):
    stride = 2
    bgr = np.ascontiguousarray(frame.bgr[::stride, ::stride])
    depth = frame.depth_m[::stride, ::stride]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v, u = np.indices(depth.shape, dtype=np.float32)
    k = camera.K
    valid = np.isfinite(depth) & (depth >= .05)
    z = np.where(valid, depth, 0.)
    xyz = np.stack(((stride * u - k[0, 2]) * z / k[0, 0],
                    (stride * v - k[1, 2]) * z / k[1, 1], z), axis=2)
    across = xyz[1:-1, 2:] - xyz[1:-1, :-2]
    down = xyz[2:, 1:-1] - xyz[:-2, 1:-1]
    normals = np.cross(across, down)
    length = np.linalg.norm(normals, axis=2)
    inner = hsv[1:-1, 1:-1]
    mask = (valid[1:-1, 1:-1] & (length > 1.e-8) & (np.linalg.norm(across, axis=2) < .027)
            & (np.linalg.norm(down, axis=2) < .027))
    hue = np.where((inner[:, :, 1] > 52) & (inner[:, :, 2] > 12), inner[:, :, 0].astype(np.int16), -1)
    if not include_neutral:
        mask &= hue >= 0
    world = frame.world_from_flange @ camera.flange_from_camera
    return Cloud(apply(world, xyz[1:-1, 1:-1][mask]),
                 (normals[mask] / length[mask, None]) @ world[:3, :3].T, hue[mask], frame.camera_name)


@dataclass(frozen=True)
class Plane:
    axis: int
    coordinate: float
    normal: np.ndarray
    point: np.ndarray
    count: int
    view: int
    rms: float


def fit_plane(points, normal, tangents, extent, *, tolerance=PLANE_FIT_TOLERANCE_M):
    if len(points) < 22:
        return None
    offset = points @ normal
    # The largest depth layer isolates the face from its bevel and parallel inner wall.
    start = np.round(offset / .00055).astype(np.int32)
    bins, count = np.unique(start, return_counts=True)
    layer = bins[int(np.argmax(count))] * .00055
    keep = points[np.abs(offset - layer) <= .006]
    for band in (.0020, tolerance):
        if len(keep) < 22:
            return None
        point = keep.mean(axis=0)
        matrix = keep - point
        _, axes = np.linalg.eigh(matrix.T @ matrix)
        measured = axes[:, 0]
        if measured @ normal < 0.:
            measured = -measured
        keep = keep[np.abs(matrix @ measured) < band]
    if len(keep) < max(22, .50 * len(points)) or np.any(np.ptp(keep @ tangents, axis=0) < extent):
        return None
    point = keep.mean(axis=0)
    rms = float(np.sqrt(np.mean(((keep - point) @ measured)**2)))
    return point, measured, len(keep), rms


class MarkerlessBoxVision(BoxVision):
    @classmethod
    def configured(cls, wrist, cameras, profile):
        vision = cls.from_profile(wrist, profile, horizontal_m=.004, vertical_m=.003, rotation_deg=3.)
        vision.cameras = {"wrist": wrist, **cameras}
        vision.geometry = profile
        return vision

    def box_clouds(self, box, frames, *, clouds=None):
        low, high = self.geometry["boxes"][box]["docked_rim"]["hue"]
        data = []
        if clouds is None:
            clouds = [cloud(self.cameras[frame.camera_name], frame) for frame in frames]
        for points in clouds:
            match = ((points.hue >= low) & (points.hue <= high)) | (points.hue < 0)
            data.append(Cloud(points.points[match], points.normals[match], points.hue[match], points.camera_name))
        return data

    def planes(self, box, views, seed):
        config = self.geometry["boxes"][box]
        low, high = np.asarray(config["body_bounds_m"])
        center_axes = seed[:3, :3]
        lid_top = config["body_from_closed_lid"][2][3] + config["lid_bounds_m"][1][2]
        faces = [(axis, boundary) for axis in (0, 1) for boundary in (low[axis], high[axis])]
        results = []
        for i, view in enumerate(views):
            colored = view.hue >= 0
            points = view.points[colored]
            local = (points - seed[:3, 3]) @ center_axes
            aligned = np.abs(view.normals[colored] @ center_axes) > np.cos(np.deg2rad(16.))
            for axis, boundary in (*faces, (2, lid_top), (2, high[2]), (2, low[2])):
                tangents = [j for j in range(3) if j != axis]
                span = [.025, .014] if axis < 2 else [.033, .033]
                near = np.abs(local[:, axis] - boundary) < .012
                if axis < 2:
                    along = local[:, tangents[0]]
                    near &= ((along > low[tangents[0]] + .006) & (along < high[tangents[0]] - .006)
                             & (local[:, 2] > low[2] + .004) & (local[:, 2] < high[2] - .006))
                else:
                    xy = local[:, :2]
                    near &= np.all((xy > low[:2] - .004) & (xy < high[:2] + .004), axis=1)
                    if boundary == high[2]:
                        distance = np.minimum(np.abs(xy - low[:2]), np.abs(xy - high[:2]))
                        near &= (distance.min(axis=1) < .008) & (np.abs(local[:, 2] - boundary) < .005)
                    elif boundary == lid_top:
                        near &= np.all((xy > low[:2] + .010) & (xy < high[:2] - .010), axis=1)
                selected = points[near & aligned[:, axis]]
                fitted = fit_plane(selected, center_axes[:, axis], center_axes[:, tangents], span)
                if fitted is not None:
                    point, normal, count, rms = fitted
                    results.append(Plane(axis, boundary, normal, point, count, i, rms))
        return results

    def rim_height(self, box, views, seed, walls, up):
        """Recover the shell's z origin from the exposed rim edges of visible walls."""
        low, high = np.asarray(self.geometry["boxes"][box]["body_bounds_m"])
        heights = []
        for wall in walls:
            view = views[wall.view]
            colors = view.hue >= 0
            local = (view.points[colors] - seed[:3, 3]) @ seed[:3, :3]
            same_surface = np.abs((view.points[colors] - wall.point) @ wall.normal) < .0012
            tangent = 1 - wall.axis
            z = (view.points[colors] - seed[:3, 3]) @ up
            valid = (same_surface & (z > -.010) & (z < .008) & (local[:, tangent] > low[tangent] + .008)
                     & (local[:, tangent] < high[tangent] - .008))
            width, z = local[valid, tangent], z[valid]
            if len(width) < 30:
                continue
            bins = np.floor(width / .008).astype(int)
            edge = [np.max(z[bins == i]) for i in np.unique(bins) if np.count_nonzero(bins == i) >= 3]
            if len(edge) >= 7 and np.ptp(width) > .055:
                top = float(np.median(edge))
                if -.004 <= top <= .005 and np.median(np.abs(np.asarray(edge) - top)) <= .0018:
                    heights.append(top + .00045)
        if not heights or np.ptp(heights) > .0028:
            return None
        return float(seed[:3, 3] @ up + np.mean(heights))

    def estimate(self, box, views, seeds, *, minimum_views=1):
        for seed in seeds:
            measurements = self.planes(box, views, seed)
            grouped = [[p for p in measurements if p.axis == axis] for axis in range(3)]
            contributors = {views[p.view].camera_name for p in measurements}
            if not grouped[0] or not grouped[1] or len(contributors) < minimum_views:
                continue
            x, y = (np.mean([p.normal for p in group], axis=0) for group in grouped[:2])
            z = np.mean([p.normal for p in grouped[2]], axis=0) if grouped[2] else np.cross(x, y)
            directions = np.stack((x, y, z), axis=1)
            if np.max(np.abs(directions.T @ directions - np.eye(3))) > .095:
                continue
            u, _, vh = np.linalg.svd(directions)
            axes = u @ vh
            if any(p.normal @ axes[:, p.axis] < np.cos(np.deg2rad(2.5)) for p in measurements):
                continue
            offsets = [np.array([p.point @ axes[:, p.axis] - p.coordinate for p in group]) for group in grouped]
            if not grouped[2]:
                height = self.rim_height(box, views, seed, grouped[0] + grouped[1], axes[:, 2])
                if height is None:
                    continue
                offsets[2] = np.array([height])
            if any(np.ptp(value) > .0025 for value in offsets):
                continue
            body = transform(axes, axes @ [np.mean(value) for value in offsets])
            if np.linalg.norm(body[:3, 3] - seed[:3, 3]) > .018:
                continue
            return body
        return None

    def estimate_body(self, box, frames, *, seed=None, minimum_views=1, support=None):
        if not frames:
            return None
        seeds = [seed] if seed is not None else [
            loc.world_from_body for loc in self.calibration[box].supports if support is None or loc.name == support]
        views = self.box_clouds(box, frames)
        result = self.estimate(box, views, seeds, minimum_views=minimum_views)
        if result is None and seed is None and support in (None, "Dock_B"):
            return self.seated_rim(box, frames, views)
        return result

    def body_pose(self, box, frame, detections=None):
        return self.estimate_body(box, (frame,))

    def seated_rim(self, box, frames, views):
        settings = self.calibration[box]
        for frame in frames:
            body = self.docked_rim_pose(frame, settings, camera=self.cameras[frame.camera_name])
            if body is None:
                continue
            walls = [p for p in self.planes(box, views, body)
                     if p.axis < 2 and views[p.view].camera_name != frame.camera_name]
            if walls and all(
                abs((p.point - body[:3, 3]) @ body[:3, p.axis] - p.coordinate) <= .002
                and p.normal @ body[:3, p.axis] >= np.cos(np.deg2rad(2.5)) for p in walls
            ):
                return body
        return None

    def measure_lid(self, box, views, body):
        config = self.geometry["boxes"][box]
        closed = np.asarray(config["body_from_closed_lid"])
        lo, hi = np.asarray(config["lid_bounds_m"])
        pivot = np.asarray(config["hinge_pivot_body_m"])
        axis = np.asarray(config["opening_axis_body"])
        xyz = np.concatenate([data.points for data in views])
        normal = np.concatenate([data.normals for data in views])
        colored = np.concatenate([data.hue >= 0 for data in views])
        local = (xyz - body[:3, 3]) @ body[:3, :3]
        directions = normal @ body[:3, :3]
        in_range = np.linalg.norm(local - pivot, axis=1) < .154
        local, directions, colored = local[in_range], directions[in_range], colored[in_range]
        if not len(local):
            return None
        candidates = []
        for angle in range(-2, 130, 2):
            rotation = Rotation.from_rotvec(np.deg2rad(angle) * axis).as_matrix()
            lid = transform(rotation, pivot - rotation @ pivot) @ closed
            z = lid[:3, 2]
            facing = np.abs(directions @ z) > np.cos(np.deg2rad(6.))
            if angle < 20:
                facing &= colored
            positions = (local[facing] - lid[:3, 3]) @ lid[:3, :3]
            interior = np.all((positions[:, :2] > lo[:2] + .012) & (positions[:, :2] < hi[:2] - .012), axis=1)
            for plane in (0., hi[2]):
                selected = positions[interior & (np.abs(positions[:, 2] - plane) < .003)]
                if len(selected) >= 24 and np.min(np.ptp(selected[:, :2], axis=0)) > .046:
                    # Favor a large, contiguous lid patch at the expected hinge radius.
                    score = len(selected) / (1. + 800. * np.mean(np.abs(selected[:, 2] - plane)))
                    candidates.append((score, angle, selected, lid))
        if not candidates:
            return None
        score, angle, selected, lid = max(candidates, key=lambda item: item[0])
        if any(abs(other - angle) > 8 and weight > .75 * score for weight, other, *_ in candidates):
            return None
        fitted = fit_plane(selected, np.array([0., 0., 1.]), np.eye(3)[:, :2], [.043, .043])
        if fitted is None:
            return None
        normal = lid[:3, :3] @ fitted[1]
        closed_z = closed[:3, 2]
        measured = np.rad2deg(np.arctan2(np.cross(closed_z, normal) @ axis, closed_z @ normal))
        return float(measured) if abs(measured - angle) < 5. else None

    def dock_floor_visible(self, frame):
        center = np.asarray(self.geometry["dock_floor_center_m"])
        half = self.geometry["dock_floor_half_width_m"]
        camera = self.cameras[frame.camera_name]
        grid = np.linspace(-half, half, 9)
        points = center + np.array([[x, y, 0.] for x in grid for y in grid])
        view = np.linalg.inv(frame.world_from_flange @ camera.flange_from_camera)
        expected = apply(view, points)
        if np.any(expected[:, 2] <= 0.):
            return False
        pixel = expected @ camera.K.T
        u, v = np.rint(pixel[:, :2] / pixel[:, 2:]).astype(int).T
        h, w = frame.depth_m.shape
        if np.any((u < 1) | (u >= w - 1) | (v < 1) | (v >= h - 1)):
            return False
        delta = frame.depth_m[v, u] - expected[:, 2]
        if np.count_nonzero(np.abs(delta) < .003) < 74 or np.any(delta < -.010):
            return False
        # Inspect the whole visible footprint for a narrow object between the grid samples.
        x0, y0, x1, y1 = u.min(), v.min(), u.max() + 1, v.max() + 1
        polygon = np.column_stack((u[[0, 8, 80, 72]] - x0, v[[0, 8, 80, 72]] - y0))
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillConvexPoly(mask, polygon.astype(np.int32), 1)
        depth = frame.depth_m[y0:y1, x0:x1]
        yy, xx = np.nonzero((mask != 0) & np.isfinite(depth) & (depth > .05))
        rays = np.column_stack((xx + x0, yy + y0, np.ones(len(xx)))) @ camera.inv_intrinsics.T
        xyz = apply(np.linalg.inv(view), depth[yy, xx, None] * rays)
        return bool(np.count_nonzero(xyz[:, 2] > center[2] + .010) < 5)

    @staticmethod
    def epochs(frames):
        groups = []
        for frame in sorted(frames, key=lambda view: -np.inf if view.captured_at is None else view.captured_at):
            if (not groups or frame.captured_at is None or groups[-1][0].captured_at is None
                    or frame.captured_at - groups[-1][0].captured_at > .065):
                groups.append([])
            groups[-1].append(frame)
        return groups

    def inspect(self, frames, *, contents_for=None):
        groups = self.epochs(frames)
        multiview = [batch for batch in groups if len({frame.camera_name for frame in batch}) >= 2]
        observations = [
            (batch, [cloud(self.cameras[f.camera_name], f, include_neutral=True) for f in batch])
            for batch in multiview
        ]
        boxes = {}
        for name, settings in self.calibration.items():
            readings = []
            for batch, clouds in observations:
                views = self.box_clouds(name, batch, clouds=clouds)
                seeds = [support.world_from_body for support in settings.supports]
                body = self.estimate(name, views, seeds, minimum_views=2)
                if body is None:
                    body = self.seated_rim(name, batch, views)
                if body is not None:
                    readings.append((batch, body, self.measure_lid(name, views, body)))
            if len(readings) < 2:
                continue
            (before, first, a), (after, last, b) = readings[-2:]
            stable = (np.linalg.norm(first[:3, 3] - last[:3, 3]) <= .0015
                      and Rotation.from_matrix(first[:3, :3].T @ last[:3, :3]).magnitude() <= np.deg2rad(1.))
            locations = {support.name for support in settings.supports if support.contains(last)}
            location = next(iter(locations)) if len(locations) == 1 else None
            lid_stable = a is not None and b is not None and abs(a - b) <= 1.
            contents = None
            if contents_for == name and lid_stable and b > 60.:
                x = self.contents_in_views(before, first, settings)
                y = self.contents_in_views(after, last, settings)
                contents = y if x is not None and x == y else None
            boxes[name] = Box(location, tuple(last[:3, 3]), b, bool(stable), bool(lid_stable), contents)
        clear = sum(any(self.dock_floor_visible(frame) for frame in batch) for batch in groups)
        return boxes, True if clear >= 2 else None

    def contents_in_views(self, frames, body, settings):
        for frame in frames:
            camera = self.cameras[frame.camera_name]
            if getattr(camera, "resolution", None) is None:
                continue
            try:
                contents = self.inspect_contents(frame, body, settings, camera=camera)
            except MotionError:
                continue
            if contents is not None:
                return contents
        return None
