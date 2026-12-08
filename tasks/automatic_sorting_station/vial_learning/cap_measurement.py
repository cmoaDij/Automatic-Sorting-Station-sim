"""Measure the nominated cap center from an aligned RGB-D frame."""

import numpy as np

from station_geometry import MotionError, apply
from vision import red_mask


def depth_rim_center(vision, frame, nominal):
    """Fit the outer rim of the nominated red cap in the measured RGB-D top plane."""
    crop_xy = np.array([[-.008, -.008], [-.008, .008], [.008, -.008], [.008, .008]])
    corners = nominal + np.column_stack((crop_xy, np.zeros(4)))
    uv = vision.project(corners, frame.world_from_flange)
    lo = np.maximum(0, np.floor(uv.min(0)).astype(int))
    hi = np.minimum(vision.resolution, np.ceil(uv.max(0)).astype(int) + 1)
    x, y = lo
    depth = frame.depth_m[y:hi[1], x:hi[0]]
    image = frame.bgr[y:hi[1], x:hi[0]]
    if not depth.size:
        raise MotionError("The nominated cap is outside the RGB-D frame.")
    valid = np.isfinite(depth) & (depth > .05) & red_mask(image)
    v, u = np.nonzero(valid)
    rays = np.column_stack((u + x, v + y, np.ones(len(u)))) @ np.linalg.inv(vision.K).T
    points = apply(frame.world_from_flange @ vision.flange_from_camera, rays * depth[valid, None])
    radius = vision.rack.get("vial_rim_radius_m", .0053)
    xy = points[(abs(points[:, 2] - nominal[2]) < .0007) &
                (np.linalg.norm(points[:, :2] - nominal[:2], axis=1) < .007), :2]
    if len(xy) < 30:
        raise MotionError("Too few red depth returns at the nominated cap height.")
    center = np.median(xy, axis=0)
    directions = np.column_stack((np.cos(np.arange(16) * np.pi / 16.),
                                  np.sin(np.arange(16) * np.pi / 16.)))
    projection = (xy - center) @ directions.T
    low, high = np.percentile(projection, [1, 99], axis=0)
    resolved = (high - low > 1.7 * radius) & (high - low <= 2.2 * radius)
    if np.count_nonzero(resolved) < 8 or np.linalg.cond(directions[resolved]) > 3:
        raise MotionError("The RGB-D cap contour does not span two independent axes.")
    center += np.linalg.lstsq(directions[resolved], ((low + high) / 2.)[resolved], rcond=None)[0]
    if np.linalg.norm(center - nominal[:2]) > .003:
        raise MotionError("The depth rim disagrees with the surveyed cell.")
    return np.r_[center, nominal[2]]
