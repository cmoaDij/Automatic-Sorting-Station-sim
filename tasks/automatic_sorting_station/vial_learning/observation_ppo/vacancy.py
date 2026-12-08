"""Resolve a free line of sight through the nominated cell in the held wrist view."""

import cv2
import numpy as np


def through_opening(vision, frame, center, axes, vial_radius):
    # A seated vial can translate up to the body-to-divider clearance on
    # each axis. Every admissible vial covers this smaller central disk.
    half = vision.rack["clear_width_m"] / 2.
    radius = vial_radius - np.sqrt(2.) * (half - vial_radius)
    angle = np.linspace(0., 2. * np.pi, 24, endpoint=False)
    circle = np.column_stack((np.cos(angle), np.sin(angle)))
    corners = vision.project(center + radius * circle @ axes.T, frame.world_from_flange)
    width, height = vision.resolution
    x0, y0 = np.maximum(0, np.floor(corners.min(axis=0)).astype(int))
    x1, y1 = np.minimum([width, height], np.ceil(corners.max(axis=0)).astype(int) + 1)
    if x0 >= x1 or y0 >= y1:
        return False
    mask = np.zeros((y1-y0, x1-x0), np.uint8)
    cv2.fillConvexPoly(mask, np.rint(corners - [x0, y0]).astype(np.int32), 1)
    depth = frame.depth_m[y0:y1, x0:x1]
    y, x = np.nonzero((mask != 0) & np.isfinite(depth) & (depth > .05))
    if not len(y):
        return False
    camera = frame.world_from_flange @ vision.flange_from_camera
    rays = np.column_stack((x + x0, y + y0, np.ones(len(x)))) @ np.linalg.inv(vision.K).T
    points = rays * depth[y, x, None] @ camera[:3, :3].T + camera[:3, 3]
    signed = (points - center) @ np.cross(*axes.T)
    # Require a contiguous depth surface through the center of the aperture.
    # Eroding a single pixel ring removes silhouette and mixed-depth pixels.
    below = np.zeros_like(mask)
    below[y, x] = signed < -.0012
    interior = cv2.erode(below, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return bool(np.count_nonzero(interior) >= 12)
