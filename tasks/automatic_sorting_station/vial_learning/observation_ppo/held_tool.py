"""Locate the bottom of the held vial using its two shaft edges and distal arc in RGB."""

import cv2
import numpy as np


def estimate_bottom(vision, bgr, pinch, length, radius):
    nominal = pinch + np.array([0., 0., length - .0035])
    view = vision.flange_from_camera[:2, 3] - nominal[:2]
    distance = np.linalg.norm(view)
    toward_camera = view / distance
    side = np.array([-toward_camera[1], toward_camera[0]])

    # The cylinder's visible sides are tangents to rays from the optical center.
    sections = np.linspace(.012, .035, 21)
    directions = [toward_camera * radius / distance + sign * side * np.sqrt(1. - (radius / distance)**2)
                  for sign in (-1, 1)]
    profile = np.repeat(directions, len(sections), axis=0)
    sides = np.column_stack([radius * profile, np.tile(sections, 2) - length + .0035])
    angles = np.arctan2(toward_camera[1], toward_camera[0]) + np.linspace(-1.22, 1.22, 27)
    arc = radius * np.column_stack([np.cos(angles), np.sin(angles), np.zeros(len(angles))])
    points = np.vstack([sides, arc])
    interior = np.vstack([sides * [ .8, .8, 1.], arc - [0., 0., .001]])

    steps = np.arange(-.002, .0021, .00015)
    dx, dy = np.meshgrid(steps, steps)
    delta = np.column_stack([dx.ravel(), dy.ravel(), np.zeros(dx.size)])
    centers = nominal + delta

    def project(contour):
        xyz = (centers[:, None] + contour).reshape(-1, 3)
        return vision.project(xyz, np.eye(4)).reshape(len(centers), -1, 2)

    uv = project(points)
    normals = uv - project(interior)
    normals /= np.maximum(1.e-6, np.linalg.norm(normals, axis=2, keepdims=True))

    def sample(distance_px):
        pixels = (uv + distance_px * normals).astype(np.float32)
        return cv2.remap(bgr, pixels[:, :, 0], pixels[:, :, 1], cv2.INTER_LINEAR).astype(np.float32)

    inner = sample(-1.8)
    gray = (np.ptp(inner, axis=2) < 8. + .15 * inner.mean(2)) & (inner.mean(2) > 25.)
    contrast = np.linalg.norm(sample(-.8) - sample(.8), axis=2)
    scores = np.minimum(contrast, 70.) * gray
    groups = np.split(scores, [len(sections), 2 * len(sections)], axis=1)
    strength = np.stack([np.median(group, axis=1) for group in groups], axis=1)
    best = int(np.argmax(strength.mean(1) - 120. * np.linalg.norm(delta, axis=1)))
    supported = bool(np.all(strength[best] > 20.) and
                     np.all((delta[best, :2] > steps[0]) & (delta[best, :2] < steps[-1])))
    return (centers[best] if supported else nominal), dict(
        observed=supported, edge_strength_bgr=strength[best].tolist(),
        fitted_offset_mm=(1000. * delta[best, :2]).tolist())
