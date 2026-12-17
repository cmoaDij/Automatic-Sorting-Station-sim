"""Batch the same round profile and circumscribed shaft clipping as the M2 checks."""

import numpy as np


def profile_margin(base, axis, depth, bounds, sections):
    """Clip the two ends of every conical band to the floor and mouth planes."""
    h, radius = sections[..., 0], sections[..., 1]
    radial = np.sqrt(np.maximum(0.0, 1.0 - axis**2))
    z = base[:, 2, None, None] + h * axis[:, 2, None, None]
    rim = radius * radial[:, 2, None, None]
    begin = np.zeros(h.shape[:2])
    end = np.ones_like(begin)
    for distances in (z - rim, -depth[:, None, None] - z - rim):
        a, b = distances[..., 0], distances[..., 1]
        end[(a > 0) & (b > 0)] = -1
        enters = (a > 0) & (b <= 0)
        leaves = (a <= 0) & (b > 0)
        begin[enters] = np.maximum(begin[enters], a[enters] / (a - b)[enters])
        end[leaves] = np.minimum(end[leaves], a[leaves] / (a - b)[leaves])
    # Only sections overlapping the finite height of the slot constrain XY.
    lane, band = np.nonzero(end >= begin)
    margin = np.full(len(base), np.inf)
    if lane.size:
        t = np.stack((begin[lane, band], end[lane, band]), axis=1)
        sides = sections[lane, band]
        rings = sides[:, :1] + t[..., None] * (sides[:, 1:] - sides[:, :1])
        xy = base[lane, None, :2] + rings[..., :1] * axis[lane, None, :2]
        extent = rings[..., 1:] * radial[lane, None, :2]
        lo, hi = bounds[lane, 0, None], bounds[lane, 1, None]
        gaps = np.minimum(xy - extent - lo, hi - xy - extent)
        np.minimum.at(margin, lane, gaps.min(axis=(1, 2)))
    return margin


def prism_margin(base, rotation, depth, bounds, vertices, begin, end):
    """Include all inside vertices and all edges cut by either horizontal plane."""
    v = vertices @ rotation.swapaxes(-2, -1) + base[:, None]
    height = v[..., 2]
    bottom = -depth[:, None]
    inside = (height <= 0) & (height >= bottom)
    lo, hi = bounds[:, 0], bounds[:, 1]
    gaps = np.minimum(v[..., :2] - lo[:, None], hi[:, None] - v[..., :2])
    margin = np.where(inside, gaps.min(axis=2), np.inf).min(axis=1)
    for z in (bottom, np.zeros_like(bottom)):
        above = height > z
        lane, edge = np.nonzero(above[:, begin] != above[:, end])
        if lane.size:
            a = v[lane, begin[edge]]
            delta = v[lane, end[edge]] - a
            xy = a[:, :2] + (z[lane] - a[:, 2:]) * delta[:, :2] / delta[:, 2:]
            distance = np.minimum(xy - lo[lane], hi[lane] - xy)
            np.minimum.at(margin, lane, distance.min(axis=1))
    return margin


class Guides:
    """Per-vial CAD, plus two sets of measured local aperture bounds."""

    def __init__(self, judges):
        self.lanes = np.arange(len(judges))
        self.sections = np.stack([j.profile for j in judges])
        self.vertices = np.stack([j.prism.vertices for j in judges])
        # Every shaft has the same ordered rings in the registered GPU topology.
        self.begin, self.end = judges[0].prism.begin, judges[0].prism.end
        self.addresses = []
        for field in ("src", "dst"):
            labels = [getattr(j, field) for j in judges]
            rack = np.array([j.owner[a] for j, a in zip(judges, labels, strict=True)])
            local = np.array([j.local[a] for j, a in zip(judges, labels, strict=True)])
            bounds = np.array([j.bounds[a] for j, a in zip(judges, labels, strict=True)])
            depth = np.array([j.depth[a[0]] for j, a in zip(judges, labels, strict=True)])
            self.addresses.append((rack, local, bounds, depth))

    def measure(self, target, boxes, dest):
        rack, local, bounds, depth = self.addresses[dest]
        frame = boxes[self.lanes, rack]
        delta = target[:, :3, 3] - frame[:, :3, 3]
        base = (delta[:, None] @ frame[:, :3, :3])[:, 0] - local
        rot = frame[:, :3, :3].swapaxes(-2, -1) @ target[:, :3, :3]
        wall = profile_margin(base, rot[..., 2], depth, bounds, self.sections)
        prism = prism_margin(base, rot, depth, bounds, self.vertices, self.begin, self.end)
        return base, rot, np.minimum(wall, prism), prism
