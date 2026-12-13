"""Clip the live GPU shaft prism to the height of the M2 guide."""

import numpy as np


class ShaftPrism:
    """Two ordered polygon rings expressed in the vial frame, in metres."""

    def __init__(self, vertices):
        self.vertices = vertices
        rings = np.arange(len(vertices)).reshape(2, -1)
        self.begin = np.r_[rings.ravel(), rings[0]]
        self.end = np.r_[np.roll(rings, -1, axis=1).ravel(), rings[1]]

    @classmethod
    def from_stage(cls, stage, vial_path):
        from pxr import UsdGeom

        mesh = stage.GetPrimAtPath(vial_path + "/GpuShaft")
        points = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
        tf = np.asarray(UsdGeom.Xformable(mesh).GetLocalTransformation())
        return cls(points @ tf[:3, :3] + tf[3, :3])

    @classmethod
    def from_cooked(cls, shape):
        """Read the two unordered rings returned by the native PhysX cooking API."""
        points = np.asarray(shape["vertices"], dtype=float)
        heights = np.unique(points[:, 2])
        if len(heights) != 2:
            raise ValueError("The cooked shaft does not have two planar ends")
        rings = []
        for z in heights:
            ring = points[points[:, 2] == z]
            rings.append(ring[np.argsort(np.arctan2(ring[:, 1], ring[:, 0]))])
        if not np.array_equal(rings[0][:, :2], rings[1][:, :2]):
            raise ValueError("The cooked shaft is not a prism")
        local = np.asarray(shape["local"])
        return cls(np.vstack(rings) @ local[:3, :3].T + local[:3, 3])

    def margin(self, base, rotation, depth, bounds):
        """Signed distance to the nearest CAD wall for the immersed part of the prism."""
        v = self.vertices @ rotation.T + base
        height = v[:, 2]
        if height.min() > 0 or height.max() < -depth:
            return None
        # Plane cuts add vertices on both the longitudinal edges and the end rings.
        pieces = [v[(height <= 0) & (height >= -depth), :2]]
        for z in (-depth, 0):
            above = height > z
            crossing = above[self.begin] != above[self.end]
            if crossing.any():
                a = v[self.begin[crossing]]
                delta = v[self.end[crossing]] - a
                pieces.append(a[:, :2] + (z - a[:, 2:]) * delta[:, :2] / delta[:, 2:])
        xy = np.vstack(pieces)
        lo, hi = bounds
        return float(np.minimum(xy - lo, hi - xy).min())


def clipped_profile_margin(base, rotation, depth, bounds, sections, sides=512):
    """Bound the immersed round profile including a partially submerged rim.

    Circumscribe each conical band with aligned regular polygons. At each
    axial position their inradius equals the authored radius. Clipping this
    outer solid to the guide height gives a conservative clearance even when
    the nearest side of a tilted ring is still above the mouth.
    """
    theta = np.arange(sides) * (2 * np.pi / sides)
    polygon = np.column_stack((np.cos(theta), np.sin(theta))) / np.cos(np.pi / sides)
    margins = []
    for band in sections:
        rings = np.empty((2, sides, 3))
        rings[:, :, :2] = band[:, 1, None, None] * polygon
        rings[:, :, 2] = band[:, 0, None]
        envelope = ShaftPrism(rings.reshape(-1, 3))
        margin = envelope.margin(base, rotation, depth, bounds)
        if margin is not None:
            margins.append(margin)
    return min(margins, default=None)
