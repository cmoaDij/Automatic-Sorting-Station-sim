"""Coordinates of the visible divider and shell faces around one addressed opening."""

import numpy as np
from pxr import UsdGeom
from station_geometry import apply


def inner_bounds(planes):
    """Return the face nearest the opening on each signed side of both axes."""
    return (
        np.array([negative[-1] for negative, _ in planes]),
        np.array([positive[0] for _, positive in planes]),
    )


def box_local_bounds(stage, box, cell, width, pitch):
    cache = UsdGeom.XformCache()
    box_frame = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(box))).T
    return inner_bounds(slot_faces(stage, box, cell, box_frame[:3, :2], width, pitch))


def slot_faces(stage, box, cell, axes, width, pitch):
    basis = np.column_stack((axes, np.cross(axes[:, 0], axes[:, 1])))
    planes = [[set(), set()], [set(), set()]]
    cache = UsdGeom.XformCache()
    for suffix in ("/Shell/Surface", "/Dividers/CADGrid/Surface"):
        path = box + suffix
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
        xyz = (
            apply(
                np.asarray(cache.GetLocalToWorldTransform(mesh.GetPrim())).T,
                np.asarray(mesh.GetPointsAttr().Get()),
            )
            - cell
        ) @ basis
        vertices = xyz[np.asarray(mesh.GetFaceVertexIndicesAttr().Get())]
        starts = np.r_[0, np.cumsum(mesh.GetFaceVertexCountsAttr().Get())[:-1]]
        lo = np.minimum.reduceat(vertices, starts, axis=0)
        hi = np.maximum.reduceat(vertices, starts, axis=0)
        for dim in (0, 1):
            mid = (lo[:, dim] + hi[:, dim]) / 2
            select = (
                (hi[:, dim] - lo[:, dim] < 1e-7)
                & (lo[:, 2] < -0.0005)
                & (hi[:, 2] > -width)
                & (lo[:, 1 - dim] < width * 0.35)
                & (hi[:, 1 - dim] > -width * 0.35)
                & (abs(mid) < pitch)
            )
            for side, sign in enumerate((-1, 1)):
                planes[dim][side].update(np.round(mid[select & (mid * sign > 0)], 7))
    if not all(side for dim in planes for side in dim):
        raise ValueError(
            f"Missing CAD wall coordinates around the addressed opening in {box}"
        )
    return [[np.array(sorted(side)) for side in dim] for dim in planes]
