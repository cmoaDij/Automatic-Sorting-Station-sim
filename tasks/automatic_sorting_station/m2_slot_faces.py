"""Coordinates of the visible divider and shell faces around one addressed opening."""

import itertools

import numpy as np
from pxr import UsdGeom
from station_geometry import apply


def vial_profile(stage, vial):
    """Axial section endpoints (height, outer radius) in metres from the vial base."""
    cache = UsdGeom.XformCache()
    inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(vial)).T)
    pieces = []
    for part in ("Foot", "Body", "Neck", "Cap"):
        prim = vial.GetChild(part)
        tf = inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        if part == "Body":
            cylinder = UsdGeom.Cylinder(prim)
            half = cylinder.GetHeightAttr().Get() / 2
            rings = [(tf[2, 3] + z, cylinder.GetRadiusAttr().Get()) for z in (-half, half)]
        else:
            pts = apply(tf, np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get()))
            # The cap's recessed socket is internal to its exterior rings.
            if part == "Cap":
                pts = pts.reshape(10, -1, 3)[:8].reshape(-1, 3)
            heights = np.round(pts[:, 2], 7)
            radii = np.linalg.norm(pts[:, :2], axis=1)
            rings = [(h, radii[heights == h].max()) for h in np.unique(heights)]
        pieces.extend(itertools.pairwise(rings))
    return np.asarray(pieces)


def first_shaft_height(profile, shaft_radius_m):
    """Distance from the foot origin to the first ring at shaft radius, in metres."""
    rings = profile.reshape(-1, 2)
    return float(rings[np.isclose(rings[:, 1], shaft_radius_m), 0].min())


def immersed_margin(base, axis, depth, bounds, sections):
    """Conservative wall clearance of the part of the round profile inside the guide.

    Clip each conical band to axial stations whose rim intersects the guide's
    height interval. Including the full rim at either clipped end bounds its
    transverse extent even for a tilted vial.
    """
    h, radius = sections[:, :, 0], sections[:, :, 1]
    radial = np.sqrt(np.maximum(0.0, 1.0 - axis ** 2))
    z = base[2] + h * axis[2]
    begin = np.zeros(len(h))
    end = np.ones(len(h))
    for distances in (z - radius * radial[2], -depth - z - radius * radial[2]):
        a, b = distances.T
        end[(a > 0) & (b > 0)] = -1
        enters = (a > 0) & (b <= 0)
        leaves = (a <= 0) & (b > 0)
        begin[enters] = np.maximum(begin[enters], a[enters] / (a - b)[enters])
        end[leaves] = np.minimum(end[leaves], a[leaves] / (a - b)[leaves])
    active = end >= begin
    if not active.any():
        return None
    t = np.stack((begin[active], end[active]), axis=1)
    height = h[active, :1] + t * np.diff(h[active], axis=1)
    r = radius[active, :1] + t * np.diff(radius[active], axis=1)
    xy = base[:2] + height[..., None] * axis[:2]
    extent = r[..., None] * radial[:2]
    lo, hi = bounds
    return float(min((xy - extent - lo).min(), (hi - xy - extent).min()))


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


def rack_footprints(stage, paths):
    """Local planar bounds of both physical racks, including outer shells."""
    cache = UsdGeom.BBoxCache(0, ["default"])
    boxes = []
    for path in paths:
        bounds = cache.ComputeUntransformedBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        boxes.append([bounds.GetMin()[:2], bounds.GetMax()[:2]])
    return np.array(boxes)


def lateral_separation(base, axis, profile, boxes, footprints):
    """Lower bound on vial-to-rack XY separation in each moving rack frame.

    The vial is enclosed by its complete axis segment swept by the largest
    radius. A positive separating distance excludes every guide and floor
    of that rack, even when the scanner route dips below the divider plane.
    """
    from scipy.spatial.transform import Rotation

    inverse = Rotation.from_quat(boxes[:, 3:]).inv()
    start = inverse.apply(base - boxes[:, :3])[:, :2]
    end = start + inverse.apply(axis)[:, :2] * profile[..., 0].max()
    radius = profile[..., 1].max()
    return np.maximum(
        footprints[:, 0] - np.maximum(start, end),
        np.minimum(start, end) - footprints[:, 1],
    ).max(axis=1) - radius
