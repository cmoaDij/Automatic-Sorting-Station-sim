"""Convert composed OpenUSD geometry to portable MuJoCo meshes, in metres."""

import hashlib
import shutil
from xml.etree.ElementTree import SubElement

import numpy as np
from pxr import UsdGeom
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def values(x):
    return " ".join(f"{v:.12g}" for v in np.ravel(x))


def pose(T):
    r = Rotation.from_matrix(T[:3, :3])
    return dict(pos=values(T[:3, 3]), quat=values(r.as_quat(scalar_first=True)))


def triangles(prim):
    mesh = UsdGeom.Mesh(prim)
    count = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    start = np.cumsum(count) - count
    faces = []
    for i in range(1, max(count) - 1):
        a = start[count > i + 1]
        faces.append(np.column_stack([a, a + i, a + i + 1]))
    corners = np.vstack(faces)
    return idx[corners], corners


def clipped(points, faces, axis, low, high):
    """Cut the triangle edges at both planes. Do not fill the fork with one hull."""
    inside = (points[:, axis] >= low) & (points[:, axis] <= high)
    pieces = [points[inside]]
    for plane in (low, high):
        a, b = points[faces.ravel()], points[np.roll(faces, 1, axis=1).ravel()]
        cross = (a[:, axis] - plane) * (b[:, axis] - plane) < 0
        d = b[cross] - a[cross]
        pieces.append(a[cross] + d * ((plane - a[cross, axis]) / d[:, axis])[:, None])
    return np.unique(np.vstack(pieces).round(10), axis=0)


def finger_hulls(points, faces):
    # The cutout separates the two prongs over the last 17.5 mm. Slice along
    # the transverse CAD coordinate so the concave backing follows each strip.
    tip = points[:, 2].max()
    for a, b in ((0, .0175), (.0175, .026), (.026, .038), (.038, .056)):
        band = clipped(points, faces, 2, tip - b, tip - a)
        if a:
            yield band
            continue
        mid = np.mean([band[:, 1].min(), band[:, 1].max()])
        for sign in [-1, 1]:
            half = band[(band[:, 1] - mid) * sign > 0]
            # Clip in the plane of the tip before taking a hull to retain the
            # original curved metal. The y cuts are through existing vertices.
            y = np.unique(half[:, 1].round(8))
            for lo, hi in zip(np.linspace(y.min(), y.max(), 5)[:-1],
                              np.linspace(y.min(), y.max(), 5)[1:]):
                p = clipped(points, faces, 1, lo, hi)
                p = p[p[:, 2] >= tip - b - 1e-8]
                if len(p) >= 4:
                    yield p


class Assets:
    def __init__(self, root, out, textures):
        self.node = SubElement(root, "asset")
        self.out = out
        self.known = set()
        self.textures = textures

    def material(self, name):
        if name not in self.known:
            self.known.add(name)
            shutil.copyfile(self.textures / (name + ".png"), self.out / (name + ".png"))
            SubElement(self.node, "texture", type="2d", name=name, file=name + ".png")
            SubElement(self.node, "material", name=name, texture=name, specular="0.08")
        return dict(material=name)

    def mesh(self, points, faces=None, uv=None):
        # Native binary MSH avoids serializing millions of CAD coordinates as XML.
        # MuJoCo computes a convex hull for contact even on a visual triangle mesh.
        if faces is None:
            hull = ConvexHull(points)
            points = points[hull.vertices]
            hull = ConvexHull(points)
            faces = hull.simplices.copy()
            a, b, c = points[faces].transpose(1, 0, 2)
            flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
            faces[flip] = faces[flip, ::-1]
        if uv is None:
            uv = []
        data = (np.array([len(points), 0, len(uv), len(faces)], "<i4").tobytes()
                + np.asarray(points, "<f4").tobytes() + np.asarray(uv, "<f4").tobytes()
                + np.asarray(faces, "<i4").tobytes())
        name = hashlib.sha256(data).hexdigest()[:20]
        if name not in self.known:
            self.known.add(name)
            (self.out / (name + ".msh")).write_bytes(data)
            SubElement(self.node, "mesh", name=name, file=name + ".msh", inertia="shell")
        return dict(type="mesh", mesh=name)

    def visual_mesh(self, prim, points, texture):
        faces, corners = triangles(prim)
        if not texture:
            return self.mesh(points, faces)
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if st:
            uv = np.array(st.ComputeFlattened())
            if st.GetInterpolation() == "faceVarying":
                points = points[faces.ravel()]
                uv = uv[corners.ravel()]
                faces = np.arange(len(points)).reshape(-1, 3)
        else:
            axes = np.argsort(np.ptp(points, axis=0))[-2:]
            xy = points[:, axes]
            uv = (xy - xy.min(0)) / np.ptp(xy, axis=0)
        return self.mesh(points, faces, uv) | self.material(texture)
