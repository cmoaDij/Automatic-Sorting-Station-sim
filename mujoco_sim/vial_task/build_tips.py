"""Derive the two working tips from the finger and pad meshes in the M2 export."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from mj_station.station import flange, jaw, routes
from .model import SCENE, SLIM_BEND_DEG, SLIM_HALF_WIDTH_MM, model_for
from .slim import ENTRY_M


def numbers(values):
    return " ".join(f"{v:.11g}" for v in np.ravel(values))


def clip_above(points, faces, height):
    """Trim the original visual CAD on the common attachment plane."""
    verts = {}
    triangles = []
    for tri in faces:
        ring = []
        for a, b in zip(points[tri], points[np.roll(tri, -1)]):
            if a[2] >= height:
                ring.append(a)
            if (a[2] >= height) != (b[2] >= height):
                ring.append(a + (b - a) * ((height - a[2]) / (b[2] - a[2])))
        indices = [verts.setdefault(tuple(p.round(6)), len(verts)) for p in ring]
        for k in range(2, len(indices)):
            t = (indices[0], indices[k - 1], indices[k])
            if len(set(t)) == 3:
                triangles.append(t)
    return np.array(list(verts)), np.array(triangles)


def build():
    """Return a derivative asset without changing the registered XML."""
    half_width, degree = SLIM_HALF_WIDTH_MM, SLIM_BEND_DEG
    original = ET.parse(SCENE / "station.xml")
    m, _ = model_for("dense", visual=True)
    d = mj.MjData(m)
    info = json.loads((SCENE / "station.json").read_text())
    f5 = routes()["AF5"]
    d.qpos[:8] = [*f5["grasp_joints"], *jaw(ENTRY_M)]
    mj.mj_forward(m, d)
    pose = flange(d)
    origin = pose[:3, 3] + pose[:3, :3] @ info["pinch_in_flange_m"]
    axes = pose[:3, :3] @ np.diag([1., -1., -1.])
    # Roll the new insert around the slide axis through the nominal pinch point.
    rot = Rotation.from_euler("x", degree, degrees=True).as_matrix()
    turn = pose[:3, :3] @ rot @ pose[:3, :3].T
    spin = axes.T @ turn @ axes
    doc = ET.Element("tips", bias_deg=str(degree), half_width_mm=str(half_width),
                     source=sha256((SCENE / "station.xml").read_bytes()).hexdigest())
    assets = ET.SubElement(doc, "asset")
    for finger in (1, 2):
        side = 1 if finger == 1 else -1
        name = f"Robot_gripper_link{finger}"
        source = original.find(f".//body[@name='{name}']")
        dst = ET.SubElement(doc, "body", name=name)
        prefix = name + "_FingerCAD_"
        elems = {e.get("name")[len(prefix):]: e for e in source.findall("geom")}
        body = d.body(name)

        offset = body.xmat.reshape(3, 3).T
        about = offset @ (origin-body.xpos)
        twist = offset @ turn @ offset.T

        def roll_pad(geom):
            xyz = np.fromstring(geom.get("pos"), sep=" ")
            quat = np.fromstring(geom.get("quat"), sep=" ")
            r = Rotation.from_quat(quat, scalar_first=True).as_matrix()
            geom.set("pos", numbers(about + twist @ (xyz-about)))
            geom.set("quat", numbers(Rotation.from_matrix(twist @ r).as_quat(scalar_first=True)))

        def world_vertices(suffix):
            g = m.geom(prefix + suffix)
            mesh = m.mesh(g.dataid[0])
            first = mesh.vertadr[0]
            pts = m.mesh_vert[first:first+mesh.vertnum[0]]
            v = d.geom(g.id)
            return 1000 * (v.xpos + pts @ v.xmat.reshape(3, 3).T - origin) @ axes

        def add(label, points, faces=None):
            key = f"slim_{finger}_{label}"
            local = (points @ axes.T * .001 + origin - body.xpos) @ body.xmat.reshape(3, 3)
            attrs = dict(name=key, vertex=numbers(local))
            if faces is not None:
                attrs.update(face=numbers(faces), inertia="shell")
                template = elems["Surface"]
            else:
                template = elems["Surface_0"]
            ET.SubElement(assets, "mesh", **attrs)
            attrs = {k: v for k, v in template.attrib.items() if k not in ("name", "pos", "quat", "mesh")}
            if faces is None:
                attrs.update(group="0", rgba=elems["Surface"].get("rgba"))
            ET.SubElement(dst, "geom", name=prefix + "Slim_" + label, mesh=key, **attrs)

        # Keep the upper mount and its two original collision hulls.
        mid = m.geom(prefix + "Surface").dataid[0]
        first = m.mesh_faceadr[mid]
        v, tri = clip_above(world_vertices("Surface"), m.mesh_face[first:first+m.mesh_facenum[mid]], 25.5)
        add("mount", v, tri)
        dst.extend([elems["Surface_9"], elems["Surface_10"]])
        upper = world_vertices("Surface_9")
        joint = upper[np.abs(upper[:, 2] - 25.5) < .001]
        if len(joint) < 3:
            raise ValueError("Missing attachment face on the source mesh")
        pads = {s: world_vertices(s) for s in elems if s.startswith("InnerPad")}
        # Keep the two load-bearing segments of each tine, with the original
        # 0.85 mm compliant layer, contact frames, friction and force response.
        shoulder = []
        for bank, sy in enumerate((-1, 1)):
            segments = sorted((s for s in pads if sy * pads[s][:, 1].mean() > 0),
                              key=lambda s: side * pads[s][:, 0].mean())[:2]
            sign = np.array([side, sy, 1.])
            for j, s in enumerate(segments):
                roll_pad(elems[s])
                dst.append(elems[s])
                points = pads[s]*sign
                # At each level the two outer radial vertices are the back
                # face of the stock pad. Build a matching rigid rib behind it.
                levels = points.reshape(4, 4, 3)
                rib = []
                for level in levels:
                    face = level[np.argsort(np.linalg.norm(level[:, :2], axis=1))[-2:]]
                    a, b = face[np.argsort(face[:, 0])]
                    z = (a[2]+b[2])/2
                    h = half_width
                    corner = [h-.20, h, z]
                    edge = [[a[0], h, z], corner] if j == 0 else [corner, [h, h-.20, z], [h, b[1], z]]
                    ring = np.array([a, b, *edge])
                    rib.extend(ring)
                    if z > 16:
                        ring = ring.copy()
                        ring[:, 2] = 19.
                        rib.extend(ring)
                        shoulder.extend(ring*sign)
                # The rounded cap end of the pad projects 0.15 mm above
                # the end chamfer of the original rigid finger.
                rib = np.array(rib)
                end = rib[rib[:, 2] < -.30].copy()
                end[:, 2] = -.50
                add(f"rib_{bank}_{j}", (np.vstack([rib, end])*sign) @ spin.T)
        add("bridge", np.vstack([joint, np.array(shoulder) @ spin.T]))
    return ET.tostring(doc, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New XML file for inspection")
    args = parser.parse_args()
    blob = build()
    with args.output.open("xb") as f:
        f.write(blob)
    print(sha256(blob).hexdigest(), args.output)
