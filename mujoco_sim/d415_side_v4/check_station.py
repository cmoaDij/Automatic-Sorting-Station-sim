"""Check plate registration and replay V4 joint samples with the split stand CAD in memory."""
import argparse
import json
from pathlib import Path
import tarfile
from xml.etree import ElementTree as ET

import cadquery as cq
import mujoco as mj
import numpy as np

from build import PLACEMENT
from mount import BASE_XYZ, CROSS_BOLTS, M6_PATTERN, PARTS


def fmt(xyz):
    return " ".join(str(x/1000) for x in xyz)


def model(root, cad):
    sim = root/"m2_d415_side_v1/Simulation"
    with tarfile.open(sim/"D415_runtime.tar.gz") as archive:
        assets = {Path(m.name).name: archive.extractfile(m).read() for m in archive
                  if m.isfile() and "/models/m2_registered/" in m.name}
    xml = assets.pop("station.xml")
    assert xml == (sim/"station_d415.xml").read_bytes()
    tree = ET.fromstring(xml)
    world = tree.find("worldbody")
    # The archived trajectories use 199 active vials. Keep the original camera,
    # housing, plug and first bend. Replace only the obsolete stand envelopes.
    world.remove(world.find("body[@name='vial_199']"))
    for g in world.findall("geom"):
        name = g.get("name", "")
        if name.startswith("D415_") and name not in ("D415_Housing", "D415_Plug", "D415_Bend"):
            world.remove(g)
    plate = world.find("geom[@name='ArmSidePlate']")
    raw = assets[plate.get("mesh")+".msh"]
    nv = np.frombuffer(raw, "<i4", 1)[0]
    verts = np.frombuffer(raw, "<f4", 3*nv, 16).reshape(-1, 3).astype(float)
    verts = 1000*(verts + np.fromstring(plate.get("pos"), sep=" "))
    base = cq.importers.importStep(str(cad/"Base.step")).val()
    holes = [f.Center().toTuple()[:2] for f in base.Faces()
             if f.geomType() == "CYLINDER" and abs(f._geomAdaptor().Radius()-3.3) < 1e-6]
    assert len(holes) == 4
    pattern = []
    for x, y in holes:
        center = np.array(BASE_XYZ) + (x, y, 0)
        r = np.linalg.norm(verts[:, :2]-center[:2], axis=1)
        ring = verts[(abs(r-3) < .0001) & (abs(verts[:, 2]-center[2]) < .0001)]
        assert len(ring) == 24
        np.testing.assert_allclose(ring.mean(axis=0), center, atol=.0001, rtol=0)
        pattern.append(center.round(3).tolist())

    for name in PARTS:
        mesh = "D415_"+name
        assets[mesh+".stl"] = (cad/(name+".stl")).read_bytes()
        ET.SubElement(tree.find("asset"), "mesh", name=mesh, file=mesh+".stl",
                      scale=".001 .001 .001", inertia="shell")
        transform = PLACEMENT[name].wrapped.Transformation()
        q = transform.GetRotation()
        ET.SubElement(world, "geom", name=mesh, mesh=mesh, type="mesh",
                      pos=fmt(np.array(BASE_XYZ)+transform.TranslationPart().Coord()),
                      quat=" ".join(map(str, [q.W(), q.X(), q.Y(), q.Z()])))
    for i, (x, y) in enumerate(M6_PATTERN):
        ET.SubElement(world, "geom", name=f"D415_flange{i}", type="cylinder", size=".006 .0038",
                      pos=fmt(np.array(BASE_XYZ)+(x, y, 13.8)))
    for i, z in enumerate(CROSS_BOLTS):
        ET.SubElement(world, "geom", name=f"D415_cross{i}", type="box", size=".015 .005 .005",
                      pos=fmt(np.array(BASE_XYZ)+(-1, 0, z)))
    ref = json.loads((sim/"camera.json").read_text())["camera"]
    up = np.array(ref["up"])
    tripod = ref["face_center"] + 10.18*np.array(ref["forward"]) - 19.5*up
    ET.SubElement(world, "geom", name="D415_tripod", type="cylinder", size=".01 .003",
                  zaxis=" ".join(map(str, up)), pos=fmt(tripod))
    tree.find("compiler").set("discardvisual", "true")
    m = mj.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"), assets)
    return m, sorted(pattern), ref


def check(root, cad):
    m, centers, cam = model(root, cad)
    d = mj.MjData(m)
    fixed = np.array([i for i in range(m.ngeom) if m.geom(i).name.startswith("D415_")])
    robot = np.array([i for i in range(m.ngeom) if m.geom(i).name.startswith("Robot")
                      and m.geom_contype[i]])
    cid = m.cam("SideD415").id
    near = np.full(len(fixed), 1.)
    paths = [root/"m2_stock_center_v4"/run for run in ("forward", "rear")]
    paths += [root/"m2_d415_side_v1/Simulation/checks"/run for run in ("AB2", "AJ9", "BB2", "BJ9")]
    counts = {}
    for path in paths:
        q = np.load(path/"states.npz")["qpos"]
        counts[path.name] = len(q)
        for sample in q:
            d.qpos[:] = sample
            mj.mj_fwdKinematics(m, d)
            dist = np.linalg.norm(d.geom_xpos[fixed, None]-d.geom_xpos[robot], axis=-1)
            lower = dist - m.geom_rbound[fixed, None] - m.geom_rbound[robot]
            for i, j in np.argwhere(lower < near[:, None]):
                gap = mj.mj_geomDistance(m, d, fixed[i], robot[j], near[i], None)
                near[i] = min(near[i], gap)
    assert np.all(near > 0)
    mj.mj_camlight(m, d)
    np.testing.assert_allclose(1000*d.cam_xpos[cid], cam["eye"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(d.cam_xmat[cid].reshape(3, 3), cam["R"], atol=1e-8, rtol=0)
    result = dict(mujoco=mj.__version__, source="V4 recorded poses, convex CAD hulls and hardware envelopes",
                  side_camera_matches=True, plate_holes_mm=centers, frames=counts,
                  min_gap_mm={m.geom(g).name: round(float(r*1000), 3) for g, r in zip(fixed, near)})
    (cad.parent/"station_check.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("cad", type=Path)
    args = parser.parse_args()
    check(args.outputs, args.cad)
