"""Export the stand in mm and check reimported CAD against the V1 camera."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh

from mount import (BASE_XYZ, BOTTOM, COLORS, CROSS_BOLTS, HALF, HEAD_SEAT, LOWER,
                   M6_PATTERN, NUT_AF, NUT_SEAT, O, PARTS, SEAT, TOP, TRIPOD, UPPER,
                   X, Y, Z, box, camera, cyl, hardware, hex_prism, in_camera, printed)

# The post prints flat with its continuous -X face on the bed. Place the
# length at 45 degrees to minimize its square footprint. Both the assembly
# and the MuJoCo replay use these transforms from print to installed axes.
PLACEMENT = {
    "Base": cq.Location(),
    "Post": (cq.Location((-HALF, 0, (LOWER[0]+TOP-.4)/2))
             * cq.Location(O, Y, 90) * cq.Location(O, Z, -45)),
    "Head": cq.Location((0, 0, UPPER[0])),
}


def no_overlap(a, b, label):
    volume = a.intersect(b).Volume()
    assert volume < .00001, (label, volume)


def check_joints(parts):
    # Measure the bearing planes and the four matching hole axes from STEP.
    for name, start, end, heights in (("Base", 0, HEAD_SEAT, CROSS_BOLTS[:2]),
                                      ("Post", NUT_SEAT, 0, CROSS_BOLTS),
                                      ("Head", 0, HEAD_SEAT, CROSS_BOLTS[2:])):
        # Use exact bore rims. STL tessellation can pad a cached bounding box.
        bores = []
        for face in parts[name].Faces():
            if face.geomType() == "CYLINDER" and abs(face._geomAdaptor().Radius()-2.75) < 1e-6:
                x = [v.X for v in face.Vertices()]
                bores.append((min(x), max(x), face.Center().y, face.Center().z))
        np.testing.assert_allclose(sorted(bores, key=lambda b: b[3]),
                                   [(start, end, 0, z) for z in heights], atol=1e-6, rtol=0)
    lengths = []
    for i, z in enumerate(CROSS_BOLTS, 1):
        bolt = parts[f"M5x25_{i}"].BoundingBox()
        nut = parts[f"M5_locknut_{i}"].BoundingBox()
        washer = parts[f"M5_washer_{i}"].BoundingBox()
        np.testing.assert_allclose([washer.xmin, nut.xmax, washer.xmax-bolt.xmin],
                                   [HEAD_SEAT, NUT_SEAT, 25], atol=1e-6)
        lengths.append(nut.xmin-bolt.xmin)
        # Both parts admit the washer and screw from +X, and the hex nut
        # from -X. The nut needs no space for a socket inside the post.
        entry = cyl(12, 90, (HEAD_SEAT, 0, z), X).val()
        slot = hex_prism(NUT_AF, 35, NUT_SEAT-35, z).val()
        for name in (*PARTS, "D415", "tripod"):
            no_overlap(parts[name], entry, ("screw insertion", name, z))
            no_overlap(parts[name], slot, ("nut insertion", name, z))
    np.testing.assert_allclose(lengths, [2]*len(CROSS_BOLTS), atol=1e-6)
    return dict(M5_count=len(lengths), M5_grip_mm=HEAD_SEAT-NUT_SEAT,
                M5_past_nut_mm=np.round(lengths, 4).tolist(), M5_access="clear from +X")


def check_access(parts):
    for x, y in M6_PATTERN:
        no_overlap(parts["Base"], cyl(16, 320, (x, y, 10)).val(), ("base", x, y))
    # The camera enters normal to the seat with the cable unplugged.
    sweep = in_camera(box(20.05, 99, 90, (10.025, 0, BOTTOM+45)))
    no_overlap(parts["Head"], sweep.val(), "case insertion")
    for diameter, length in ((26, 32), (12, 150)):
        path = in_camera(cyl(diameter, length, (TRIPOD, 0, BOTTOM-SEAT-length))).val()
        no_overlap(parts["Head"], path, "detached head driver")
    return {"M6_vertical_mm": [16, 320], "M5_head_side_mm": [12, 90],
            "detached_tripod_head_mm": [26, 32], "detached_tripod_driver_mm": [12, 150]}


def check_pose(parts, target):
    # Get the physical seat axis from the STEP hole and the forward axis
    # from the two 9 x 10 back pads. Both must determine the original pose.
    faces = parts["Head"].Faces()
    hole, = [f for f in faces if f.geomType() == "CYLINDER"
             and abs(f._geomAdaptor().Radius()-3.5) < 1e-6]
    axis = np.array(hole._geomAdaptor().Axis().Direction().Coord())
    up = axis * np.sign(axis[2])
    pads = [f for f in faces if f.geomType() == "PLANE" and abs(f.Area()-90) < 1e-5
            and f.Center().z > 330]
    assert len(pads) == 2
    front = np.array(pads[0].normalAt().toTuple())
    np.testing.assert_allclose(front, pads[1].normalAt().toTuple(), atol=1e-8)
    left = np.cross(up, front)
    back = np.array(hole.Center().toTuple()) + BASE_XYZ + (SEAT/2-BOTTOM)*up - TRIPOD*front
    eye = back + 20.05*front + 35*left
    orientation = np.stack([-left, up, -front], axis=1)
    np.testing.assert_allclose(orientation, target["R"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(eye, target["eye"], rtol=0, atol=1e-6)
    return dict(eye_mm=eye.tolist(), yaw_deg=np.degrees(np.arctan2(front[1], front[0])),
                pitch_down_deg=np.degrees(np.arcsin(-front[2])),
                eye_delta_mm=np.linalg.norm(eye-target["eye"]),
                matrix_max_error=np.max(abs(orientation-target["R"])))


def build(out, target):
    out.mkdir(parents=True, exist_ok=True)
    solids = {n: obj.val() for n, obj in (printed() | camera() | hardware()).items()}
    results = {}
    for name in PARTS:
        loc = PLACEMENT[name]
        part = solids[name].moved(loc.inverse)
        step, stl = out/(name+".step"), out/(name+".stl")
        part.exportStep(str(step))
        read = cq.importers.importStep(str(step)).val()
        assert read.isValid() and len(read.Solids()) == 1, name
        assert abs(read.Volume()-part.Volume()) < .001, name
        solids[name] = read.moved(loc)
        read.exportStl(str(stl), tolerance=.015, angularTolerance=.08, relative=False)
        mesh = trimesh.load_mesh(stl)
        assert mesh.is_volume and mesh.body_count == 1, name
        np.testing.assert_allclose(mesh.bounds[0, 2], 0, atol=1e-5)
        results[name] = dict(print_size_mm=mesh.extents.round(3).tolist(), valid_step=True,
                             watertight=bool(mesh.is_watertight),
                             installed_z_min_mm=round(min(v.Z for v in solids[name].Vertices()), 3))
    for a, b in combinations(solids, 2):
        no_overlap(solids[a], solids[b], (a, b))
    for title, selection in (("Mount_only", PARTS), ("D415_assembly", list(solids))):
        model = cq.Assembly(name=title)
        for name in selection:
            model.add(solids[name], name=name, color=cq.Color(*COLORS.get(name, COLORS["steel"])))
        file = out/(title+".step")
        model.export(str(file))
        read = cq.importers.importStep(str(file)).val()
        assert read.isValid() and len(read.Solids()) == len(selection), title
        results[title] = dict(valid_step=True, solid_count=len(selection))
    results.update(positive_volume_interferences=0, tool_diameter_and_length=check_access(solids),
                   pose_from_head_step=check_pose(solids, target),
                   joints=check_joints(solids), projection_mm=dict(M6=8.4, tripod=10-SEAT))
    (out/"validation.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("camera_json", type=Path)
    args = parser.parse_args()
    build(args.output, json.loads(args.camera_json.read_text())["camera"])
