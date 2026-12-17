"""Export the stand in mm and check reimported CAD against the V1 camera."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh

from mount import (BASE_XYZ, BOTTOM, COLORS, CROSS_BOLTS, LOWER, M6_PATTERN, PARTS,
                   SEAT, TRIPOD, UPPER, box, camera, cyl, hardware, in_camera, printed)

Z_OFFSET = dict(Base=0., Post=LOWER[0], Head=UPPER[0])


def no_overlap(a, b, label):
    volume = a.intersect(b).Volume()
    assert volume < .00001, (label, volume)


def check_access(parts):
    # Tighten the flange first. The column rises between the four tool paths.
    for x, y in M6_PATTERN:
        no_overlap(parts["Base"], cyl(16, 170, (x, y, 10)).val(), ("base", x, y))
    for z in CROSS_BOLTS:
        for side in (-1, 1):
            path = cyl(16, 90, (side*15, 0, z), (side, 0, 0)).val()
            for name in (*PARTS, "D415", "tripod"):
                no_overlap(parts[name], path, ("cross bolt", name, z, side))
    # The camera enters normal to the seat with the cable unplugged.
    sweep = in_camera(box(20.05, 99, 90, (10.025, 0, BOTTOM+45)))
    no_overlap(parts["Head"], sweep.val(), "case insertion")
    for diameter, length in ((26, 32), (12, 150)):
        path = in_camera(cyl(diameter, length, (TRIPOD, 0, BOTTOM-SEAT-length))).val()
        no_overlap(parts["Head"], path, "detached head driver")
    return {"M6_vertical_mm": [16, 170], "M5_either_side_mm": [16, 90],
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
        dz = Z_OFFSET[name]
        part = solids[name].translate((0, 0, -dz))
        step, stl = out/(name+".step"), out/(name+".stl")
        part.exportStep(str(step))
        read = cq.importers.importStep(str(step)).val()
        assert read.isValid() and len(read.Solids()) == 1, name
        assert abs(read.Volume()-part.Volume()) < .001, name
        solids[name] = read.translate((0, 0, dz))
        read.exportStl(str(stl), tolerance=.015, angularTolerance=.08, relative=False)
        mesh = trimesh.load_mesh(stl)
        assert mesh.is_volume and mesh.body_count == 1, name
        results[name] = dict(size_mm=mesh.extents.round(3).tolist(), valid_step=True,
                             watertight=bool(mesh.is_watertight), assembly_z_mm=dz)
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
                   projection_mm=dict(M6=8.4, M5_past_nut=3., tripod=10-SEAT))
    (out/"validation.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("camera_json", type=Path)
    args = parser.parse_args()
    build(args.output, json.loads(args.camera_json.read_text())["camera"])
