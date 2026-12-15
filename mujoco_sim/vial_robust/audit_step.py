"""Read the supplied M2 STEP using its adjacent cad_work environment and helpers."""
import argparse
from contextlib import chdir
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from shapely import Point, get_parts, unary_union
from shapely.affinity import translate


def audit(bundle):
    sys.path.insert(0, str(bundle / "cad_work"))
    with chdir(bundle / "cad_work"):
        import inspect_step as cad
    from source import STATION, ROOT, arr

    validation = json.loads((bundle / "CAD/validation.json").read_text())
    for name, digest in validation["source_sha256"].items():
        if sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    path, tree = cad.output()["all"]
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != next(row["sha256"] for row in validation["files"] if row["name"] == path.name):
        raise ValueError(path)
    assembly, solids, _ = cad.load_xde(path, tree)
    cad.verify(assembly, path.name, 10)
    out = dict(source_sha256=validation["source_sha256"], step_sha256=digest, jaws=[])
    sections = {}
    for side in "12":
        finger = solids["finger" + side]
        pads = [solids["pad" + side + i] for i in "12"]
        separation = BRepExtrema_DistShapeShape(finger, solids["palm3"])
        if not separation.IsDone():
            raise ValueError("Could not measure guide distance")
        # Equal density and matched mass isolate the inertial effect of shape.
        props = GProp_GProps()
        for part in [finger, *pads]:
            part_props = GProp_GProps()
            BRepGProp.VolumeProperties_s(part, part_props)
            props.Add(part_props)
        matrix = props.MatrixOfInertia()
        I = np.array([[matrix.Value(i, j) for i in (1, 2, 3)] for j in (1, 2, 3)])
        inertial = STATION.find(f".//body[@name='Robot_gripper_link{side}']/inertial")
        mass = float(inertial.get("mass"))
        principal = np.linalg.eigvalsh(I) * mass * 1e-6 / props.Mass()
        metal = cad.section(finger)
        liners = unary_union([cad.section(pad) for pad in pads])
        sections[side] = (metal, liners)
        out["jaws"].append(dict(side=side, guide_gap_mm=separation.Value(),
            closest_points_mm=[p.Coord() for p in (separation.PointOnShape1(1), separation.PointOnShape2(1))],
            bores=cad.cylinders(finger), rigid_volume_mm3=cad.volume(finger),
            pad_volume_mm3=[cad.volume(p) for p in pads], model_mass_g=mass*1000,
            matched_density_g_cm3=mass*1e6/props.Mass(), uniform_com_mm=props.CentreOfMass().Coord(),
            uniform_principal_kg_m2=principal.tolist(),
            model_principal_kg_m2=sorted(arr(inertial.get("diaginertia"))),
            prong_section_mm2=[p.area for p in get_parts(metal)],
            pad_section_mm2=[p.area for p in get_parts(liners)],
            prong_bounds_mm=[p.bounds for p in get_parts(metal)]))
    out["working_plane_z_mm"] = 2
    out["sections"] = []
    for slide in (8.4, 7.0):
        metal, liners = (unary_union([translate(pair[k], xoff=sign*(slide-8.4)/2)
                                      for pair, sign in zip(sections.values(), [1, -1])]) for k in (0, 1))
        lo, hi = np.array(unary_union([metal, liners]).bounds).reshape(2, 2)
        out["sections"].append(dict(unloaded_slide_mm=slide, envelope_mm=(hi-lo).tolist(),
            closest_pad_radius_mm=liners.distance(Point(0, 0)),
            closest_rigid_radius_mm=metal.distance(Point(0, 0))))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit_result = audit(args.bundle.resolve())
    with args.output.open("x") as f:
        json.dump(audit_result, f, indent=2)
    print(audit_result["sections"])
