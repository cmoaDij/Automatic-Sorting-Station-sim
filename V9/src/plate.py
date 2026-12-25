"""Neutral two-object 3MF. No machine-specific slicing or printer connection."""

import json
from math import cos, sin, radians

import lib3mf
import numpy as np
import trimesh

from common import ROOT, sha


def plate():
    folder = ROOT / "parts" / "hard"
    folder_out = ROOT / "work"
    folder_out.mkdir(exist_ok=True)
    path = folder_out / "V9_J1_J2.3mf"
    lib = lib3mf.get_wrapper()
    model = lib.CreateModel()
    model.SetUnit(lib3mf.ModelUnit.MilliMeter)
    original = {}
    for j, sign in [(1, -1), (2, 1)]:
        name = f"V9_J{j}"
        mesh = trimesh.load_mesh(folder / f"{name}.stl")
        # Same orientation as the previous two V8 C2 bodies, recentered after the extension.
        c, s = cos(radians(86)), sin(radians(86))
        matrix = np.array([[c, sign * s, 0.0], [sign * s, -c, 0.0], [0.0, 0.0, -1.0]])
        assert abs(np.linalg.det(matrix) - 1) < 1e-12
        points = mesh.vertices @ matrix
        origin = (points.max(0) + points.min(0)) / 2
        origin[2] = points[:, 2].min()
        points = points - origin + [128.0, 128.0 - sign * 26.0, 0.0]
        assert points.min() >= 0 and points.max() < 256
        vertices = [lib3mf.Position(tuple(x)) for x in points]
        faces = [lib3mf.Triangle(tuple(t)) for t in mesh.faces]
        obj = model.AddMeshObject()
        obj.SetName(name)
        obj.SetGeometry(vertices, faces)
        assert obj.IsValid() and obj.IsManifoldAndOriented()
        model.AddBuildItem(obj, lib.GetIdentityTransform())
        original[name] = mesh
    writer = model.QueryWriter("3mf")
    writer.WriteToFile(str(path))
    back = lib.CreateModel()
    reader = back.QueryReader("3mf")
    reader.SetStrictModeActive(True)
    reader.ReadFromFile(str(path))
    assert reader.GetWarningCount() == 0
    assert back.GetUnit() == lib3mf.ModelUnit.MilliMeter
    assert back.GetBuildItems().Count() == 2
    items = back.GetMeshObjects()
    assert items.Count() == 2
    stats = {}
    while items.MoveNext():
        part = items.GetCurrentMeshObject()
        name = part.GetName()
        assert part.IsValid() and part.IsManifoldAndOriented()
        vertices = [p.Coordinates[:] for p in part.GetVertices()]
        faces = [p.Indices[:] for p in part.GetTriangleIndices()]
        mesh = trimesh.Trimesh(vertices, faces, process=False)
        assert mesh.is_volume and mesh.body_count == 1 and mesh.bounds[0][2] == 0.0
        assert abs(mesh.volume - original[name].volume) < 0.05
        assert len(mesh.faces) == len(original[name].faces)
        stats[name] = dict(
            triangles=len(mesh.faces),
            bounds_mm=mesh.bounds.tolist(),
            volume_mm3=float(mesh.volume),
            body_count=int(mesh.body_count),
        )
    gap = stats["V9_J1"]["bounds_mm"][0][1] - stats["V9_J2"]["bounds_mm"][1][1]
    assert gap > 0
    report = dict(
        sha256=sha(path),
        strict=True,
        warnings=0,
        objects=stats,
        gap_mm=gap,
        units="mm",
        sliced=False,
    )
    (ROOT / "work/plate.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8", newline="\n"
    )
    print(report)


if __name__ == "__main__":
    plate()
