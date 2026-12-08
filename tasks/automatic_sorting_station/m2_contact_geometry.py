"""Retain the CAD gripping surfaces when PhysX cooks millimetre-scale meshes."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from m2_build_pads import matrix
from m2_layout import GEOMETRY, ROOT
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull


def convex_sectors(points, count):
    """Intersect the original convex cap envelope with radial half-spaces."""
    hull = ConvexHull(points)
    faces = hull.simplices
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    vertices = points[hull.vertices]
    axis = np.array([[0, 0, vertices[:, 2].min()], [0, 0, vertices[:, 2].max()]])
    for index in range(count):
        start, end = np.array([index, index + 1]) * (2 * np.pi / count)
        normals = np.array(
            [[-np.sin(start), np.cos(start), 0], [np.sin(end), -np.cos(end), 0]]
        )
        candidates = [vertices, axis]
        for normal in normals:
            da, db = a @ normal, b @ normal
            crossing = da * db < 0
            fraction = da[crossing] / (da[crossing] - db[crossing])
            candidates.append(
                a[crossing] + fraction[:, None] * (b[crossing] - a[crossing])
            )
        clipped = np.concatenate(candidates)
        clipped = np.unique(
            clipped[(clipped @ normals.T >= -1e-10).all(1)].round(8), axis=0
        )
        yield clipped[ConvexHull(clipped).vertices]


def write_hull(stage, path, points, source):
    hull = ConvexHull(points)
    triangles = hull.simplices.copy()
    a, b, c = points[triangles].transpose(1, 0, 2)
    reverse = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    triangles[reverse] = triangles[reverse, ::-1]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points.tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
    mesh.CreateFaceVertexIndicesAttr(triangles.ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateVisibilityAttr("invisible")
    mesh.AddScaleOp().Set(Gf.Vec3f(0.001))
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    prim.AddAppliedSchema("PhysxCollisionAPI")
    for name in ("physxCollision:contactOffset", "physxCollision:restOffset"):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(
            source.GetAttribute(name).Get()
        )
    prim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
    prim.CreateAttribute(
        "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int
    ).Set(255)
    prim.CreateAttribute(
        "physxConvexHullCollision:minThickness", Sdf.ValueTypeNames.Float
    ).Set(0)


def write_cap(path, source):
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/VialContact").GetPrim())
    parent = stage.OverridePrim("/VialContact/Cap")
    parent.CreateAttribute(
        "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, custom=False
    ).Set(False)
    source_points_mm = (
        np.array(UsdGeom.Mesh(source).GetPointsAttr().Get(), dtype=float) * 1000
    )
    for index, points in enumerate(convex_sectors(source_points_mm, 12)):
        write_hull(stage, f"/VialContact/Cap/Hull_{index:02d}", points, source)
    stage.GetRootLayer().Save()


def configure_tool(source, stage):
    robot = ROOT + "/Robot"
    flange = matrix(source, robot + "/flange_link/SDKFlange")
    finger_paths = [f"{robot}/gripper_link{number}" for number in (1, 2)]
    tip_depths = []
    for path in finger_paths:
        prim = source.GetPrimAtPath(path + "/FingerCAD/Surface")
        tf = np.linalg.inv(flange) @ matrix(source, prim.GetPath())
        vertices = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
        tip_depths.append((vertices @ tf[:3, :3].T + tf[:3, 3])[:, 2].max() - 0.0005)
    tcp = json.loads(GEOMETRY.read_text())["geometry"]["robot"]["tcp_offset_m"]
    correction = flange[:3, 2] * (tcp - max(tip_depths))
    for path in finger_paths:
        cad = source.GetPrimAtPath(path + "/FingerCAD")
        (op,) = UsdGeom.Xformable(cad).GetOrderedXformOps()
        local = np.asarray(op.Get()).T.copy()
        local[:3, 3] += np.linalg.solve(matrix(source, path)[:3, :3], correction)
        stage.OverridePrim(cad.GetPath()).CreateAttribute(
            op.GetOpName(), op.GetAttr().GetTypeName(), custom=False
        ).Set(Gf.Matrix4d(*local.T.ravel().tolist()))

    # The linear drive setting is an effective simulation limit. The input
    # record retains the independent 1.5 Nm Piper-X motor setting.
    master = stage.OverridePrim(robot + "/joints/gripper")
    master.CreateAttribute("station:sliderEffortLimitN", Sdf.ValueTypeNames.Double).Set(
        6.0
    )
    for n in (1, 2):
        stage.OverridePrim(f"{robot}/joints/gripper_joint{n}").CreateAttribute(
            "drive:linear:physics:maxForce", Sdf.ValueTypeNames.Float, custom=False
        ).Set(6.0)
    skin = stage.OverridePrim("/World/Materials/InnerNonSlip")
    skin.AddAppliedSchema("PhysxMaterialAPI")
    # The compliant contact is spatially restricted to the inward-facing skin.
    # The nominal dry friction coefficients and the metal backing are inherited.
    stiffness = 9000.0
    skin.CreateAttribute(
        "physxMaterial:compliantContactStiffness", Sdf.ValueTypeNames.Float
    ).Set(stiffness)
    skin.CreateAttribute(
        "physxMaterial:compliantContactDamping", Sdf.ValueTypeNames.Float
    ).Set(2 * np.sqrt(stiffness * 0.0035))


def build(base, directory):
    directory.mkdir(parents=True, exist_ok=False)
    source = Usd.Stage.Open(str(base.resolve()))
    write_cap(
        directory / "cap_geometry.usda",
        source.GetPrimAtPath("/World/Tubes/Rack_A_R01_C01/Cap"),
    )
    stage = Usd.Stage.CreateNew(str(directory / "contact_geometry.usda"))
    configure_tool(source, stage)
    for tube in source.GetPrimAtPath("/World/Tubes").GetChildren():
        stage.OverridePrim(tube.GetPath()).GetReferences().AddReference(
            "cap_geometry.usda", "/VialContact"
        )
    for n in (1, 2):
        cad = source.GetPrimAtPath(f"{ROOT}/Robot/gripper_link{n}/FingerCAD")
        for prim in cad.GetChildren():
            if prim.GetName().startswith("InnerPad_"):
                points = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get()) * 1000
                patch = stage.OverridePrim(prim.GetPath())
                patch.CreateAttribute(
                    "points", Sdf.ValueTypeNames.Point3fArray, custom=False
                ).Set(points.tolist())
                patch.CreateAttribute(
                    "extent", Sdf.ValueTypeNames.Float3Array, custom=False
                ).Set(
                    [
                        Gf.Vec3f(*points.min(0).tolist()),
                        Gf.Vec3f(*points.max(0).tolist()),
                    ]
                )
                UsdGeom.Xformable(patch).AddScaleOp(opSuffix="cookingUnits").Set(
                    Gf.Vec3f(0.001)
                )
    stage.GetRootLayer().Save()
    for layout in [base, *sorted(base.parent.glob("[xy]_*mm.usda"))]:
        entry = Usd.Stage.CreateNew(str(directory / layout.name))
        entry.GetRootLayer().subLayerPaths = [
            "contact_geometry.usda",
            os.path.relpath(layout, directory),
        ]
        entry.GetRootLayer().defaultPrim = "World"
        entry.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    build(args.base, args.directory)
