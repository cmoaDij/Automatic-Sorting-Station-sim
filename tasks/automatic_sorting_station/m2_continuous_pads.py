"""Build a derivative station with a continuous collider on each inner jaw pad."""

import argparse
import os
from itertools import pairwise
from pathlib import Path

import numpy as np
import trimesh
from m2_build_pads import ROOT, matrix, pad_sections
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def triangulate_grid(grid):
    a, b, c, d = (
        grid[:-1, :-1].ravel(),
        grid[1:, :-1].ravel(),
        grid[1:, 1:].ravel(),
        grid[:-1, 1:].ravel(),
    )
    return np.column_stack((a, b, c)), np.column_stack((a, c, d))


def pad_mesh(band):
    """Join successive sampled sections into a closed shell with continuous faces."""
    sections = [band[0:1]]
    for start, end in pairwise(band):
        distance = end[0, 0, 2] - start[0, 0, 2]
        divisions = int(np.ceil(distance / 0.001))
        sections.append(np.linspace(start, end, divisions + 1)[1:])
    sampled = np.concatenate(sections, axis=0)
    indices = np.arange(sampled.size // 3).reshape(sampled.shape[:-1])
    faces = np.concatenate(
        [
            triangles
            for grid in (
                indices[:, 0, :],
                indices[:, 1, :],
                indices[0, :, :],
                indices[-1, :, :],
                indices[:, :, 0],
                indices[:, :, -1],
            )
            for triangles in triangulate_grid(grid)
        ]
    )
    mesh = trimesh.Trimesh(sampled.reshape(-1, 3), faces, process=False)
    mesh.fix_normals()
    if not mesh.is_volume:
        raise ValueError("The pad sections do not form a closed outward-facing volume")
    return mesh


def pad_layer(source, stage):
    flange = matrix(source, ROOT + "/flange_link/SDKFlange")
    material = UsdShade.Material.Get(stage, "/World/Materials/InnerNonSlip")
    for number, side in ((1, -1), (2, 1)):
        cad = f"{ROOT}/gripper_link{number}/FingerCAD"
        surface = UsdGeom.Mesh.Get(source, cad + "/Surface")
        transform = np.linalg.solve(flange, matrix(source, str(surface.GetPath())))
        vertices = np.asarray(surface.GetPointsAttr().Get()) @ transform[:3, :3].T
        vertices += transform[:3, 3]
        backing = trimesh.Trimesh(
            vertices,
            np.asarray(surface.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
        )
        bands = pad_sections(backing, side, samples=17)
        # Each inner arc has metal under it. The center slot is a cutout
        # through the finger, so the pad surface must follow both open sides.
        pad = trimesh.util.concatenate([pad_mesh(bands[:, half]) for half in range(2)])
        pad.apply_transform(np.linalg.solve(matrix(source, cad), flange))
        # Cook in millimeters and scale back to the authored world units.
        points = pad.vertices * 1000
        for old in source.GetPrimAtPath(cad).GetChildren():
            if old.GetName().startswith("InnerPad_"):
                stage.OverridePrim(old.GetPath()).SetActive(False)
        mesh = UsdGeom.Mesh.Define(stage, cad + "/InnerPad_Continuous")
        mesh.CreatePointsAttr(points.tolist())
        mesh.CreateExtentAttr((pad.bounds * 1000).tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(pad.faces))
        mesh.CreateFaceVertexIndicesAttr(pad.faces.ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDisplayColorAttr([Gf.Vec3f(0.038, 0.038, 0.038)])
        mesh.AddScaleOp(opSuffix="cookingUnits").Set(Gf.Vec3f(0.001))
        prim = mesh.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("sdf")
        prim.AddAppliedSchema("PhysxSDFMeshCollisionAPI")
        prim.CreateAttribute(
            "physxSDFMeshCollision:sdfResolution", Sdf.ValueTypeNames.Int
        ).Set(512)
        # Keep high-resolution distances through the pad thickness, including
        # the expected elastic indentation and the contact detection distance.
        prim.CreateAttribute(
            "physxSDFMeshCollision:sdfNarrowBandThickness", Sdf.ValueTypeNames.Float
        ).Set(0.05)
        prim.AddAppliedSchema("PhysxCollisionAPI")
        for name in ("physxCollision:contactOffset", "physxCollision:restOffset"):
            value = surface.GetPrim().GetAttribute(name).Get()
            prim.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(value)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, materialPurpose="physics"
        )


def build(base, directory):
    """Overlay only the pad colliders on the original five station layouts."""
    source = Usd.Stage.Open(str(base.resolve()))
    directory.mkdir(parents=True, exist_ok=False)
    overlay = Sdf.Layer.CreateNew(str(directory / "continuous_pads.usda"))
    for layout in (base, *sorted(base.parent.glob("[xy]_*mm.usda"))):
        root = Sdf.Layer.CreateNew(str(directory / layout.name))
        root.subLayerPaths = [
            Path(overlay.identifier).name,
            os.path.relpath(layout, directory),
        ]
        root.defaultPrim = "World"
        if layout == base:
            stage = Usd.Stage.Open(root)
            stage.SetEditTarget(overlay)
            pad_layer(source, stage)
            overlay.Save()
        root.Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    build(args.base, args.directory)
