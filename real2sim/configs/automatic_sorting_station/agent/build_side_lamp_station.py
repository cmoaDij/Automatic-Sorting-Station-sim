"""Compose the measured V2 scene with the photographed bench lamp and side table."""

import argparse
import json
import math
import os
from itertools import pairwise
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

VERSIONS = Path(__file__).resolve().parents[1] / "versions/v2"
SOURCE = VERSIONS / "scan12_1_body12"
PACKAGE = VERSIONS.parents[4] / "RealScene/20261205完善/TubesSortingSim-scenes-2026-12-05"
TABLE_SOURCE = PACKAGE / "assets/transport/white_table_layout.usda"
TABLE = "/World/Workstation/WhiteTransferTable"
LAMP = "/World/Lighting/SideLamp"


def material(stage, name, color, metallic, roughness, emission=None):
    mat = UsdShade.Material.Define(stage, "/World/Materials/" + name)
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Preview"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if emission:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def finish_shape(shape, mat, collide):
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
    if collide:
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())


def box(stage, path, center, dims, mat, collide=True):
    shape = UsdGeom.Cube.Define(stage, path)
    shape.CreateSizeAttr(1.0)
    shape.AddTranslateOp().Set(Gf.Vec3d(*center))
    shape.AddScaleOp().Set(Gf.Vec3f(*dims))
    finish_shape(shape, mat, collide)


def rod(stage, path, a, b, radius, mat, collide=True):
    a, b = Gf.Vec3d(*a), Gf.Vec3d(*b)
    rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), (b - a).GetNormalized())
    shape = UsdGeom.Cylinder.Define(stage, path)
    shape.CreateRadiusAttr(radius)
    shape.CreateHeightAttr((b - a).GetLength())
    shape.AddTranslateOp().Set((a + b) / 2)
    shape.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
    finish_shape(shape, mat, collide)


def tension_spring(stage, path, start, end, mat):
    axis = end - start
    normal = axis.GetNormalized().GetCross(Gf.Vec3d(0, 1, 0))
    points = []
    for i in range(241):
        t = i / 240.0
        phase = 2.0 * math.pi * 24 * t
        offset = math.cos(phase) * normal + Gf.Vec3d(0, math.sin(phase), 0)
        points.append(Gf.Vec3f(start + t * axis + 0.0038 * offset))
    wire = UsdGeom.BasisCurves.Define(stage, path)
    wire.CreateTypeAttr(UsdGeom.Tokens.linear)
    wire.CreateCurveVertexCountsAttr([len(points)])
    wire.CreatePointsAttr(points)
    wire.CreateWidthsAttr([0.0012])
    wire.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    finish_shape(wire, mat, False)


def build_light(out):
    stage = Usd.Stage.CreateNew(str(out / "bench_lighting.usda"))
    rig = UsdGeom.Scope.Define(stage, "/World/Lighting").GetPrim()
    rig.SetCustomDataByKey("stationLightProfile", "side_lamp")
    UsdLux.DomeLight.Define(stage, "/World/Lighting/Ambient").CreateIntensityAttr(1100.0)
    for name, value in (("Key", 620.0), ("WorkbenchFill", 740.0), ("Episode2TaskLight", 0.0)):
        stage.OverridePrim("/World/Lighting/" + name).CreateAttribute(
            "inputs:intensity", Sdf.ValueTypeNames.Float
        ).Set(value)
    # Reduce the previous wrist-specific optical fill. The long, directional area
    # source now provides the main change in exposure at both boxes.
    tex = UsdShade.Shader.Define(stage, "/World/Materials/Episode2Divider/TransmittedLight")
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.18, 0.18, 0.18, 1.0))
    tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.06, 0.065, 0.07, 0.0))
    black = material(stage, "LampBlackFinish", (0.031, 0.033, 0.037), 0.42, 0.37)
    joint = material(stage, "LampJointSteel", (0.22, 0.23, 0.24), 0.74, 0.32)
    white = material(stage, "LampDiffuser", (0.82, 0.84, 0.86), 0.03, 0.55, (2.8, 2.75, 2.65))
    UsdGeom.Xform.Define(stage, LAMP)
    # The real arm folds in the X/Z plane. Anchor the clamp at the existing
    # wooden worktop edge. The two photographs constrain the overall pose.
    y = 0.115
    box(stage, LAMP + "/ClampTop", (-0.052, y, 0.765), (0.051, 0.041, 0.010), black)
    box(stage, LAMP + "/ClampBack", (-0.075, y, 0.735), (0.008, 0.041, 0.067), black)
    box(stage, LAMP + "/ClampFoot", (-0.055, y, 0.705), (0.047, 0.038, 0.008), black)
    rod(stage, LAMP + "/ClampScrew", (-0.042, y, 0.695), (-0.042, y, 0.727), 0.005, joint)
    pivots = [(-0.067, 0.785), (-0.242, 1.075), (-0.150, 1.431)]
    for i, (x, z) in enumerate(pivots):
        rod(stage, LAMP + f"/Hinge{i}", (x, y - 0.022, z), (x, y + 0.022, z), 0.015, black)
        rod(stage, LAMP + f"/Pin{i}", (x, y - 0.024, z), (x, y + 0.024, z), 0.0055, joint, False)
    for i, ((x, z), (u, w)) in enumerate(pairwise(pivots)):
        for j, offset in enumerate((-0.008, 0.008)):
            rod(stage, LAMP + f"/Link{i}_{j}", (x + offset, y, z), (u + offset, y, w), 0.0055, black)
    for i, (x, z) in enumerate(((-0.240, 1.089), (-0.199, 1.235))):
        rod(stage, LAMP + f"/SpringPin{i}", (x, y - 0.02, z), (x, y + 0.02, z), 0.003, black, False)
    for i, offset in enumerate((-0.014, 0.014)):
        tension_spring(
            stage,
            LAMP + f"/TensionSpring{i}",
            Gf.Vec3d(-0.240, y + offset, 1.089),
            Gf.Vec3d(-0.199, y + offset, 1.235),
            joint,
        )
    rod(stage, LAMP + "/HeadSwivel", (-0.15, y, 1.431), (-0.097, y, 1.432), 0.008, joint)
    head = UsdGeom.Xform.Define(stage, LAMP + "/Head")
    center = Gf.Vec3d(0.122, y, 1.432)
    # Keep the long dimension parallel to the bench front while tilting the
    # emitter toward the space between the two boxes.
    head.AddTranslateOp().Set(center)
    head.AddRotateXOp().Set(-16.0)
    box(stage, LAMP + "/Head/Housing", (0, 0, 0), (0.438, 0.044, 0.017), black)
    box(stage, LAMP + "/Head/Diffuser", (0, -0.003, -0.0105), (0.416, 0.040, 0.005), white, False)
    beam = UsdLux.RectLight.Define(stage, LAMP + "/Head/Emitter")
    beam.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.0155))
    beam.CreateWidthAttr(0.416)
    beam.CreateHeightAttr(0.034)
    beam.CreateColorAttr(Gf.Vec3f(1.0, 0.988, 0.962))
    beam.CreateIntensityAttr(54000.0)
    # A broad virtual bounce approximates the light returned inside the deep,
    # milky grid in real-time RTX. Keep it aligned with the adjustable head.
    bounce = UsdLux.RectLight.Define(stage, LAMP + "/Head/RackBounce")
    head_world = UsdGeom.XformCache().GetLocalToWorldTransform(head.GetPrim())
    bounce_world = Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.159, -0.065, 1.05))
    bounce.MakeMatrixXform().Set(bounce_world * head_world.GetInverse())
    bounce.CreateWidthAttr(0.31)
    bounce.CreateHeightAttr(0.13)
    bounce.CreateColorAttr(Gf.Vec3f(1.0, 0.988, 0.962))
    bounce.CreateSpecularAttr(0.05)
    bounce.CreateIntensityAttr(36000.0)
    stage.GetRootLayer().Save()


def build_table(out):
    # Copy only the five furniture solids and their materials from the packaged
    # table. Its separate payloads and the transport robot belong to other tasks.
    source = Sdf.Layer.FindOrOpen(str(TABLE_SOURCE))
    stage = Usd.Stage.CreateNew(str(out / "side_table.usda"))
    root = UsdGeom.Xform.Define(stage, TABLE)
    original = Usd.Stage.Open(source)
    root.MakeMatrixXform().Set(UsdGeom.Xformable(original.GetPrimAtPath(TABLE)).GetLocalTransformation())
    stage.OverridePrim("/World/Materials")
    for path in [
        TABLE + "/" + name for name in ("Top", "BirchLeg_1", "BirchLeg_2", "BirchLeg_3", "BirchLeg_4")
    ] + ["/World/Materials/WhiteTableLaminate", "/World/Materials/WhiteTableBirch"]:
        if not Sdf.CopySpec(source, path, stage.GetRootLayer(), path):
            raise RuntimeError(f"Cannot copy table component {path}")
    stage.GetRootLayer().Save()


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    build_light(out)
    build_table(out)
    for layout in ("open", "placement", "transport", "transport-fill"):
        folder = out / layout
        folder.mkdir()
        base = SOURCE / layout / "automatic_sorting_station.usda"
        stage = Usd.Stage.CreateNew(str(folder / base.name))
        layers = ["../bench_lighting.usda", os.path.relpath(base, folder)]
        if layout in ("open", "placement"):
            layers.insert(1, "../side_table.usda")
            data = json.loads(base.with_name("v4_scene_evidence.json").read_text())
            provenance = data.get("teacher_geometry_provenance", {})
            for key in ("source_layer", "source_evidence"):
                if key in provenance:
                    provenance[key] = os.path.relpath((base.parent / provenance[key]).resolve(), folder)
            (folder / "v4_scene_evidence.json").write_text(json.dumps(data, indent=2) + "\n")
        stage.GetRootLayer().subLayerPaths = layers
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        stage.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output.resolve())
