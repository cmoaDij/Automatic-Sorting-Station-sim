"""Compose a V2 optical revision over the photographed side-lamp station."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

V2 = Path(__file__).resolve().parents[1] / "versions/v2"
PARENT = V2 / "side_lamp"
HEAD = "/World/Lighting/SideLamp/Head"


def socket_look(folder):
    """Shade the modeled blind socket without editing its faces or collision material."""
    previous = Usd.Stage.Open(str(V2 / "scan12_1_body12/vial.usdc"))
    mesh = UsdGeom.Mesh.Get(previous, "/Vial/Cap")
    counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
    vertices = np.array(mesh.GetFaceVertexIndicesAttr().Get())
    faces = np.split(vertices, np.cumsum(counts)[:-1])
    # The turned surface ends at the floor. Adjacent faces are its six-lobed wall.
    floor = set(faces[-1])
    inside = [i for i, face in enumerate(faces) if not floor.isdisjoint(face)]
    stage = Usd.Stage.CreateNew(str(folder / "vial_appearance.usda"))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Vial").GetPrim())
    cap = stage.OverridePrim("/Vial/Cap")
    mat = UsdShade.Material.Define(stage, "/Vial/Materials/SocketInterior")
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Preview"))
    shader.CreateIdAttr("UsdPreviewSurface")
    red = UsdShade.Shader.Get(previous, "/Vial/Materials/Cap/Preview").GetInput("diffuseColor").Get()
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(red * 0.18)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.50)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    subset = UsdShade.MaterialBindingAPI(cap).CreateMaterialBindSubset("SocketInterior", inside)
    binding = UsdShade.MaterialBindingAPI.Apply(subset.GetPrim())
    binding.Bind(mat)
    # Keep the per-vial physics target even when resolving a subset by material purpose.
    binding.GetDirectBindingRel("physics").SetTargets(["/Vial/Materials/Cap"])
    stage.GetRootLayer().Save()


def lighting(folder):
    stage = Usd.Stage.CreateNew(str(folder / "lighting.usda"))
    rig = stage.OverridePrim("/World/Lighting")
    rig.SetCustomDataByKey("stationLightProfile", "cap_lighting")
    for name, power in (
        ("Ambient", 650.0),
        ("Key", 520.0),
        ("WorkbenchFill", 540.0),
        ("SideLamp/Head/Emitter", 26000.0),
        ("SideLamp/Head/RackBounce", 15000.0),
    ):
        prim = stage.OverridePrim("/World/Lighting/" + name)
        prim.CreateAttribute("inputs:intensity", Sdf.ValueTypeNames.Float).Set(power)
    for name, specular in (("Emitter", 0.25), ("RackBounce", 0.0)):
        stage.GetPrimAtPath(HEAD + "/" + name).CreateAttribute(
            "inputs:specular", Sdf.ValueTypeNames.Float
        ).Set(specular)
    stage.GetRootLayer().Save()


def build(folder):
    folder.mkdir(parents=True, exist_ok=False)
    socket_look(folder)
    lighting(folder)
    for layout in ("open", "placement", "transport", "transport-fill"):
        dest = folder / layout
        dest.mkdir()
        base = PARENT / layout / "automatic_sorting_station.usda"
        stage = Usd.Stage.CreateNew(str(dest / base.name))
        stage.GetRootLayer().subLayerPaths = ["../lighting.usda", os.path.relpath(base, dest)]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        for vial in stage.GetPrimAtPath("/World/Tubes").GetChildren():
            if vial.HasAPI(UsdPhysics.RigidBodyAPI):
                vial.GetReferences().AddReference("../vial_appearance.usda")
        if layout in ("open", "placement"):
            # Return light to the open cells at the box mouth, below the caps.
            # The transport scenes have closed lids and keep their exterior fill.
            cache = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
            floor = stage.GetPrimAtPath("/World/Workstation/Rack_A/SlotFloor")
            floor_z = cache.ComputeWorldBound(floor).ComputeAlignedRange().GetMax()[2]
            world = Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.23, -0.052, floor_z + 0.039))
            head = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(HEAD))
            bounce = UsdLux.RectLight.Get(stage, HEAD + "/RackBounce")
            bounce.GetPrim().GetAttribute("xformOp:transform").Set(world * head.GetInverse())
            bounce.CreateWidthAttr(0.345)
            bounce.CreateHeightAttr(0.15)
            evidence_path = base.with_name("v4_scene_evidence.json")
            evidence = json.loads(evidence_path.read_text())
            provenance = evidence.get("teacher_geometry_provenance", {})
            for key in ("source_layer", "source_evidence"):
                if key in provenance:
                    provenance[key] = os.path.relpath((base.parent / provenance[key]).resolve(), dest)
            (dest / evidence_path.name).write_text(json.dumps(evidence, indent=2) + "\n")
        stage.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output.resolve())
