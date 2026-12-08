"""Build the December handheld-scan vial and episode-2 lighting as a V2 derivative."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

CONFIG = Path(__file__).resolve().parents[1]
SOURCE = CONFIG.parents[2] / "RealScene/20261205完善/TubesSortingSim-scenes-2026-12-05"
PREVIOUS = CONFIG / "versions/v2"
DIAMETER = .0121  # Caliper measurement of the widest section including the cap.
BODY_RADIUS = .0120 / 2.  # Operator-measured diameter of the straight shaft below the cap.
HEIGHT = .0436
CROWN_RADIUS = .00486
RIM_RADIUS = .00450


def set_mesh(mesh, points, faces):
    points = np.asarray(points, dtype=np.float32)
    mesh.CreatePointsAttr(points.tolist())
    mesh.CreateExtentAttr([tuple(points.min(axis=0).tolist()), tuple(points.max(axis=0).tolist())])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")


def turned_surface(stage, name, rings):
    # Each ring is a (height, radius) pair. A radial array describes flutes or the socket.
    angles = np.arange(144) * (2. * np.pi / 144)
    n = len(angles)
    points = []
    for z, radius in rings:
        points.extend(zip(radius * np.cos(angles), radius * np.sin(angles), np.full(n, z)))
    faces = [list(reversed(range(n)))]
    for level in range(len(rings) - 1):
        for i in range(n):
            a, b = level * n + i, level * n + (i + 1) % n
            faces.append((a, b, b + n, a + n))
    faces.append(list(range(len(points) - n, len(points))))
    mesh = UsdGeom.Mesh.Define(stage, "/Vial/" + name)
    mesh.SetXformOpOrder([])
    set_mesh(mesh, points, faces)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    return mesh


def build_vial(out):
    base = SOURCE / "assets/baseline/cad_revision_06/automatic_sorting_station.usdz"
    stage = Usd.Stage.CreateNew(str(out / "vial.usdc"))
    vial = UsdGeom.Xform.Define(stage, "/Vial").GetPrim()
    vial.GetReferences().AddReference(os.path.relpath(base, out) + "[vial.usdc]", "/Vial")
    stage.SetDefaultPrim(vial)
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    vial.CreateAttribute("vial:bodyRadiusM", Sdf.ValueTypeNames.Double).Set(BODY_RADIUS)
    vial.CreateAttribute("vial:maxDiameterM", Sdf.ValueTypeNames.Double).Set(DIAMETER)
    vial.CreateAttribute("vial:heightM", Sdf.ValueTypeNames.Double).Set(HEIGHT)
    # Side silhouettes at 4.8, 5.5 and 6.4 s supply the height and taper profile.
    # Use an analytic cylinder for the contact surface. At this scale the cooked
    # convex mesh loses more radius between facets than the available slot clearance.
    lower, upper = .0061, .03045
    body = UsdGeom.Cylinder.Define(stage, "/Vial/Body")
    body.SetXformOpOrder([])
    body.AddTranslateOp(opSuffix="shaftCenter").Set(Gf.Vec3d(0., 0., (upper + lower) / 2.))
    body.CreateHeightAttr(upper - lower)
    body.CreateRadiusAttr(BODY_RADIUS)
    half = Gf.Vec3f(BODY_RADIUS, BODY_RADIUS, (upper - lower) / 2.)
    body.CreateExtentAttr([-half, half])
    foot_mesh = turned_surface(stage, "Foot", [(0., .00463), (.00045, .00503), (.0022, .00529),
                                               (lower, BODY_RADIUS)])
    neck = turned_surface(stage, "Neck", [(upper, BODY_RADIUS), (.0311, .00555)])
    body_material = UsdShade.Material.Get(stage, "/Vial/Materials/VialBody")
    for part in (foot_mesh, neck):
        prim = part.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        for name in ("physxCollision:contactOffset", "physxCollision:restOffset"):
            attr = body.GetPrim().GetAttribute(name)
            prim.CreateAttribute(name, attr.GetTypeName()).Set(attr.Get())
        binding = UsdShade.MaterialBindingAPI.Apply(prim)
        binding.Bind(body_material)
        binding.Bind(body_material, materialPurpose="physics")
    shell = UsdShade.Shader.Get(stage, "/Vial/Materials/VialBody/Preview")
    shell.GetInput("diffuseColor").Set(Gf.Vec3f(.10, .112, .12))
    shell.GetInput("metallic").Set(.45)
    shell.GetInput("roughness").Set(.215)
    foot = UsdShade.Material.Define(stage, "/Vial/Materials/DarkFoot")
    shader = UsdShade.Shader.Define(stage, foot.GetPath().AppendChild("Preview"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.021,.024,.027))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.29)
    foot.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    # Only the visible lower faces receive a different optical material.
    subset = UsdShade.MaterialBindingAPI(foot_mesh).CreateMaterialBindSubset("Foot", list(range(1 + 144 * 2)))
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(foot)

    angles = np.arange(144) * (2. * np.pi / 144)
    rib = .00022 * (.5 - .5 * np.cos(36 * angles))
    radius = DIAMETER / 2.
    socket = .00204 + .00043 * np.cos(6 * angles)
    turned_surface(stage, "Cap", [(.0305, .00556), (.03085, radius-.00012), (.0315, radius),
                                  (.0320, radius-rib), (.0384, radius-.00027-rib),
                                  (.0392, CROWN_RADIUS+.00015-rib), (.04295, CROWN_RADIUS-rib),
                                  (HEIGHT, RIM_RADIUS), (HEIGHT, socket), (HEIGHT-.00095, socket*.91)])
    stage.GetPrimAtPath("/Vial/Rim").SetActive(False)
    cap = UsdShade.Shader.Get(stage, "/Vial/Materials/Cap/Preview")
    cap.GetInput("diffuseColor").Set(Gf.Vec3f(.61, .016, .011))
    cap.GetInput("roughness").Set(.36)
    stage.GetRootLayer().Save()


def wrap_label(mesh):
    # The station authors a distinct UV atlas rectangle on every vial.
    # Bend the existing print around the shaft and keep its payload and physical width.
    uv = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
    corners = np.array(uv.Get())
    old = np.array(mesh.GetPointsAttr().Get())
    half = .5 * np.ptp(old[:, 1])
    radius = BODY_RADIUS + .000035
    count = 12
    t = np.linspace(0., 1., count + 1)
    theta = (2*t - 1) * half / radius
    points, coords = [], []
    for z, left, right in [(old[:,2].min(), corners[0], corners[1]),
                           (old[:,2].max(), corners[3], corners[2])]:
        points.extend(zip(radius*np.cos(theta), radius*np.sin(theta), np.full(len(t), z)))
        coords.extend((1-t[:,None])*left + t[:,None]*right)
    faces = [(i,i+1,i+count+2,i+count+1) for i in range(count)]
    set_mesh(mesh, points, faces)
    uv.SetInterpolation("vertex")
    uv.Set([Gf.Vec2f(*row) for row in coords])


def build_light(out):
    stage = Usd.Stage.CreateNew(str(out / "episode2_lighting.usda"))
    rig = UsdGeom.Scope.Define(stage, "/World/Lighting").GetPrim()
    rig.SetCustomDataByKey("stationLightProfile", "episode2")
    fill = UsdLux.DiskLight.Define(stage, "/World/Lighting/Episode2TaskLight")
    fill.CreateRadiusAttr(.035)
    fill.CreateIntensityAttr(3000.)
    UsdLux.DomeLight.Define(stage, "/World/Lighting/Ambient").CreateIntensityAttr(640.)
    fill.AddTranslateOp().Set(Gf.Vec3d(.320, -.035, .955))
    stage.OverridePrim("/World/Materials/Divider")
    insert = UsdShade.Material.Define(stage, "/World/Materials/Episode2Divider")
    insert.GetPrim().GetReferences().AddInternalReference("/World/Materials/Divider")
    divider = UsdShade.Shader.Define(stage, insert.GetPath().AppendChild("Preview"))
    divider.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.87,.90,.94))
    divider.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.43)
    # The thin milky walls scatter light across the insert. Alpha blending here
    # hides the red caps behind the grid in RTX. Model the observed diffuse fill
    # in rack coordinates while ordinary scene lights illuminate opaque objects.
    uv = UsdShade.Shader.Define(stage, insert.GetPath().AppendChild("GridUV"))
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, insert.GetPath().AppendChild("TransmittedLight"))
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./insert_diffusion.png")
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(6., 6., 6., 1.))
    tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(.42, .445, .47, 0.))
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    divider.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    distance = np.clip((np.linspace(0., 1., 128) - .40) / .41, 0., 1.)
    left_fill = 1. - distance**2 * (3. - 2.*distance)
    Image.fromarray(np.tile(np.rint(255*left_fill).astype(np.uint8), (4, 1))).save(out / "insert_diffusion.png")
    stage.GetRootLayer().Save()


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    build_vial(out)
    build_light(out)
    for layout in ("open", "placement", "transport", "transport-fill"):
        folder = out / layout
        folder.mkdir()
        base = (SOURCE / "01-vial-placement" if layout == "placement" else PREVIOUS / layout)
        base_scene = base / "automatic_sorting_station.usda"
        stage = Usd.Stage.CreateNew(str(folder / base_scene.name))
        stage.GetRootLayer().subLayerPaths = ["../episode2_lighting.usda", os.path.relpath(base_scene, folder)]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        yellow = "MovableYellowBox" if layout.startswith("transport") else "Rack_B"
        grid = stage.GetPrimAtPath(f"/World/Workstation/{yellow}/Dividers/CADGrid/Surface")
        if not grid:
            raise ValueError(f"Missing yellow divider surface in {layout}.")
        points = np.asarray(UsdGeom.Mesh(grid).GetPointsAttr().Get())
        world_from_grid = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(grid)).T
        x = points @ world_from_grid[0,:3] + world_from_grid[0,3]
        u = (x - x.min()) / np.ptp(x)
        uv = UsdGeom.PrimvarsAPI(grid).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
        uv.Set([Gf.Vec2f(float(v), .5) for v in u])
        UsdShade.MaterialBindingAPI.Apply(grid).Bind(UsdShade.Material.Get(stage, "/World/Materials/Episode2Divider"))
        if layout == "placement":
            lamp = stage.GetAttributeAtPath("/World/Lighting/Episode2TaskLight.xformOp:translate")
            lamp.Set(lamp.Get() - Gf.Vec3d(0., 0., .060))
        for vial in stage.GetPrimAtPath("/World/Tubes").GetChildren():
            if not vial.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            vial.GetReferences().SetReferences([Sdf.Reference("../vial.usdc")])
            wrap_label(UsdGeom.Mesh(vial.GetChild("QRCode")))
        if layout in ("placement", "open"):
            evidence = json.loads((base / "v4_scene_evidence.json").read_text())
            rack = evidence["geometry"]["rack"]
            rack["tube_top_m"] = evidence["slot_floor_rack_z_m"] + HEIGHT
            rack["vial_rim_radius_m"] = RIM_RADIUS
            evidence["vial_profile"] = {"height_m": HEIGHT, "max_diameter_m": DIAMETER, "body_radius_m": BODY_RADIUS}
            for k in ("source_evidence","source_layer"):
                provenance = evidence.get("teacher_geometry_provenance", {})
                if k in provenance:
                    provenance[k] = os.path.relpath((base / provenance[k]).resolve(), folder)
            (folder/"v4_scene_evidence.json").write_text(json.dumps(evidence, indent=2)+"\n")
        stage.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output.resolve())
