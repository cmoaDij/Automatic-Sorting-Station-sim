"""Compose the December V2 station and the metric SDGS field in a new USD layer."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from cooperative_scene import (
    CLOSED_LID_RISE_M,
    HINGE_DAMPING,
    PLASTIC_DENSITY_KG_M3,
    body,
    contact_skin,
    matrix,
    set_local,
    shell_collisions,
    transform_points,
    watertight_properties,
)
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from simulation.versions import SCENES
from white_table import material

ROOT = "/World/Workstation"
CONTACT_SKIN = (
    0.00009  # Predict contact across one integration step at the tested approach speed.
)
REST_SKIN = (
    0.000002  # Combined 4 um numerical separation inside a 47.5 um one-sided gap.
)
FLOOR_REST_SKIN = (
    0.000012  # Additional normal anticipation on the horizontal support only.
)
FOOT_REST_SKIN = 0.000005  # Foot and wall together leave the tested 7.5 um gap open.
PROFILE = {"hz": 3840, "position_iterations": 32, "velocity_iterations": 8}
# Fixed-ended strip prior: 192 E I / L^3, E=2 GPa, height=30 mm, wall=0.45 mm.
DIVIDER_K = 192 * 2e9 * 0.030 * 0.00045**3 / (12 * 0.012545**3)


def native(prim, name, kind, value):
    prim.CreateAttribute(name, kind, custom=False).Set(value)


def primitive_box(stage, path, low, high, coating):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1)
    cube.AddTranslateOp().Set(Gf.Vec3d(*((low + high) / 2)))
    cube.AddScaleOp().Set(Gf.Vec3f(*(high - low)))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(
        coating, materialPurpose="physics"
    )
    contact_skin(cube.GetPrim(), CONTACT_SKIN)
    cube.MakeInvisible()


def split_grid(stage, rack, grid_material):
    # Dynamic bodies cannot use the source triangle mesh. Preserve its exact CAD cuts.
    grid = rack + "/Dividers/CADGrid"
    mesh = UsdGeom.Mesh.Get(stage, grid + "/Surface")
    points = np.array(mesh.GetPointsAttr().Get(), dtype=float)
    mesh.GetPrim().RemoveAPI(UsdPhysics.MeshCollisionAPI)
    mesh.GetPrim().RemoveAPI(UsdPhysics.CollisionAPI)
    mesh.GetPrim().RemoveAppliedSchema("PhysxCollisionAPI")
    low, high = points.min(0), points.max(0)
    volume = 0.0
    for axis in (0, 1):
        cuts = np.unique(np.round(points[:, axis], 7))
        strips = list(zip(cuts[1:-1:2], cuts[2:-1:2]))
        if len(strips) != 9:
            raise ValueError(f"Expected nine internal divider strips, found {strips}")
        for i, (lo, hi) in enumerate(strips):
            a, b = low.copy(), high.copy()
            a[axis], b[axis] = lo, hi
            primitive_box(stage, f"{grid}/Wall_{axis}_{i}", a, b, grid_material)
            volume += np.prod(b - a)
    volume -= 81 * (cuts[2] - cuts[1]) ** 2 * (high[2] - low[2])
    return volume, transform_points(matrix(stage, grid), (high + low) / 2)


def moving_box(stage, src, rack, grid_material, green=False):
    UsdGeom.Xform.Define(stage, rack)
    frame = matrix(stage, src)
    if green:
        frame[:3, 3] += np.array([0.646 - 0.135, 0.357 + 0.05, 0.850 - 0.843])
    set_local(stage, rack, frame)
    for name in ("Shell", "SlotFloor", "Dividers", "Slots", "Lid"):
        copy = stage.OverridePrim(f"{rack}/{name}")
        copy.GetReferences().AddInternalReference(f"{src}/{name}")
        copy.SetActive(True)
    shell, lid = rack + "/Shell/Surface", rack + "/Lid"
    cover = lid + "/CAD/Surface"
    shell_volume, shell_center = watertight_properties(stage, shell)
    lid_volume, lid_center = watertight_properties(stage, cover)
    shell_frame = matrix(stage, shell)
    cover_frame = matrix(stage, cover)
    local_cover = np.linalg.inv(matrix(stage, lid)) @ cover_frame
    closed = shell_frame.copy()
    closed[2, 3] += CLOSED_LID_RISE_M
    open_from_closed = cover_frame @ np.linalg.inv(closed)
    # Recover the axis line from the open and closed CAD transforms. Its X origin is free.
    pivot = np.linalg.lstsq(
        np.eye(3) - open_from_closed[:3, :3], open_from_closed[:3, 3], rcond=1e-8
    )[0]
    pivot[0] = shell_frame[0, 3]
    if green:
        set_local(
            stage, lid, np.linalg.inv(frame) @ closed @ np.linalg.inv(local_cover)
        )
    grid_volume, grid_center = split_grid(stage, rack, grid_material)
    floor = rack + "/SlotFloor"
    floor_frame = matrix(stage, floor)
    floor_volume = (
        abs(np.linalg.det(floor_frame[:3, :3]))
        * UsdGeom.Cube.Get(stage, floor).GetSizeAttr().Get() ** 3
    )
    total = shell_volume + grid_volume + floor_volume
    center = (
        shell_volume * transform_points(shell_frame, shell_center)
        + grid_volume * grid_center
        + floor_volume * floor_frame[:3, 3]
    ) / total
    body(
        stage,
        rack,
        total * PLASTIC_DENSITY_KG_M3,
        transform_points(np.linalg.inv(frame), center),
    )
    # A rigid lid needs a sibling body. Copy its world pose before removing the nested instance.
    separate = rack + "Lid"
    detached = stage.OverridePrim(separate)
    detached.GetReferences().AddInternalReference(lid)
    detached.SetActive(True)
    set_local(stage, separate, matrix(stage, lid))
    stage.GetPrimAtPath(lid).SetActive(False)
    body(
        stage,
        separate,
        lid_volume * PLASTIC_DENSITY_KG_M3,
        transform_points(local_cover, lid_center),
    )
    shell_collisions(stage, rack, shell, shell_frame)
    shell_collisions(stage, separate, separate + "/CAD/Surface", closed, cover=True)
    if green:
        green_mat = material(stage, "M1GreenBox", (0.02, 0.38, 0.04), 0.30)
        for path in (shell, separate + "/CAD/Surface"):
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(path)).Bind(green_mat)
    hinge = UsdPhysics.RevoluteJoint.Define(stage, rack + "Hinge")
    hinge.CreateAxisAttr("X")
    # Positive rotation closes an initially open lid in the station world frame.
    angle = float(
        np.degrees(np.arctan2(open_from_closed[2, 1], open_from_closed[1, 1]))
    )
    hinge.CreateLowerLimitAttr(angle if green else 0.0)
    hinge.CreateUpperLimitAttr(0.0 if green else -angle)
    for name, link in (("0", rack), ("1", separate)):
        inv = np.linalg.inv(matrix(stage, link))
        getattr(hinge, "CreateBody" + name + "Rel")().SetTargets([link])
        getattr(hinge, "CreateLocalPos" + name + "Attr")(
            Gf.Vec3f(*transform_points(inv, pivot))
        )
        q = Gf.Matrix4d(*inv.T.ravel().tolist()).ExtractRotationQuat()
        getattr(hinge, "CreateLocalRot" + name + "Attr")(Gf.Quatf(q))
    hinge.CreateCollisionEnabledAttr(False)
    drive = UsdPhysics.DriveAPI.Apply(hinge.GetPrim(), "angular")
    drive.CreateStiffnessAttr(0)
    drive.CreateDampingAttr(HINGE_DAMPING)
    drive.CreateMaxForceAttr(0.04)
    return {
        "body": rack,
        "lid": separate,
        "hinge": str(hinge.GetPath()),
        "pivot_world_m": pivot.tolist(),
        "open_deg": -angle,
        "body_mass_kg": total * PLASTIC_DENSITY_KG_M3,
        "lid_mass_kg": lid_volume * PLASTIC_DENSITY_KG_M3,
    }


def build(output, background, cameras, profile, drive_fit, splat_source):
    output.mkdir(parents=True, exist_ok=False)
    parent = SCENES["v2"]["open"]
    stage = Usd.Stage.CreateNew(str(output / "station.usda"))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(parent, output)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    coating = UsdShade.Material.Define(stage, "/World/Materials/M1DividerContact")
    base = UsdPhysics.MaterialAPI(stage.GetPrimAtPath("/World/Materials/Divider"))
    mat = UsdPhysics.MaterialAPI.Apply(coating.GetPrim())
    mat.CreateStaticFrictionAttr(base.GetStaticFrictionAttr().Get())
    mat.CreateDynamicFrictionAttr(base.GetDynamicFrictionAttr().Get())
    mat.CreateRestitutionAttr(0.0)
    coating.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    native(
        coating.GetPrim(),
        "physxMaterial:compliantContactStiffness",
        Sdf.ValueTypeNames.Float,
        DIVIDER_K,
    )
    native(
        coating.GetPrim(),
        "physxMaterial:compliantContactDamping",
        Sdf.ValueTypeNames.Float,
        2 * np.sqrt(0.005 * DIVIDER_K),
    )
    boxes = [
        moving_box(stage, ROOT + "/Rack_A", ROOT + "/SpareBox", coating, green=True)
    ]
    for label in ("A", "B"):
        src = ROOT + "/Rack_" + label
        boxes.append(moving_box(stage, src, ROOT + "/Box_" + label, coating))
        for name in ("Shell", "SlotFloor", "Dividers", "Slots", "Lid"):
            stage.GetPrimAtPath(src + "/" + name).SetActive(False)
    rows = json.loads(drive_fit.read_text())["drive"]
    # Same-group retries stay together. Episodes 6 and 7 are reserved for verification.
    train = [
        r
        for r in rows
        if r["kp_scale"] == 1.0 and r["group"] not in ("episode6", "episode7")
    ]
    sim = np.array([r["simulated_base_error_m"] for r in train])
    real = np.array([r["measured_base_error_m"] for r in train])
    kp_scale = float(np.sum(sim * sim) / np.sum(sim * real))
    for i in range(1, 7):
        drive = UsdPhysics.DriveAPI.Get(
            stage.GetPrimAtPath(ROOT + f"/Robot/joints/joint{i}"), "angular"
        )
        stiffness = drive.GetStiffnessAttr()
        stiffness.Set(stiffness.Get() * kp_scale)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            prim.AddAppliedSchema("PhysxRigidBodyAPI")
            if str(prim.GetPath()).startswith(ROOT + "/Robot/"):
                native(
                    prim,
                    "physxRigidBody:disableGravity",
                    Sdf.ValueTypeNames.Bool,
                    False,
                )
            native(
                prim,
                "physxRigidBody:solverPositionIterationCount",
                Sdf.ValueTypeNames.Int,
                profile["position_iterations"],
            )
            native(
                prim,
                "physxRigidBody:solverVelocityIterationCount",
                Sdf.ValueTypeNames.Int,
                profile["velocity_iterations"],
            )
            native(prim, "physxRigidBody:enableCCD", Sdf.ValueTypeNames.Bool, True)
        if prim.HasAPI(UsdPhysics.CollisionAPI) and any(
            part in str(prim.GetPath()) for part in ("Box_", "/SpareBox", "/Tubes/")
        ):
            contact_skin(prim, CONTACT_SKIN)
            native(
                prim,
                "physxCollision:restOffset",
                Sdf.ValueTypeNames.Float,
                {"SlotFloor": FLOOR_REST_SKIN, "Foot": FOOT_REST_SKIN}.get(
                    prim.GetName(), REST_SKIN
                ),
            )
    scene = stage.GetPrimAtPath("/World/Physics")
    scene.AddAppliedSchema("PhysxSceneAPI")
    for name, kind, value in (
        ("timeStepsPerSecond", Sdf.ValueTypeNames.UInt, profile["hz"]),
        ("enableCCD", Sdf.ValueTypeNames.Bool, True),
        ("solverType", Sdf.ValueTypeNames.Token, "TGS"),
    ):
        native(scene, "physxScene:" + name, kind, value)
    # Captured room radiance supplies the render background. Keep the support collision geometry.
    for path in (
        "/World/Room",
        "/World/Floor",
        ROOT + "/Table",
        ROOT + "/WhiteTransferTable",
        "/World/Lighting/SideLamp",
    ):
        prim = stage.GetPrimAtPath(path)
        # Preserve illumination of moving foreground parts from the native side lamp.
        if path.endswith("SideLamp"):
            for child in Usd.PrimRange(prim):
                if child.IsA(UsdGeom.Gprim):
                    UsdGeom.Imageable(child).MakeInvisible()
        else:
            if not prim.IsA(UsdGeom.Imageable):
                prim.SetTypeName("Xform")
            UsdGeom.Imageable(prim).MakeInvisible()
    field = UsdGeom.Xform.Define(stage, "/World/SDGS")
    field.GetPrim().GetReferences().AddReference(os.path.relpath(background, output))
    field.GetPrim().CreateAttribute(
        "station:gaussianSource", Sdf.ValueTypeNames.Asset
    ).Set(Sdf.AssetPath(os.path.relpath(splat_source, output)))
    capture = json.loads(cameras.read_text())
    for name, record in capture.items():
        if record["held_out_rgb"]:
            cam = UsdGeom.Camera.Define(stage, "/World/Cameras/" + Path(name).stem)
            K = record["K"]
            cam.CreateFocalLengthAttr(K[0][0] / 100.0)
            cam.CreateHorizontalApertureAttr(8.0)
            cam.CreateVerticalApertureAttr(6.0)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.015, 100))
            set_local(
                stage,
                str(cam.GetPath()),
                np.linalg.inv(record["world_to_camera"]) @ np.diag([1, -1, -1, 1]),
            )
    stage.GetRootLayer().Save()
    (output / "scene.json").write_text(
        json.dumps(
            {
                "boxes": boxes,
                "profile": profile,
                "primary_stiffness_scale": kp_scale,
                "divider_stiffness_prior_N_m": DIVIDER_K,
                "parent": os.path.relpath(parent, output),
                "splat_source": os.path.relpath(splat_source, output),
                "contact_skin_m": CONTACT_SKIN,
                "rest_skin_m": REST_SKIN,
                "floor_rest_skin_m": FLOOR_REST_SKIN,
                "foot_rest_skin_m": FOOT_REST_SKIN,
                "background": os.path.relpath(background, output),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--background", required=True, type=Path)
    parser.add_argument("--splat-source", required=True, type=Path)
    parser.add_argument("--cameras", required=True, type=Path)
    parser.add_argument("--drive-fit", required=True, type=Path)
    args = parser.parse_args()
    build(
        args.output,
        args.background.resolve(strict=True),
        args.cameras,
        PROFILE,
        args.drive_fit,
        args.splat_source.resolve(strict=True),
    )
