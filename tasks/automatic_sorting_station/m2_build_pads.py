"""Build the working-face overlay from sections of the installed V4 fingers."""

import os
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull

ROOT = "/World/Workstation/Robot"
THICKNESS_M = 0.00085


def matrix(stage, path):
    return np.asarray(
        UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    ).T


def pad_sections(surface, side, *, samples=5):
    """Follow the two inward-facing arcs and trim the film to the rounded CAD tip."""
    top = surface.vertices[:, 2].max()
    mid_y = np.mean(surface.bounds[:, 1])
    bands = []
    for setback in (0.0175, 0.00101, 0.00050, 0.00015):
        segments, faces = trimesh.intersections.mesh_plane(
            surface, [0, 0, 1], [0, 0, top - setback], return_faces=True
        )
        normals = surface.face_normals[faces]
        band = []
        for half in (-1, 1):
            on_face = (
                (side * normals[:, 0] > 0.35)
                & (half * normals[:, 1] < -0.2)
                & (abs(normals[:, 2]) < 0.02)
                & (half * (segments[:, 0, 1] - mid_y) > 0)
            )
            pts = np.unique(segments[on_face].reshape(-1, 3).round(9), axis=0)
            pts = pts[np.argsort(pts[:, 1])]
            if len(pts) < 3:
                raise ValueError(
                    "The installed fingertip section has no curved gripping face"
                )
            # Fit the cylindrical CAD face in its transverse plane.
            xy = pts[:, :2]
            ref = xy.mean(axis=0)
            centred = xy - ref
            fit = np.linalg.lstsq(
                np.column_stack((2 * centred, np.ones(len(xy)))),
                (centred**2).sum(axis=1),
                rcond=None,
            )[0]
            center = ref + fit[:2]
            y = np.linspace(pts[0, 1], pts[-1, 1], samples)
            face = np.column_stack(
                (np.interp(y, pts[:, 1], pts[:, 0]), y, np.full(samples, top - setback))
            )
            normal = center - face[:, :2]
            normal /= np.linalg.norm(normal, axis=1)[:, None]
            skin = face.copy()
            skin[:, :2] += THICKNESS_M * normal
            band.append(np.stack((face, skin)))
        bands.append(band)
    return np.array(bands)


def build(base, directory, travel_m_per_rad=None):
    if travel_m_per_rad is not None and (
        not np.isfinite(travel_m_per_rad) or travel_m_per_rad <= 0
    ):
        raise ValueError("Effective transmission travel must be finite and positive")
    layouts = [base, *sorted(base.parent.glob("[xy]_*mm.usda"))]
    for name in ("gripper.usda", *(scene.name for scene in layouts)):
        if (directory / name).exists():
            raise FileExistsError(directory / name)
    src = Usd.Stage.Open(str(base.resolve()))
    stage = Usd.Stage.CreateNew(str(directory / "gripper.usda"))
    skin_material = UsdShade.Material.Define(stage, "/World/Materials/InnerNonSlip")
    material = UsdPhysics.MaterialAPI.Apply(skin_material.GetPrim())
    # Nominal dry contact; neither coefficient was measured on this station.
    material.CreateStaticFrictionAttr(0.8)
    material.CreateDynamicFrictionAttr(0.65)
    material.CreateRestitutionAttr(0)
    flange = matrix(src, ROOT + "/flange_link/SDKFlange")
    master = stage.OverridePrim(ROOT + "/joints/gripper")
    for name, value in (
        ("commandWidthM", 0.007),
        ("motorTorqueLimitNm", 1.5),
        ("innerPadThicknessM", THICKNESS_M),
    ):
        master.CreateAttribute("station:" + name, Sdf.ValueTypeNames.Double).Set(value)
    master.CreateAttribute("station:directFingerDrives", Sdf.ValueTypeNames.Bool).Set(
        True
    )
    width = master.GetAttribute("station:commandWidthM").Get()
    force_limit = (
        UsdPhysics.DriveAPI(src.GetPrimAtPath(ROOT + "/joints/gripper"), "linear")
        .GetMaxForceAttr()
        .Get()
    )
    if travel_m_per_rad is not None:
        master.CreateAttribute(
            "station:effectiveWidthTravelMPerRad", Sdf.ValueTypeNames.Double
        ).Set(travel_m_per_rad)
        torque = master.GetAttribute("station:motorTorqueLimitNm").Get()
        force_limit = torque / travel_m_per_rad
        UsdPhysics.DriveAPI.Apply(master, "linear").CreateMaxForceAttr(force_limit)
    # Park the master and both sliders at the commanded width. The old bare-finger
    # park intersected the added skins. Preserve the robot's arm posture.
    for name, target in (
        ("gripper", width),
        ("gripper_joint1", width / 2),
        ("gripper_joint2", -width / 2),
    ):
        path = ROOT + "/joints/" + name
        joint = UsdPhysics.Joint.Get(src, path)
        state = "state:linear:physics:position"
        old = joint.GetPrim().GetAttribute(state).Get()
        stage.OverridePrim(path).CreateAttribute(
            state, Sdf.ValueTypeNames.Float, custom=False
        ).Set(target)
        if name != "gripper":
            finger_joint = stage.OverridePrim(path)
            finger_joint.RemoveAppliedSchema("PhysxMimicJointAPI:rotZ")
            drive = UsdPhysics.DriveAPI.Apply(finger_joint, "linear")
            drive.CreateTypeAttr("force")
            # Each slider moves half the commanded width. Tune the loaded position
            # response in simulation and critically damp the 25 g moving finger.
            stiffness = 18000.0
            body = src.GetPrimAtPath(joint.GetBody1Rel().GetTargets()[0])
            mass = UsdPhysics.MassAPI(body).GetMassAttr().Get()
            drive.CreateStiffnessAttr(stiffness)
            drive.CreateDampingAttr(2 * np.sqrt(mass * stiffness))
            drive.CreateMaxForceAttr(force_limit)
            drive.CreateTargetPositionAttr(target)
        child = joint.GetBody1Rel().GetTargets()[0]
        parent = joint.GetBody0Rel().GetTargets()[0]
        rotate = Gf.Rotation(joint.GetLocalRot0Attr().Get())
        axis = matrix(src, parent)[:3, :3] @ rotate.TransformDir(Gf.Vec3d(0, 0, 1))
        delta = np.linalg.solve(
            matrix(src, child.GetParentPath())[:3, :3], axis * (target - old)
        )
        pos = src.GetPrimAtPath(child).GetAttribute("xformOp:translate:home")
        stage.OverridePrim(child).CreateAttribute(
            pos.GetName(), pos.GetTypeName(), custom=False
        ).Set(pos.Get() + Gf.Vec3d(*delta))
    UsdPhysics.DriveAPI.Apply(master, "linear").CreateTargetPositionAttr(width)
    for number, side in ((1, -1), (2, 1)):
        root = f"{ROOT}/gripper_link{number}/FingerCAD"
        source = UsdGeom.Mesh.Get(src, root + "/Surface")
        metal = stage.OverridePrim(root + "/Surface")
        # Use the existing M1 cap detection distance on the interacting finger.
        # The old 0.4 mm finger shell exceeded the narrowest free-space corridor.
        cap_contact_offset = (
            src.GetPrimAtPath("/World/Tubes/Rack_A_R01_C01/Cap")
            .GetAttribute("physxCollision:contactOffset")
            .Get()
        )
        metal.CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(cap_contact_offset)
        metal.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
        for attr, kind, value in (
            ("maxConvexHulls", Sdf.ValueTypeNames.Int, 64),
            ("voxelResolution", Sdf.ValueTypeNames.Int, 1500000),
            ("errorPercentage", Sdf.ValueTypeNames.Float, 0.5),
            ("shrinkWrap", Sdf.ValueTypeNames.Bool, True),
            ("minThickness", Sdf.ValueTypeNames.Float, 0.0),
        ):
            metal.CreateAttribute(
                "physxConvexDecompositionCollision:" + attr, kind
            ).Set(value)
        tf = np.linalg.inv(flange) @ matrix(src, root)
        points = np.asarray(source.GetPointsAttr().Get()) @ tf[:3, :3].T + tf[:3, 3]
        surface = trimesh.Trimesh(
            points, np.asarray(source.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        )
        bands = pad_sections(surface, side)
        for half in range(2):
            for sector in range(4):
                patch = bands[:, half, :, sector : sector + 2].reshape(-1, 3)
                local = (patch - tf[:3, 3]) @ tf[:3, :3]
                hull = ConvexHull(local)
                triangles = hull.simplices.copy()
                a, b, c = local[triangles].transpose(1, 0, 2)
                flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0
                triangles[flip] = triangles[flip, ::-1]
                mesh = UsdGeom.Mesh.Define(stage, root + f"/InnerPad_{half}_{sector}")
                mesh.CreatePointsAttr(local.tolist())
                mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
                mesh.CreateFaceVertexIndicesAttr(triangles.flatten().tolist())
                mesh.CreateSubdivisionSchemeAttr("none")
                mesh.CreateDisplayColorAttr([Gf.Vec3f(0.038, 0.038, 0.038)])
                prim = mesh.GetPrim()
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                    "convexHull"
                )
                prim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
                prim.CreateAttribute(
                    "physxConvexHullCollision:minThickness", Sdf.ValueTypeNames.Float
                ).Set(0.0)
                prim.AddAppliedSchema("PhysxCollisionAPI")
                for key in ("contactOffset", "restOffset"):
                    attr = "physxCollision:" + key
                    prim.CreateAttribute(attr, Sdf.ValueTypeNames.Float).Set(
                        cap_contact_offset
                        if key == "contactOffset"
                        else source.GetPrim().GetAttribute(attr).Get()
                    )
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    skin_material, materialPurpose="physics"
                )
    stage.GetRootLayer().Save()
    for scene in layouts:
        entry = Usd.Stage.CreateNew(str(directory / scene.name))
        entry.GetRootLayer().subLayerPaths = [
            "gripper.usda",
            os.path.relpath(scene, directory),
        ]
        entry.GetRootLayer().defaultPrim = "World"
        entry.GetRootLayer().Save()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--effective-width-travel-m-per-rad",
        type=float,
        help="Measured effective full-width travel per radian including transmission losses",
    )
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    build(args.base, args.directory, args.effective_width_travel_m_per_rad)
