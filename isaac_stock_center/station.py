"""Compose and inspect the V4 stock scene using OpenUSD, without starting Isaac Sim."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdUtils, Vt

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "tasks/automatic_sorting_station"))
from m2_layout import ROOT, SLOTS, positions, slot_path

MODEL = REPO / "mujoco_sim/models/m2_registered"
BASE = REPO / "MyResults/M2/inner_grip/shaft_11p8/station.usda"
SCENE = HERE / "station.usdc"
SIDE = "/World/Cameras/SideD415"
STAND = ROOT + "/SideD415Mount"
WRIST = ROOT + "/Robot/flange_link/SDKFlange/WristCamera/OpticalView"
TUBES = "/World/Tubes"
INTERIOR = {f"{r}/{row}{col}" for r in "AB" for row in "BCDEFGHJ" for col in range(2, 10)}
XML_HASH = "642b089f1035a70a8c6f77dc580981eb74b23fd462b7ade1d42740bde4110131"


def read_source():
    xml = (MODEL / "station.xml").read_bytes()
    if sha256(xml).hexdigest() != XML_HASH:
        raise ValueError("Expected the V4 + SideD415 XML from the registered runtime")
    return json.loads((MODEL / "station.json").read_text()), ElementTree.fromstring(xml).find("worldbody")


def order(source, destination):
    if source not in INTERIOR or destination not in INTERIOR or source == destination:
        raise ValueError("Choose distinct addresses on racks A/B, rows BCDEFGHJ and columns 2-9")


def matrix(prim):
    return UsdGeom.Xformable(prim).GetLocalTransformation()


def set_matrix(prim, value):
    UsdGeom.Xformable(prim).MakeMatrixXform().Set(value)


def move(prim, delta):
    value = matrix(prim)
    value.SetTranslateOnly(value.ExtractTranslation() + Gf.Vec3d(*delta))
    set_matrix(prim, value)


def rotation(degrees):
    return Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), degrees))


def place_hardware(stage, info):
    delta = info["layout_shift_m"]
    for name in ("Robot", "RobotMount/Adapter"):
        move(stage.GetPrimAtPath(ROOT + "/" + name), delta["arm"])
    # The world end of the fixed joint must move with the root body.
    robot = stage.GetPrimAtPath(ROOT + "/Robot")
    robot.GetChild("root_joint").GetAttribute("physics:localPos0").Set(
        Gf.Vec3f(matrix(robot).ExtractTranslation()))
    move(stage.GetPrimAtPath(ROOT + "/BarcodeScanner"), delta["scanner"])

    for rack in "AB":
        hinge = stage.GetPrimAtPath(ROOT + "/Box_" + rack + "Hinge")
        lid = stage.GetPrimAtPath(ROOT + "/Box_" + rack + "Lid")
        # Both registered joint frames point along world X at the 125 degree open stop.
        pivot = Gf.Vec3d(hinge.GetAttribute("physics:localPos1").Get())
        value = matrix(lid)
        center = value.Transform(pivot)
        value *= rotation(-20)
        value.SetTranslateOnly(center - value.TransformDir(pivot))
        set_matrix(lid, value)
        hinge.GetAttribute("physics:lowerLimit").Set(-20.0)


def plates(stage, info, world):
    plate = stage.GetPrimAtPath(ROOT + "/PerforatedPlate")
    center = world.find("geom[@name='PerforatedPlate']").get("pos")
    plate.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*map(float, center.split())))
    side = info["arm_side_plate"]
    # Reuse material bindings and the triangle collision profile of the original plate.
    mesh = UsdGeom.Mesh.Define(stage, ROOT + "/ArmSidePlate")
    mesh.GetPrim().GetReferences().AddInternalReference(plate.GetPath())
    mesh.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*side["origin_m"]))
    with (MODEL / (side["mesh"] + ".msh")).open("rb") as f:
        nv, nn, nt, nf = np.fromfile(f, "<i4", 4)
        if nn or nt:
            raise ValueError("Unexpected normals or texture coordinates on the V4 plate")
        pts = np.fromfile(f, "<f4", 3 * nv).reshape(-1, 3)
        indices = np.fromfile(f, "<i4", 3 * nf)
    points = Vt.Vec3fArray.FromNumpy(pts)
    mesh.GetPointsAttr().Set(points)
    mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(points))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(int(nf), 3))
    mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(indices))


def vector(node, key):
    return tuple(map(float, node.get(key).split()))


def pose(node):
    result = Gf.Matrix4d().SetRotate(Gf.Quatd(*vector(node, "quat")).GetNormalized())
    result.SetTranslateOnly(Gf.Vec3d(*vector(node, "pos")))
    return result


def side_camera(stage, world):
    UsdGeom.Xform.Define(stage, STAND)
    for node in world.findall("geom"):
        name = node.get("name", "")
        if not name.startswith("D415_"):
            continue
        cube = UsdGeom.Cube.Define(stage, STAND + "/" + name)
        cube.CreateSizeAttr(2.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*vector(node, "rgba")[:3])])
        set_matrix(cube.GetPrim(), Gf.Matrix4d().SetScale(Gf.Vec3d(*vector(node, "size"))) * pose(node))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
    node = world.find("camera[@name='SideD415']")
    camera = UsdGeom.Camera.Define(stage, SIDE)
    # Both cameras look along local -Z with +Y up. Match vertical FOV and pixel aspect.
    set_matrix(camera.GetPrim(), pose(node))
    width, height = vector(node, "resolution")
    aperture = 2 * 10 * math.tan(math.radians(float(node.get("fovy"))) / 2)
    camera.CreateFocalLengthAttr(10)
    camera.CreateVerticalApertureAttr(aperture)
    camera.CreateHorizontalApertureAttr(aperture * width / height)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 20))


def addresses():
    for rack, row, col, label in SLOTS:
        yield (rack + "/" + label, slot_path(rack, row, col),
               f"{TUBES}/Rack_{rack}_R{row + 1:02d}_C{col + 1:02d}")


def stock(stage, destination):
    # Same pre-simulation internal reference as m2_startup.install_stock, without
    # importing the motion planner or starting PhysX. Leave existing vials in place.
    cache = UsdGeom.XformCache()

    def transform(path):
        return cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))

    _, a1, template = next(addresses())
    seated = transform(template) * transform(a1).GetInverse()
    parent_inv = transform(TUBES).GetInverse()
    for address, slot, path in addresses():
        prim = stage.GetPrimAtPath(path)
        if address == destination:
            if prim:
                prim.SetActive(False)
            continue
        if not prim:
            prim = stage.OverridePrim(path)
            prim.GetReferences().AddInternalReference(template)
            set_matrix(prim, seated * transform(slot) * parent_inv)
        # Earlier authored vials still refer to the old Rack_* slot namespace.
        prim.GetRelationship("tube:initialSlot").SetTargets([slot])


def build(path, source, destination, base):
    if path.exists():
        raise FileExistsError(f"Use a fresh USD path: {path}")
    info, world = read_source()
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [Path(os.path.relpath(base, path.parent)).as_posix()]
    if stage.GetCompositionErrors() or not stage.GetPrimAtPath(ROOT + "/Robot/base_link"):
        raise RuntimeError("Incomplete M2 composition. Fetch the CAD revision 06 LFS object first.")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    place_hardware(stage, info)
    plates(stage, info, world)
    side_camera(stage, world)
    stock(stage, destination)
    layer.customLayerData = dict(source=source, destination=destination, tips="stock", model=XML_HASH)
    layer.Save()


def inspect(path, source, destination):
    info, world = read_source()
    _, _, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    if unresolved:
        raise ValueError(f"Unresolved USD assets: {unresolved}")
    stage = Usd.Stage.Open(str(path))
    get = stage.GetPrimAtPath
    if stage.GetCompositionErrors() or UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError("Check LFS assets, stage units and up axis")
    if stage.GetRootLayer().customLayerData != dict(source=source, destination=destination, tips="stock", model=XML_HASH):
        raise ValueError("The authored order or source does not match this check")
    cache = UsdGeom.XformCache()

    def tf(path):
        return cache.GetLocalToWorldTransform(get(path))

    def xyz(path):
        return np.array(tf(path).ExtractTranslation())

    def close(a, b):
        # Numerical tolerance for USD float32 transforms, never a task tolerance.
        np.testing.assert_allclose(a, b, atol=2e-7, rtol=0)

    layout = json.loads((HERE / "reference/layout.json").read_text())["translations"]
    base = layout["Robot_base_link"]["after_m"]
    close(xyz(ROOT + "/Robot/base_link"), base)
    close(get(ROOT + "/Robot/root_joint").GetAttribute("physics:localPos0").Get(), base)
    close(xyz(ROOT + "/RobotMount/Adapter"), layout["RobotMount_Adapter"]["after_m"])
    close(xyz(ROOT + "/RobotOpposite/base_link"), vector(world.find("body[@name='RobotOpposite_base_link']"), "pos"))
    close(xyz(ROOT + "/BarcodeScanner/ReadingView"), layout["ReadingView"]["after_m"])
    pads = [xyz(ROOT + f"/BarcodeScanner/Stand/ScrewPad_{i}")[1] for i in (1, 2)]
    seam = info["arm_side_plate"]["seam_y_m"]
    close(np.mean(pads), seam)
    for name, edge in (("PerforatedPlate", 0), ("ArmSidePlate", 1)):
        prim = get(ROOT + "/" + name)
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f"Missing plate collision on {name}")
        pts = np.asarray(prim.GetAttribute("points").Get()) + xyz(prim.GetPath())
        close([np.min(pts[:, 1]), np.max(pts[:, 1])][edge], seam)
        close(pts[:, 2].max(), .773)
    for rack in "AB":
        hinge = get(ROOT + "/Box_" + rack + "Hinge")
        def frame(i):
            q = Gf.Quatd(hinge.GetAttribute("physics:localRot" + i).Get()).GetNormalized()
            m = Gf.Matrix4d().SetRotate(q)
            m.SetTranslateOnly(Gf.Vec3d(hinge.GetAttribute("physics:localPos" + i).Get()))
            return m * tf(hinge.GetRelationship("physics:body" + i).GetTargets()[0])
        close(frame("1") * frame("0").GetInverse(), rotation(-20))
        close([hinge.GetAttribute("physics:" + end + "Limit").Get() for end in ("lower", "upper")], [-20, 125])
    close(positions(stage), [info["slots"][r + label] for r, _, _, label in SLOTS])
    active = {str(p.GetPath()) for p in get(TUBES).GetChildren()}
    if active != {p for key, _, p in addresses() if key != destination}:
        raise ValueError("Wrong inventory or vacancy")
    for key, slot, tube in addresses():
        if key == destination:
            continue
        body = UsdPhysics.RigidBodyAPI(get(tube))
        if not body or not body.GetRigidBodyEnabledAttr().Get() or body.GetKinematicEnabledAttr().Get():
            raise ValueError(f"Expected a dynamic vial at {key}")
        if [str(p) for p in get(tube).GetRelationship("tube:initialSlot").GetTargets()] != [slot]:
            raise ValueError(f"Stale initial slot at {key}")
        close(get(tube).GetAttribute("physics:mass").Get(), info["mass"])
        close(xyz(tube)[:2], xyz(slot)[:2])
        close(get(tube + "/Body").GetAttribute("radius").Get(), info["radius"])
        if not get(tube + "/Body").HasAPI(UsdPhysics.CollisionAPI):
            raise ValueError(f"Missing shaft collision at {key}")
    camera = json.loads((HERE / "reference/camera.json").read_text())["camera"]
    close(xyz(SIDE), np.array(camera["eye"]) / 1000)
    close(np.array(tf(SIDE))[:3, :3].T, camera["R"])
    side = UsdGeom.Camera(get(SIDE))
    close(side.GetVerticalApertureAttr().Get() / side.GetFocalLengthAttr().Get(),
          2 * math.tan(math.radians(42 / 2)))
    boxes = get(STAND).GetChildren()
    if len(boxes) != 11 or not all(p.HasAPI(UsdPhysics.CollisionAPI) for p in boxes):
        raise ValueError("Incomplete side-camera stand")
    for name in (SIDE, WRIST, "/World/Cameras/Overhead"):
        if not get(name).IsA(UsdGeom.Camera):
            raise ValueError(name)
    return dict(order=[source, destination], tips="stock", slots=200, dynamic_vials=len(active),
                eligible=len(INTERIOR), seam_y_mm=round(seam * 1000, 6), lids_deg=145, stand_colliders=len(boxes),
                side=SIDE, wrist=WRIST, top_camera_present=bool(get("/World/Cameras/TopCamera")),
                checks="USD composition and geometry only")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="A/F5")
    parser.add_argument("--destination", default="B/F6")
    parser.add_argument("--tips", choices=["stock"], required=True)
    parser.add_argument("--out", type=Path, default=SCENE)
    parser.add_argument("--check", action="store_true", help="Inspect an existing file without writing")
    parser.add_argument("--base", type=Path, default=BASE, help="Registered 11.8 mm base or recovered top layer")
    args = parser.parse_args()
    order(args.source, args.destination)
    if not args.check:
        build(args.out.resolve(), args.source, args.destination, args.base.resolve(strict=True))
    print(json.dumps(inspect(args.out.resolve(), args.source, args.destination), indent=2))
