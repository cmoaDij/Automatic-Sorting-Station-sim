"""Compare every moved subtree and all three RGB models in a separate USD interpreter."""

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import station
from m2_layout import GEOMETRY, ROOT
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
TOP = "/World/Cameras/TopCamera"
GENERIC = "/World/Cameras/Overhead"
ROBOT = ROOT + "/Robot"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tf(stage, path):
    return np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)).T


def check_motion(base, stage, root, delta):
    original, current = UsdGeom.XformCache(), UsdGeom.XformCache()
    paths = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Xformable):
            path = prim.GetPath()
            before = np.array(original.GetLocalToWorldTransform(base.GetPrimAtPath(path))).T
            after = np.array(current.GetLocalToWorldTransform(prim)).T
            before[:3, 3] += delta
            np.testing.assert_allclose(before, after, rtol=0, atol=2e-7, err_msg=str(path))
            paths.append(str(path))
    if not paths:
        raise ValueError(root)
    return {"delta_m": delta, "transforms": len(paths)}


def bounds(stage, path):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"], False, True)
    box = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return 1000 * np.array([box.GetMin(), box.GetMax()])


def separation(a, b):
    return np.linalg.norm(np.maximum(0.0, np.maximum(b[0] - a[1], a[0] - b[1])))


def optics(stage, name, width, height):
    cam = UsdGeom.Camera(stage.GetPrimAtPath(name))
    f = cam.GetFocalLengthAttr().Get()
    aperture = np.array([cam.GetHorizontalApertureAttr().Get(), cam.GetVerticalApertureAttr().Get()])
    px = np.array([width, height]) / aperture
    offset = np.array(
        [
            -cam.GetHorizontalApertureOffsetAttr().Get(),
            cam.GetVerticalApertureOffsetAttr().Get(),
        ]
    )
    return {
        "path": name,
        "size_px": [width, height],
        "focal_px": f * px,
        "center_px": [width / 2, height / 2] + px * offset,
        "fov_deg": np.degrees(2 * np.arctan(aperture / (2 * f))),
        "world_from_camera_usd": tf(stage, name),
    }


def top_camera(stage, originals):
    root = HERE / "top"
    metadata = json.loads((root / "calibration.json").read_text())
    pose = tf(stage, TOP)
    np.testing.assert_allclose(pose, metadata["world_from_camera_usd"], rtol=0, atol=2e-7)
    view = optics(stage, TOP, *metadata["image_size_px"])
    camera = np.array(metadata["intrinsics_px"])
    np.testing.assert_allclose(view["focal_px"], np.diag(camera)[:2], rtol=1e-6)
    np.testing.assert_allclose(view["center_px"] - 0.5, camera[:2, 2])
    source_hashes = {}
    if originals:
        for key, ref in metadata["sources"].items():
            source_hashes[key] = digest(originals / ref["path"])
            if source_hashes[key] != ref["sha256"]:
                raise ValueError(ref["path"])
    with (root / "plate_holes.csv").open() as f:
        holes = list(csv.DictReader(f))

    def columns(*names):
        return np.array([[float(r[name]) for name in names] for r in holes])

    xyz = columns("world_x_m", "world_y_m", "world_z_m")
    eye = (xyz - pose[:3, 3]) @ pose[:3, :3] * [1, -1, -1]
    uv = eye @ camera.T
    error = np.linalg.norm(uv[:, :2] / uv[:, 2:] - columns("reference_u_px", "reference_v_px"), axis=1)
    historical = {}
    for split in ["fit", "holdout"]:
        e = error[[r["partition"] == split for r in holes]]
        historical[split] = {
            "n": len(e),
            "rms_px": np.sqrt(np.mean(e**2)),
            "max_px": e.max(),
        }
    return {
        "view": view,
        "historical_plate_only": historical,
        "original_images": source_hashes,
        "provenance": "Historical effective pinhole photo fit. The plate has moved since capture. No D455 device calibration.",
    }


def inspect(originals):
    info, xml = station.read_source()
    basic = [station.inspect(p, "A/F5", "B/F6") for p in (station.SCENE, HERE / "stock_top.usdc")]
    base = Usd.Stage.Open(str(station.BASE))
    stage = Usd.Stage.Open(str(HERE / "visual.usda"))
    deltas = {
        "BarcodeScanner": info["layout_shift_m"]["scanner"],
        "Robot": info["layout_shift_m"]["arm"],
        "RobotMount/Adapter": info["layout_shift_m"]["arm"],
        "RobotOpposite": [0, 0, 0],
        "OppositeRobotMount": [0, 0, 0],
        "PerforatedPlate": [0, 0.016, 0],
    }
    shifts = {name: check_motion(base, stage, ROOT + "/" + name, delta) for name, delta in deltas.items()}
    shifts["Overhead"] = check_motion(base, stage, GENERIC, [0, 0, 0])
    original = Usd.Stage.Open(str(station.SCENE))
    shifts["TopCameraMount"] = check_motion(
        Usd.Stage.Open(str(HERE / "top/station_top_camera.usda")),
        stage,
        ROOT + "/TopCameraMount",
        [0, 0, 0],
    )
    physics = lambda s: {str(p.GetPath()) for p in s.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)}
    before, after = physics(original), physics(stage)
    if before - after:
        raise ValueError(f"Missing colliders: {before - after}")
    plates = [bounds(stage, ROOT + "/" + name) for name in ("PerforatedPlate", "ArmSidePlate")]
    np.testing.assert_allclose(np.diff(plates, axis=1)[:, 0, 2], [13.0, 13.0], atol=0.0002, rtol=0)
    pad_boxes = [bounds(stage, ROOT + f"/BarcodeScanner/Stand/ScrewPad_{i}") for i in (1, 2)]
    pad_boxes.sort(key=lambda a: -a[0, 1])
    margins = [pad_boxes[0][0, 1] + 171, -171 - pad_boxes[1][1, 1]]
    if min(margins) <= 0:
        raise ValueError("Pad straddles the seam")
    stand = bounds(stage, station.STAND)
    foot = bounds(stage, station.STAND + "/D415_Base")
    np.testing.assert_allclose(foot[0, 2], plates[1][1, 2], atol=0.0002, rtol=0)
    if np.any(foot[0, :2] < plates[1][0, :2]) or np.any(foot[1, :2] > plates[1][1, :2]):
        raise ValueError("Stand base extends beyond plate")
    distances = {
        name: separation(stand, bounds(stage, ROOT + "/" + name))
        for name in (
            "BarcodeScanner",
            "RobotMount/Adapter",
            "Robot/base_link",
            "Box_A",
            "Box_B",
            "Box_ALid",
            "Box_BLid",
        )
    }
    stock = {}
    for i in (1, 2):
        cad = ROBOT + f"/gripper_link{i}/FingerCAD"
        colliders = []
        for p in stage.GetPrimAtPath(cad).GetChildren():
            path = str(p.GetPath())
            np.testing.assert_array_equal(
                p.GetAttribute("points").Get(),
                base.GetPrimAtPath(path).GetAttribute("points").Get(),
            )
            if path in after and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
                colliders.append(p.GetName())
        if (
            len(colliders) != 9
            or "Surface" not in colliders
            or sum(k.startswith("InnerPad_") for k in colliders) != 8
        ):
            raise ValueError(cad)
        stock[cad] = colliders
    wrist = optics(stage, station.WRIST, 640, 480)
    calibration = json.loads(GEOMETRY.read_text())["geometry"]["d435"]
    matrix = np.array(calibration["intrinsics_px"])
    hand_eye = np.array(calibration["sdk_flange_from_color_optical"])
    hand_eye[:3, :3] = Rotation.from_matrix(hand_eye[:3, :3]).as_matrix()
    link = ROBOT + "/flange_link"
    relative = np.linalg.solve(tf(stage, link + "/SDKFlange"), tf(stage, station.WRIST))
    wrist["sdk_flange_from_usd"] = relative
    wrist["reference_fps"] = calibration["fps"]
    wrist["focal_error_px"] = wrist["focal_px"] - np.diag(matrix)[:2]
    wrist["center_error_px"] = wrist["center_px"] - matrix[:2, 2]
    np.testing.assert_allclose(relative, hand_eye @ np.diag([1, -1, -1, 1]), rtol=0, atol=2e-7)
    xml_camera = xml.find(".//camera[@name='Robot_OpticalView']")
    np.testing.assert_allclose(
        np.linalg.solve(tf(stage, link), tf(stage, station.WRIST)),
        np.asarray(station.pose(xml_camera)).T,
        atol=2e-7,
        rtol=0,
    )
    wrist["xml_yfov"] = float(xml_camera.get("fovy"))
    return {
        "checks": basic,
        "transforms": shifts,
        "plates_mm": plates,
        "scanner_pad_extents_mm": pad_boxes,
        "scanner_seam_margin_mm": margins,
        "reading_view_m": tf(stage, ROOT + "/BarcodeScanner/ReadingView"),
        "D415_mount_bounds_mm": stand,
        "D415_base_mm": foot,
        "D415_separation_lower_bounds_mm": distances,
        "finger_cad": stock,
        "original_colliders": len(before),
        "composed_colliders": len(after),
        "wrist": wrist,
        "SideD415": optics(stage, station.SIDE, 1280, 720),
        "TopCamera": top_camera(stage, originals),
        "generic_uncalibrated": optics(stage, GENERIC, 960, 720),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--originals",
        type=Path,
        help="Root containing the three original installation photographs",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            inspect(args.originals),
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist(),
        )
    )
