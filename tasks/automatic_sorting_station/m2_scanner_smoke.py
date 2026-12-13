"""Render and decode a vial from every slot at the same checked EW-3200 station presentation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from m2_layout import ROOT, SLOTS
from m2_sort import tube_path


def label_grid(mesh):
    """Sample the printed rectangle along the existing curved mesh strips."""
    strips = np.asarray(mesh.GetPointsAttr().Get()).reshape(2, -1, 3)
    fractions = (np.arange(232) + .5) / 232
    bottom, top = [
        np.column_stack([np.interp(fractions, np.linspace(0, 1, len(strip)), axis) for axis in strip.T])
        for strip in strips
    ]
    return top[None, :] + fractions[:, None, None] * (bottom - top)[None, :]


def rectify(frame, label, world_from_vial, world_from_camera, projection):
    import cv2

    world = label @ world_from_vial[:3, :3].T + world_from_vial[:3, 3]
    camera = (world - world_from_camera[:3, 3]) @ world_from_camera[:3, :3]
    normalized = (camera @ projection[:3, :3].T + projection[:3, 3]) / -camera[..., 2:3]
    h, w = frame.shape[:2]
    x = (normalized[..., 0] + 1) * w / 2 - .5
    y = (1 - normalized[..., 1]) * h / 2 - .5
    return cv2.remap(frame, x.astype(np.float32), y.astype(np.float32), cv2.INTER_CUBIC)


def run(args, options):
    import carb.settings
    import cv2
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import open_stage
    from pxr import Gf, Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    from motion import pose
    from simulation.cameras import Camera
    from simulation.results import write_json
    from simulation.scene import prepare_scanner

    started = time.perf_counter()
    report = json.loads(options.presentation.read_text())
    reading = next(p for p in report["phases"] if p["phase"] == "read_verified")["sample"]
    if not open_stage(str(args.scene.resolve())):
        raise OSError(args.scene)
    world = World(set_defaults=False, stage_units_in_meters=1., physics_prim_path="/World/Physics")
    stage = world.stage
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.GetPrimAtPath("/World/SDGS").SetActive(False)
    carb.settings.get_settings().set_int("/rtx/post/dlss/execMode", 2)
    paths = [tube_path(address) for address in SLOTS]
    stock = {path: stage.GetPrimAtPath(path) for path in paths if stage.GetPrimAtPath(path)}
    by_rack = {rack: [path for path in stock if path.rsplit("/", 1)[1].startswith("Rack_" + rack)]
               for rack in "AB"}
    sample = next(iter(stock))
    scanner = prepare_scanner(stage, sample, {})
    camera = Camera(world, scanner.reader.SCANNER_CAMERA, scanner.resolution)
    camera_prim = UsdGeom.Camera.Get(stage, scanner.reader.SCANNER_CAMERA)
    projection = np.asarray(camera_prim.GetCamera(Usd.TimeCode.Default()).frustum.ComputeProjectionMatrix()).T
    detector = cv2.QRCodeDetector()
    spine = np.asarray(reading["tube_axis"])
    face = scanner.world_from_scanner[:3, 2]
    face = face - spine * (spine @ face)
    face /= np.linalg.norm(face)
    attitude = np.column_stack((face, np.cross(spine, face), spine))
    reader_pose = np.eye(4)
    registered = np.asarray(reading["tube_world_xyz_m"])
    world_to_tubes = np.linalg.inv(pose(stage, "/World/Tubes"))
    result = []
    previous = None

    try:
        for i, ((rack, r, c, slot), path) in enumerate(zip(SLOTS, paths, strict=True)):
            pool = by_rack[rack]
            # Alternate existing identities for vacant slots so a stale camera
            # buffer cannot satisfy the next staged read.
            next_path = paths[i + 1] if i + 1 < len(paths) else None
            if path in stock:
                presented = path
            else:
                offset = 10 * r + c
                presented = next(pool[(offset + j) % len(pool)] for j in range(3)
                                 if pool[(offset + j) % len(pool)] not in (previous, next_path))
            vial = stock[presented]
            expected = vial.GetAttribute("tube:qrPayload").Get()
            xform = UsdGeom.Xformable(vial)
            authored = xform.GetLocalTransformation()
            op = xform.MakeMatrixXform()
            label = label_grid(UsdGeom.Mesh(vial.GetChild("QRCode")))
            attempts = []
            begin = camera.rendered_frames
            reader_pose[:3, 3] = registered
            for angle in (0., -12., 12., -24., 24.):
                reader_pose[:3, :3] = attitude @ Rotation.from_euler("z", angle, degrees=True).as_matrix()
                op.Set(Gf.Matrix4d(*(world_to_tubes @ reader_pose).T.ravel().tolist()))
                frame = camera.capture(6)
                found = scanner.reader.decode_frame(
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), detector, scanner.contrast,
                )
                method = "raw RGB"
                if found is None:
                    # This staged test knows the fixture and presentation pose.
                    # Resample the curved printed surface from the live pixels.
                    flat = rectify(frame, label, reader_pose, scanner.world_from_scanner, projection)
                    found = scanner.reader.decode_frame(
                        cv2.cvtColor(flat, cv2.COLOR_BGR2RGB), detector, scanner.contrast,
                    )
                    method = "calibrated cylindrical rectification"
                attempts.append(dict(azimuth_deg=angle, payload=found, method=method))
                if found == expected:
                    break
            op.Set(authored)
            filename = f"{rack}_{slot}.png"
            if not cv2.imwrite(str(args.output / filename), frame):
                raise OSError(filename)
            result.append(dict(rack=rack, slot=slot, authored_occupant=path in stock,
                               vial=presented, expected=expected, decoded=found,
                               matched=found == expected, attempts=attempts,
                               frames=camera.rendered_frames - begin, image=filename))
            previous = presented
            if len(result) % 10 == 0:
                write_json(args.output / "scanner_slots.json", result)
                print(f"Scanner presentations {len(result)} / {len(paths)}", flush=True)
    finally:
        camera.close()
    write_json(args.output / "report.json", dict(
        scene=str(args.scene.resolve()), presentation=str(options.presentation.resolve()),
        reader=ROOT + "/BarcodeScanner/ReadingView", stock=len(stock),
        scope="RTX RGB at a stationary staged presentation with known poses for cylindrical rectification",
        total=len(result),
        matched=sum(row["matched"] for row in result), elapsed_s=time.perf_counter() - started,
    ))


if __name__ == "__main__":
    from m2_run import execute

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--presentation", required=True, type=Path)
    options, rest = parser.parse_known_args()
    import sys

    sys.argv[1:] = rest
    execute(lambda args: run(args, options))
