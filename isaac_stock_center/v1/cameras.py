"""Capture RTX RGB on the live stage without advancing the physical clock."""

import json
from hashlib import sha256
from time import time_ns

import numpy as np
import omni.replicator.core as rep
import station
from PIL import Image
from pxr import Gf, UsdGeom

TOP = "/World/Cameras/TopCamera"


def review_camera(stage, name, eye, aim):
    camera = UsdGeom.Camera.Define(stage, "/World/Cameras/" + name)
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim), Gf.Vec3d(0, 0, 1)).GetInverse()
    camera.MakeMatrixXform().Set(transform)
    camera.CreateFocalLengthAttr(18 if name == "SideReview" else 25)
    camera.CreateHorizontalApertureAttr(36)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20))
    return str(camera.GetPath())


def capture(world, output):
    stage = world.stage
    shots = {
        "front": (
            review_camera(stage, "FrontReview", (0.91, -1.37, 1.63), (0.30, 0.08, 1.02)),
            (1280, 720),
        ),
        "side": (
            review_camera(stage, "SideReview", (0.975, -0.037, 1.22), (0.222, 0.095, 1.025)),
            (1280, 720),
        ),
        "overhead": ("/World/Cameras/Overhead", (960, 720)),
        "wrist": (station.WRIST, (640, 480)),
        "SideD415": (station.SIDE, (1280, 720)),
    }
    if stage.GetPrimAtPath(TOP):
        shots["TopCamera"] = (TOP, (640, 480))
    start = world.current_time_step_index
    views = {}
    for key, (path, size) in shots.items():
        product = rep.create.render_product(path, size)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach([product.path])
        views[key] = (product, rgb)
    for _ in range(12):
        world.render()
    rows = []
    for name, (product, sensor) in views.items():
        raw = sensor.get_data()
        path, size = shots[name]
        if not isinstance(raw, np.ndarray) or raw.ndim != 3 or raw.shape[:2] != size[::-1]:
            raise RuntimeError(f"Missing RTX buffer for {path}")
        frame = np.ascontiguousarray(raw[:, :, :3])
        if not np.ptp(frame):
            raise RuntimeError(f"Flat RGB frame for {path}")
        digest = sha256(frame.tobytes()).hexdigest()
        Image.fromarray(frame).save(output / (name + ".png"))
        rows.append(
            {
                "name": name,
                "path": path,
                "size": size,
                "step": start,
                "simulation_s": world.current_time,
                "time_ns": time_ns(),
                "sha256_pixels": digest,
                "mean_rgb": frame.mean(axis=(0, 1)).tolist(),
            }
        )
        print("RGB", name, frame.shape, digest[:10])
    if len({r["sha256_pixels"] for r in rows}) != len(shots) or world.current_time_step_index != start:
        raise RuntimeError("Duplicated RGB buffer or unintended physics advance")
    (output / "frames.json").write_text(json.dumps(rows, indent=2))
    # Keep the shared SyntheticData graph alive until Kit unloads the stage.
    return views
