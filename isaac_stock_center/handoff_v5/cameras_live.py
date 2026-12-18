"""RTX recording with per-frame simulation timestamps and wrist view matrices."""

import json
import subprocess
from hashlib import sha256
from time import time_ns

import numpy as np
import omni.replicator.core as rep
import station
from PIL import Image
from pxr import Gf, UsdGeom


def review_camera(stage, name, eye, aim):
    camera = UsdGeom.Camera.Define(stage, "/World/Cameras/" + name)
    transform = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*aim), Gf.Vec3d(0, 0, 1)).GetInverse()
    camera.MakeMatrixXform().Set(transform)
    camera.CreateFocalLengthAttr(18.5)
    camera.CreateHorizontalApertureAttr(36)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20))
    return str(camera.GetPath())


class Recorder:
    def __init__(self, rig, output):
        self.rig, self.output = rig, output
        self.world = world = rig.world
        detail = review_camera(world.stage, "TransferReview", (0.23, -0.24, 1.016), (0.23, -0.056, 0.916))
        self.views = {}
        self.latest = {}
        for name, path, size in (
            ("SideD415", station.SIDE, (640, 480)),
            ("wrist", station.WRIST, (640, 480)),
            ("detail", detail, (1280, 720)),
        ):
            product = rep.create.render_product(path, size)
            annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            annotator.attach([product.path])
            params = rep.AnnotatorRegistry.get_annotator("CameraParams")
            params.attach([product.path])
            self.views[name] = (product, annotator, params, size)
        for _ in range(10):
            world.render()
        self.encoders = {}
        self.frames = 0
        self.hashes = {}
        self.metadata = (output / "frames.jsonl").open("x", buffering=1)
        self.snapshots = set()

    def encode(self, name, size, rgb):
        if name not in self.encoders:
            cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-video_size",
                f"{size[0]}x{size[1]}",
                "-r",
                "30",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "veryfast",
                "-threads",
                "3",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output / (name + ".mp4")),
            ]
            self.encoders[name] = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.encoders[name].stdin.write(rgb.tobytes())

    def render(self, phase, snapshot=False):
        rig = self.rig
        step = rig.step
        rig.world.render()
        if rig.world.current_time_step_index != step:
            raise RuntimeError("RTX advanced the physics timeline")
        record = {
            "index": self.frames,
            "step": step,
            "simulation_s": rig.world.current_time,
            "phase": phase,
            "time_ns": time_ns(),
            "world_from_wrist": (rig.flange[0] @ rig.plan.wrist_tf).tolist(),
            "cameras": {},
        }
        for name, (product, sensor, params, size) in self.views.items():
            raw = sensor.get_data()
            if not isinstance(raw, np.ndarray) or raw.ndim != 3 or raw.shape[:2] != size[::-1]:
                raise RuntimeError(f"Missing {name} at {step}")
            rgb = np.ascontiguousarray(raw[:, :, :3])
            digest = sha256(rgb).hexdigest()
            if not np.ptp(rgb):
                raise RuntimeError(f"Flat {name} at {step}")
            data = params.get_data()
            frame = {
                "sha256_pixels": digest,
                "repeated": digest == self.hashes.get(name),
                "view": np.asarray(data["cameraViewTransform"]).reshape(4, 4).tolist(),
                "projection": np.asarray(data["cameraProjection"]).reshape(4, 4).tolist(),
            }
            record["cameras"][name] = frame
            self.hashes[name] = digest
            self.rgb_step = step
            if name in ("wrist","SideD415"):
                self.latest[name] = rgb.copy()
            if name=="wrist":
                self.projection = frame["projection"]
            self.encode(name, size, rgb)
            if snapshot or phase not in self.snapshots:
                Image.fromarray(rgb).save(self.output / f"{step:05d}_{phase}_{name}.png")
        self.snapshots.add(phase)
        print(json.dumps(record, allow_nan=False), file=self.metadata)
        self.frames += 1

    def finish(self):
        self.metadata.close()
        for encoder in self.encoders.values():
            encoder.stdin.close()
        failed = [name for name, encoder in self.encoders.items() if encoder.wait()]
        if failed:
            raise RuntimeError(f"Encoder failed for {failed}")
