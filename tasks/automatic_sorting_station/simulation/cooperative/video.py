"""Render and encode the cooperative trial's overview, detail and wrist views."""

import shutil
import subprocess

import cv2
import numpy as np
import omni.replicator.core as rep
from motion import MotionError

from . import FPS


class BoxVideo:
    def __init__(self, world, output, wrist_paths):
        self.cameras = []
        self.encoder = None
        self.frames = 0
        self.log = (output / "ffmpeg.log").open("wb")
        try:
            exe = shutil.which("ffmpeg")
            if exe is None:
                raise MotionError("FFmpeg is required for --video.")
            for path, size in (
                ("/World/Cameras/DualArmOverview", (960, 720)),
                ("/World/Cameras/CooperativeLidDetail", (480, 360)),
                ("/World/Cameras/CooperativeGripDetail", (480, 360)),
                (wrist_paths[0], (480, 360)),
                (wrist_paths[1], (480, 360)),
            ):
                product = rep.create.render_product(path, size)
                rgb = rep.AnnotatorRegistry.get_annotator("rgb")
                rgb.attach([product.path])
                self.cameras.append((product, rgb, size))
            for _ in range(22):
                world.render()
            self.encoder = subprocess.Popen(
                [
                    exe,
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "bgr24",
                    "-video_size",
                    "1440x1080",
                    "-framerate",
                    str(FPS),
                    "-i",
                    "-",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "4",
                    "-g",
                    str(FPS * 2),
                    "-movflags",
                    "+frag_keyframe+empty_moov+default_base_moof",
                    str(output / "box_transfer.mp4"),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self.log,
            )
        except BaseException:
            self.close()
            raise

    def append(self, *, phase, caption, subcaption, side_image, lid_angle, last_lid_force,
               squeeze, height_from_start, payload_mass):
        canvas = np.full((1080, 1440, 3), (25, 27, 31), dtype=np.uint8)
        lid_phase = phase in {"approach", "push_lid", "settle_lid"}
        for index, (_, camera, size) in enumerate(self.cameras):
            if index in (1, 2) and (lid_phase != (index == 1)):
                continue
            rgba = camera.get_data()
            if not isinstance(rgba, np.ndarray) or rgba.shape[:2] != size[::-1]:
                raise MotionError("A recording camera returned an invalid frame.")
            image = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
            if index == 0:
                if side_image is not None:
                    image = np.full((720, 960, 3), (25, 27, 31), dtype=np.uint8)
                    image[90:630] = cv2.resize(side_image, (960, 540), interpolation=cv2.INTER_AREA)
                canvas[:720, :960] = image
            elif index < 3:
                canvas[:360, 960:] = image
            else:
                row = (index - 2) * 360
                canvas[row : row + 360, 960:] = image
                canvas[row : row + 35, 960:] = (canvas[row : row + 35, 960:] * 0.22).astype(np.uint8)
        canvas[:70, :960] = (canvas[:70, :960] * 0.23).astype(np.uint8)

        def text(value, point, size=0.66, color=(228, 235, 240)):
            cv2.putText(canvas, value, point, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

        text("PIPER-X  |  COOPERATIVE BOX HANDLING", (20, 27), 0.65)
        text(caption, (20, 57), 0.83)
        text("PRIMARY D435 WRIST", (979, 386))
        text("OPPOSITE D435 WRIST", (979, 746))
        text(f"Lid angle             {lid_angle:6.1f} deg", (30, 770), 0.74)
        if phase in {"approach", "push_lid"}:
            text(f"Finger force         {last_lid_force:5.2f} N", (30, 815), 0.74)
            text(
                "CONTACT" if last_lid_force >= 0.008 else "Approaching the cover",
                (30, 860),
                0.75,
                (144, 218, 169) if last_lid_force >= 0.008 else (210, 215, 220),
            )
        else:
            text(f"Squeeze             {squeeze[0]:4.1f} N / {squeeze[1]:4.1f} N", (30, 815), 0.74)
            text(f"Height from start    {1000 * height_from_start:5.1f} mm", (30, 860), 0.74)
        text(f"Loaded mass         {1000 * payload_mass:.0f} g", (30, 905), 0.74)
        text(subcaption, (30, 958), 0.62)
        self.encoder.stdin.write(canvas.tobytes())
        self.frames += 1

    def close(self):
        try:
            if self.encoder is not None:
                self.encoder.stdin.close()
                if self.encoder.wait(timeout=40) != 0:
                    raise MotionError("FFmpeg could not finish the recording.")
        finally:
            self.log.close()
            for product, rgb, _ in reversed(self.cameras):
                rgb.detach([product.path])
                product.destroy()
