"""Render the verified A/G3 to B/G3 capture. Both cameras are external observers."""
import argparse
from contextlib import contextmanager, closing
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import time

import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vial_ppo_stock_v1.reader import Reader
from .observer import detail, station


FONT_DIR = Path(mj.__file__).parent / "experimental/studio/assets"
WIDE = (1920, 1440)
MOVIE = (1920, 1080)
PANEL = 952
LEFT = 1184
RIGHT = 728
FPS = 60
INK = (13, 25, 37)
WHITE = (246, 249, 253)
MUTED = (159, 177, 193)
MINT = (99, 233, 193)
# Lift the dark finishes of the gripper and reader in the spectator views.
TONE = np.rint(255 * np.linspace(0., 1., 256)**.84).astype(np.uint8)


@lru_cache
def font(size, weight=600):
    f = ImageFont.truetype(str(FONT_DIR / "AtkinsonHyperlegibleNext[wght].ttf"), size)
    f.set_variation_by_axes([weight])
    return f


def chapters(r):
    """Control-boundary indices in this order, including the exact observation and receipt."""
    assert r["source"] == "AG3" and r["destination"] == "BG3" and r["success"]
    assert r["scan"]["first"] and r["scan"]["decoded"] == r["printed"]
    return [
        (0, 0, "Grasp the vial in rack A, slot G3"),
        (245, 0, "Lift the vial out of the rack"),
        (465, 1, "Move under the overhead camera"),
        (1233, 1, "Rotate the wrist for inspection"),
        (1556, 1, "Raise and tilt the vial toward the overhead camera"),
        (r["inspect_step"] // 6, 1, "Label located   /   Return the vial upright"),
        (2180, 2, "Turn the label toward the scanner"),
        (r["aligned_step"] // 6, 3, "Lower the vial into reading position"),
        (r["scan"]["step"] // 6, 3, "First read successful   /   Reset the wrist"),
        (3090, 4, "Carry the vial to rack B"),
        (3514, 4, "Lower the vial into slot G3"),
        (3842, 4, "Release the vial and retract the gripper"),
        (4020, 4, "Vial seated in rack B, slot G3"),
    ]


@lru_cache
def strip(stage, message, receipt):
    im = Image.new("RGB", (MOVIE[0], MOVIE[1]-PANEL), INK)
    dr = ImageDraw.Draw(im)
    for i, (label, x) in enumerate(zip(("PICK", "INSPECT", "ALIGN", "SCAN", "PLACE"),
                                       (40, 180, 367, 528, 677))):
        color = MINT if i == stage else MUTED
        dr.text((x, 39), f"0{i+1}  {label}", font=font(24, 730), anchor="lm", fill=color)
    dr.text((39, 87), message, font=font(43, 610), anchor="lm", fill=WHITE)
    dr.line((1190, 29, 1190, 104), fill=(56, 73, 88), width=2)
    dr.text((1230, 39), "SIMULATION    /    A-G3   TO   B-G3", font=font(23, 650),
            anchor="lm", fill=MUTED)
    dr.text((1230, 86), "Read confirmed   /   "+receipt if receipt else "Third-person replay",
            font=font(32), anchor="lm", fill=MINT if receipt else WHITE)
    return im


def timeline(k, events, last, r):
    _, stage, message = next(c for c in reversed(events) if c[0] <= k)
    receipt = r["scan"]["decoded"] if k*6 >= r["scan"]["step"] else ""
    im = strip(stage, message, receipt).copy()
    dr = ImageDraw.Draw(im)
    dr.rectangle((0, 0, MOVIE[0]-1, 4), fill=(56, 73, 88))
    dr.rectangle((0, 0, round((MOVIE[0]-1)*k/last), 4), fill=MINT)
    dr.text((1878, 66), f"{k/120:05.2f} s", font=clock_font(), anchor="rm", fill=WHITE)
    return im


@lru_cache
def clock_font():
    return ImageFont.truetype(str(FONT_DIR / "AtkinsonHyperlegibleMono-Regular.ttf"), 40)


def light(model):
    # Only this offline copy is lit for presentation. No policy observes these renders.
    model.vis.global_.offwidth, model.vis.global_.offheight = WIDE
    model.vis.quality.shadowsize = 4096
    model.vis.map.znear = .003
    model.vis.headlight.ambient[:] = [.49, .51, .55]
    model.vis.headlight.diffuse[:] = [.29, .29, .29]
    model.vis.headlight.specular[:] = [.08, .08, .08]
    model.light_pos[0] = [-.12, -.01, 2.15]
    model.light_dir[0] = [.295, -.135, -.945]
    model.light_type[0] = mj.mjtLightType.mjLIGHT_DIRECTIONAL
    model.light_castshadow[0] = True
    model.light_diffuse[0] = [.42, .415, .39]
    model.light_specular[0] = [.23, .23, .22]
    model.vis.map.shadowscale = 1.


@contextmanager
def h264(path, size):
    command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-n", "-f", "rawvideo",
        "-pix_fmt", "rgb24", "-s", "%dx%d" % size, "-r", str(FPS), "-i", "-",
        "-an", "-c:v", "libx264", "-threads", "5", "-preset", "fast", "-crf", "16",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as p:
        yield p.stdin
        p.stdin.close()
        if p.wait():
            raise subprocess.CalledProcessError(p.returncode, command)


def frames(r, q, indices):
    events = chapters(r)
    canvas = np.full((MOVIE[1], MOVIE[0], 3), INK, np.uint8)
    with closing(Reader(r["printed"])) as view:
        view.install(r["angle_deg"])
        m, d = view.model, view.data
        light(m)
        vial = m.body("vial_0").id
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)

        def render(eye, pose):
            look, cam.azimuth, el, cam.distance, fov = pose
            cam.elevation = -el
            cam.lookat[:] = look
            m.vis.global_.fovy = fov
            eye.update_scene(d, camera=cam)
            return cv2.LUT(eye.render(), TONE)

        with mj.Renderer(m, WIDE[1], WIDE[0], max_geom=3800) as wide, \
                mj.Renderer(m, PANEL, RIGHT, max_geom=3800) as close:
            for k in indices:
                d.qpos[:] = q[k]
                mj.mj_fwdKinematics(m, d)
                raw = render(wide, station())
                margin = round((WIDE[0]-LEFT*WIDE[1]/PANEL)/2)
                canvas[:PANEL, :LEFT] = cv2.resize(
                    raw[:, margin:-margin], (LEFT, PANEL), interpolation=cv2.INTER_AREA)
                pose = detail(k/120, d.xpos[vial], d.xmat[vial].reshape(3, 3)[:, 2])
                canvas[:PANEL, -RIGHT:] = render(close, pose)
                canvas[PANEL:] = np.asarray(timeline(k, events, len(q)-1, r))
                yield k, raw, canvas


def main(folder, output, preview):
    r = json.loads((folder / "report.json").read_text())
    q = np.load(folder / "motion_120hz.npz")["qpos"]
    check = json.loads((folder / "replay_check.json").read_text())
    assert check["exact_reference"] and check["hz"] == 120 and len(q) == 4100
    output.mkdir(parents=True, exist_ok=False)
    if preview:
        for k, _, im in frames(r, q, [0, 271, 972, 1867, 2358, 2791, 3668, 4099]):
            Image.fromarray(im).save(output / f"preview_{k}.jpg", quality=95)
        return

    # Keep both endpoints. Odd samples include the exact inspection and first read.
    samples = [0, *range(3, len(q), 2)]
    assert {check["inspection"], check["read"], len(q)-1}.issubset(samples)
    start = time.monotonic()
    with h264(output / "AG3_BG3_external.mp4", MOVIE) as pair, \
            h264(output / "AG3_BG3_fixed.mp4", WIDE) as clean:
        for index, (k, raw, canvas) in enumerate(frames(r, q, samples)):
            pair.write(canvas)
            clean.write(raw)
            if index % 120 == 0 or index == len(samples)-1:
                print(f"{index+1}/{len(samples)}  state={k}  elapsed={time.monotonic()-start:.1f}s")
    record = dict(source=str(folder), fps=FPS, frames=len(samples),
                  inspection_frame=samples.index(check["inspection"]),
                  receipt_frame=samples.index(check["read"]), chapters_120hz=chapters(r),
                  receipt=r["scan"]["decoded"], camera_inputs=["external fixed", "external tracking"])
    (output / "video.json").write_text(json.dumps(record, indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("capture", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    main(a.capture, a.output, a.preview)
