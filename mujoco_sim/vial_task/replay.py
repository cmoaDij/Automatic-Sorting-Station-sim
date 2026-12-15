"""Render recorded states offline. Blue marks the payload on the replay model only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .model import INVENTORIES, SCENE, SLIM_ASSET, model_for

PHASES = {
    "settle": "At pregrasp", "descent": "Approaching", "pause": "At grasp height",
    "clamp": "Closing jaws", "close": "Checking grip", "lift": "Lifting",
    "hold": "Holding clear", "rise": "Clearing caps", "travel": "Moving across",
    "brake": "At destination", "entry": "Aligning", "align": "Above opening",
    "insert": "Inserting", "fine": "Final alignment", "seat": "Seating",
    "support": "Checking support", "opening": "Opening jaws", "withdraw": "Withdrawing",
    "settle_out": "Settling", "dwell": "Checking seat",
}


def camera(center, distance, azimuth, elevation):
    cam = mj.MjvCamera()
    cam.lookat[:] = center
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def render(folder):
    folder = Path(folder)
    report = json.loads((folder/"report.json").read_text())
    trace = json.loads((folder/"trace.json").read_text())
    states = np.load(folder/"states.npz")["qpos"]
    dest = folder/"transfer.mp4"
    if dest.exists():
        raise FileExistsError(dest)
    if sha256((SCENE/"station.xml").read_bytes()).hexdigest() != report["inputs"]["station.xml"]:
        raise ValueError("Scene changed since the recorded run")
    tips = report.get("tips", "stock")
    if tips == "slim" and sha256(SLIM_ASSET.read_bytes()).hexdigest() != report["inputs"][SLIM_ASSET.name]:
        raise ValueError("Finger geometry changed since the recorded run")
    m, _ = model_for(report["stock"], visual=True, tips=tips)
    d = mj.MjData(m)
    m.geom("tube0_Cap").rgba[:] = [.01, .67, 1., 1.]
    m.vis.quality.offsamples = 2
    wide = camera([.232, -.052, .917], .462, 124, -39)
    close = camera([0, 0, 0], .136, 104, -27)
    rate = report["observation_hz"]
    encoder = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x720", "-r", str(rate), "-i", "pipe:0", "-an", "-vcodec", "libx264",
               "-threads", "4", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
    frame = Image.new("RGB", (1280, 720), "#101a25")
    draw = ImageDraw.Draw(frame)
    title, value, label = [ImageFont.load_default(size=n) for n in (30, 22, 15)]
    blue, white = "#67d6ff", "#f8fafc"
    src, dst = (report[k][0] + "/" + report[k][1:] for k in ("source", "destination"))
    draw.text((26, 20), f"Vial transfer     {src}   to   {dst}", font=title, fill=white)
    draw.text((765, 25), f"M2   /   {INVENTORIES[report['stock']]} vials   /   {report['physics_hz']} Hz",
              font=value, fill=white, anchor="rt")
    draw.ellipse((833, 30, 846, 43), fill=blue)
    draw.text((860, 26), "Blue cap marks the tracked vial", font=value, fill=white)
    with mj.Renderer(m, 552, 788, max_geom=3500) as left, \
         mj.Renderer(m, 552, 488, max_geom=3500) as right, \
         subprocess.Popen(encoder, stdin=subprocess.PIPE) as ff:
        for idx, (q, row) in enumerate(zip(states, trace, strict=True)):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            close.lookat[:] = d.body("vial_0").xpos + [0, 0, .029]
            for r, cam, origin in ((left, wide, (0, 72)), (right, close, (792, 72))):
                r.update_scene(d, camera=cam)
                frame.paste(Image.fromarray(r.render()), origin)
            draw.rectangle((0, 624, 1280, 720), fill="#101a25")
            draw.rectangle((0, 624, 1280*(idx+1)/len(trace), 627), fill=blue)
            pads = "   /   ".join(f"{n:.3f}" for n in row["pad_n"])
            height = 1000 * (row["bottom_m"][2] - trace[0]["bottom_m"][2])
            for x, key, text in ((26, "SIMULATION TIME", f"{row['time_s']:05.2f} s"),
                                  (245, "MOTION", PHASES[row["phase"]]),
                                  (559, "PAD LOADS   /   N", pads),
                                  (860, "VIAL RISE", f"{height:z.2f} mm"),
                                  (1083, "FLOOR CONTACT", row["support_rack"] or "In air")):
                draw.text((x, 648), key, font=label, fill=blue)
                draw.text((x, 671), text, font=value, fill=white)
            ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Video encoding failed")
    print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    render(parser.parse_args().run)
