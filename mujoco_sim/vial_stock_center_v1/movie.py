"""Offline review of the recorded stock-finger run. No dynamics or policy steps."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vial_task.model import INVENTORIES, inputs
from vial_task.replay import PHASES, camera
from .station import HINGES, visual_model

MOTION = PHASES | {"approach": "From survey pose"}


def frames(report, trace, states, selected):
    """Show the whole station and a payload-following review camera."""
    m, _ = visual_model(report["lid_deg"])
    m.vis.quality.offsamples = 2
    d = mj.MjData(m)
    joints = [m.joint(name) for name in HINGES]
    closed = np.rad2deg([j.range[1] for j in joints])

    overview = camera([.230, -.034, .912], .451, 122, -33)
    detail = camera([0, 0, 0], .135, 117, -26)
    white, accent, ink = "#f7fbff", "#7ee6d3", "#0e1d2b"
    title, body, label = (ImageFont.load_default(size=n) for n in (31, 22, 16))
    src, dst = (key[:1] + "/" + key[1:] for key in (report["source"], report["destination"]))
    image = Image.new("RGB", (1280, 720), ink)
    draw = ImageDraw.Draw(image)
    draw.text((24, 18), f"{src}   to   {dst}", white, title)
    draw.text((352, 24), f"Stock gripper    /    {report['lid_deg']:g} deg lids", accent, body)
    draw.text((1256, 24), f"MuJoCo    /    {INVENTORIES[report['stock']]} vials    /    "
              f"{report['physics_hz']} Hz", white, body, anchor="rt")

    with mj.Renderer(m, 552, 788, max_geom=3500) as wide, \
         mj.Renderer(m, 552, 488, max_geom=3500) as close:
        for i in selected:
            row = trace[i]
            d.qpos[:] = states[i]
            mj.mj_fwdKinematics(m, d)
            bottom = d.body("vial_0").xpos
            np.testing.assert_allclose(bottom, row["bottom_m"], rtol=0, atol=1e-10)
            detail.lookat[:] = bottom + [0., 0., .033]
            for renderer, view, x in ((wide, overview, 0), (close, detail, 792)):
                renderer.update_scene(d, camera=view)
                image.paste(Image.fromarray(renderer.render()), (x, 72))

            opened = closed - np.rad2deg([d.qpos[j.qposadr[0]] for j in joints])
            rise = (bottom[2] - trace[0]["bottom_m"][2]) * 1000
            draw.rectangle((0, 624, 1279, 719), fill=ink)
            draw.rectangle((0, 624, 1280*(i+1)/len(trace), 627), fill=accent)
            motion = MOTION[row["phase"]]
            if i == len(trace)-1:
                motion = "Stage verified" if report["success"] else "Stopped"
                if report["success"] and report["until"] == "place":
                    motion = "Placement verified"
            for x, heading, val in (
                    (24, "SIM TIME", f"{row['time_s']:.2f} s"),
                    (184, "MOTION", motion),
                    (477, "VIAL RISE", f"{rise:z.2f} mm"),
                    (688, "PAD LOADS   /   N", "   /   ".join(f"{v:.2f}" for v in row["pad_n"])),
                    (900, "SUPPORT", row["support_rack"] or "In air"),
                    (1050, "LIDS A / B   /   DEG", f"{opened[0]:.2f}   /   {opened[1]:.2f}")):
                draw.text((x, 644), heading, accent, label)
                draw.text((x, 670), val, white, body)
            yield image


def render(folder, tips):
    start = perf_counter()
    report = json.loads((folder/"report.json").read_text())
    trace = json.loads((folder/"trace.json").read_text())
    states = np.load(folder/"states.npz")["qpos"]
    if report["tips"] != tips or inputs(tips)["station.xml"] != report["inputs"]["station.xml"]:
        raise ValueError("The recorded tool or scene differs from this checkout")
    if not trace or len(trace) != len(states):
        raise ValueError("A synchronized nonempty recording is required")
    path, montage = folder/"transfer.mp4", folder/"transfer.jpg"
    if path.exists() or montage.exists():
        raise FileExistsError("This recording already has a replay")
    last = {r["phase"]:i for i,r in enumerate(trace)}
    snapshots = sorted({0, len(trace)-1} | {last[p] for p in ("hold", "support") if p in last})
    rows = []
    args = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", "1280x720", "-r", str(report["observation_hz"]), "-i", "-", "-an",
            "-c:v", "libx264", "-threads", "3", "-crf", "17", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as ff:
        for i, frame in enumerate(frames(report, trace, states, range(len(states)))):
            if i in snapshots:
                rows.append(np.asarray(frame.resize((960, 540), Image.Resampling.LANCZOS)))
            ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("FFmpeg did not finish encoding")
    Image.fromarray(np.vstack(rows)).save(montage, quality=94)
    print(f"{path}   {len(trace)} frames   {perf_counter()-start:.2f} wall s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tips", required=True, choices=["stock"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    render(args.folder, args.tips)
