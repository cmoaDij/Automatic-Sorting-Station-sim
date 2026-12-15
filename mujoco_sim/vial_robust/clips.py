"""Offline slow-motion failure clips. Use the last solved pose even between 30 Hz frames."""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vial_task.model import model_for, inputs
from vial_task.replay import camera


def clip(case, m, d, renderer, expected):
    review = (case/"diagnostic.json").is_file()
    folder = case if review else case / "result"
    source = case.parents[1]/case.name/"result" if review else folder
    r = json.loads((source/"report.json").read_text())
    if review:
        # Never present a diagnostic completion as a task pass.
        r.pop("failure")
        r.update(json.loads((case/"diagnostic.json").read_text()))
    completed = r["diagnostic_finished"] if review else r["success"]
    if completed and r["until"] != "place":
        raise ValueError("A positive placement clip requires a full placement")
    if r["tips"] != "slim" or expected != r["inputs"]:
        raise ValueError("Render inputs differ from the trial")
    trace = json.loads((folder/"trace.json").read_text())
    with np.load(folder/"states.npz") as data:
        pairs = list(zip(trace, data["qpos"], strict=True))
        if not completed:
            pairs = [(row, q) for row, q in pairs if row["step"] < r["steps"]]
            pairs.append((r["sample"], data["last"]))
    if completed:
        pairs = [(row, q) for row, q in pairs if row["phase"] in ("insert", "fine", "seat", "support", "opening", "withdraw")][::2]
    else:
        pairs = pairs[-32:]
    place = r["stages"]["carry"] is True
    slot = r["destination" if place else "source"]
    mouth = np.asarray(r["mouths_m"][slot])
    cam = camera(mouth + [0, 0, .010], .085, 46 if slot.endswith("1") else 118, -31)
    title, label, small = [ImageFont.load_default(size=n) for n in (23, 18, 15)]
    white, blue, orange = "#edf4fc", "#68d6ff", "#ffad75"
    dest = case / "motion.mp4"
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "960x504", "-r", "12", "-i", "-", "-an", "-c:v", "libx264",
               "-threads", "3", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dest)]
    cfg = r["settings"]
    lines = []
    for key in ("pick_mm", "place_mm"):
        x, y = cfg[key]
        if x or y:
            lines.append(f"{key[:-3].title()} XY   {x:+.2f}   {y:+.2f} mm")
    if cfg["rack"]:
        x, y, yaw = cfg["rack_pose"]
        lines.append(f"Rack {cfg['rack']}   {x:+.2f}   {y:+.2f} mm   {yaw:+.2f} deg")
    if cfg["tilt_deg"] or cfg["axis_deg"]:
        lines.append(f"Reset / axis    {cfg['tilt_deg']:+.2f} / {cfg['axis_deg']:+.2f} deg")
    if cfg["inset_mm"]:
        lines.append(f"Pick inset    {cfg['inset_mm']:.2f} mm")
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ff:
        for idx, (row, q) in enumerate(pairs):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera=cam)
            frame = Image.new("RGB", (960, 504), "#101f31")
            draw = ImageDraw.Draw(frame)
            frame.paste(Image.fromarray(renderer.render()), (0, 54))
            draw.text((18, 14), f"M2    {r['source']}  to  {r['destination']}     /     {case.name}", font=title, fill=white)
            draw.text((944, 16), f"MuJoCo   {r['physics_hz']} Hz    |    replay", font=label, fill=blue, anchor="rt")
            draw.text((654, 76), f"{row['phase'].upper()}     {row['time_s']:.3f} s", font=title, fill=white)
            draw.text((654, 112), f"Step {row['step']}    /    {r['steps']}", font=label, fill=blue)
            for j, text in enumerate(lines):
                draw.text((654, 150+25*j), text, font=small, fill=white)
            delta = 1000*(np.asarray(row["bottom_m"])-mouth)
            draw.text((654, 219), f"Base vs {slot} at reset   /   mm", font=small, fill=blue)
            draw.text((654, 247), f"X {delta[0]:+.3f}   Y {delta[1]:+.3f}", font=label, fill=white)
            draw.text((654, 276), f"Z {delta[2]:+.3f}   tilt {row['tilt_deg']:.3f} deg", font=label, fill=white)
            draw.text((654, 307), f"Jaw travel   {row['width_mm']:.3f} mm", font=label, fill=white)
            failed = not r["success"]
            draw.line([(650, 350), (946, 350)], fill="#41647d")
            verdict = "REVIEW  /  STRICT FAIL" if review else "STRICT STOP" if failed else "STRICT PASS"
            draw.text((654, 366), verdict, font=label, fill=orange if failed else blue)
            draw.text((654, 395), r.get("failure", "20 supported samples").split(":")[0].replace("_", " "), font=label, fill=white)
            kind = " / ".join(k.replace("_", " ") for k in r["contacts"])
            draw.text((654, 424), kind or "No logged side contact", font=small, fill=white)
            draw.text((654, 460), "Blue cap    /    green fingers", font=small, fill=blue)
            draw.rectangle((0, 500, 960*(idx+1)/len(pairs), 504), fill=blue)
            ff.stdin.write(frame.tobytes())
            if idx == len(pairs)-1:
                # Hold the diagnostic frame, with no fabricated continuation.
                for _ in range(14):
                    ff.stdin.write(frame.tobytes())
                frame.save(case/"last.jpg", quality=92)
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Encoder failed")
    print(dest, len(pairs)+14, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    cases = parser.parse_args().cases
    m, _ = model_for("dense", visual=True, tips="slim")
    d = mj.MjData(m)
    expected = inputs("slim")
    m.vis.quality.offsamples = 2
    m.vis.map.znear = .0008
    m.geom("tube0_Cap").rgba[:] = [.01, .7, 1., 1.]
    for i in range(m.ngeom):
        g = m.geom(i)
        if g.name.startswith("Robot_gripper_link") and ("Slim_rib" in g.name or "Slim_bridge" in g.name):
            g.rgba[:] = [.64, .99, .67, 1.]
            g.matid[:] = -1
    with mj.Renderer(m, 446, 634, max_geom=3500) as renderer:
        for case in cases:
            clip(case, m, d, renderer, expected)


if __name__ == "__main__":
    main()
