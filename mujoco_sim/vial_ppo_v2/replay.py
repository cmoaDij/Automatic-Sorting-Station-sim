"""Reproduce one saved policy lane under fresh dynamics before rendering the clip."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vial_task.replay import camera
from .environment import Pick
from .starts import Case


def repeat(env, data, expected):
    env.reset()
    eye = env.eye
    # External review camera only. The wrist has its original calibration.
    center = np.array(env.start.info["slots"][env.start.src]) + [0., 0., .026]
    side = camera(center, .146, 104, -21)
    views = []
    assert len(data["action"]) == expected["length"]
    for step, action in enumerate(data["action"]):
        _, _, term, trunc, info = env.step(action[None], auto_reset=False)
        live = info["history"]
        for key in ("cmds", "ticks", "solves", "judge", "joints", "applied_ctrl", "lift_mm"):
            np.testing.assert_array_equal(live[key][0], data[key][step], err_msg=f"{step} {key}")
        assert bool(term[0] or trunc[0]) == (step+1 == expected["length"])
        eye.renderer.update_scene(eye.data, camera=side)
        views.append(np.hstack((eye.renderer.render(), eye.frames[0])))
    actual, = info["episodes"]
    for key in ("reason", "strict", "length", "hold_ticks", "hold_span_mm", "side_ticks",
                "mask", "lower_hits", "upper_hits", "peak_lift_mm", "final_z_cmd_mm"):
        assert actual[key] == expected[key], (key, actual[key], expected[key])
    return views


def movie(out, label, case, views, data, result):
    short = len(views) < 30
    fps = 5 if short else 15
    cmd = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1280x696", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
           "-threads", "2", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags",
           "+faststart", str(out.with_suffix(".mp4"))]
    title, body, small = [ImageFont.load_default(size=s) for s in (25, 22, 19)]
    mint, sky, amber = "#80EBD1", "#ACCCFF", "#FFCE82"
    source = case.src[0] + "/" + case.src[1:]
    clock = np.cumsum(data["ticks"])/720
    side_ticks = np.cumsum(np.count_nonzero(data["solves"][:, :, 12], axis=1))
    hold_start = np.flatnonzero(data["judge"][:, 2])
    stills = []
    samples = {0, len(views)//2, len(views)-1}
    if len(hold_start):
        samples.add(hold_start[0])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for i, view in enumerate(views):
            frame = Image.new("RGB", (1280, 696), "#102237")
            frame.paste(Image.fromarray(view), (0, 88))
            draw = ImageDraw.Draw(frame)
            draw.text((20, 12), f"{source}    /    MuJoCo Pick PPO    /    {label}", "white", title)
            draw.text((20, 52), f"Handover +{case.height:.2f} mm      X {case.dx:+.3f} mm     Y {case.dy:+.3f} mm", sky, small)
            draw.text((664, 12), "Wrist RGB", mint, title)
            draw.text((664, 52), f"Recorded actions    /    {fps/30:.2f}x speed    /    {clock[i]:.3f} s", sky, small)
            hold = int(data["judge"][i, 2])
            z = data["command_pose"][i, 2]*1000
            gap = data["solves"][:i+1, :, 4].ravel()
            span = np.ptp(gap[-hold:])*1000 if hold else 0.
            action = data["action"][i, 2]
            width = data["joints"][i, 6:8] @ np.array([1000., -1000.])
            draw.text((20, 585), f"Z command  {z:+.2f} mm     Z action  {action:+.3f}     Gap  {width:.3f} mm", "white", body)
            draw.text((664, 585), f"Hold  {hold} / 360 ticks      Vertical span  {span:.3f} mm", mint, body)
            draw.text((20, 636), f"Vial rise  {data['lift_mm'][i]:.3f} mm     Side contact  {side_ticks[i]} ticks", sky, body)
            status = "Loaded hold" if hold else "Policy control"
            if i == len(views)-1:
                status = "Passed retention check" if result["strict"] else result["reason"].replace("_", " ").upper()
            draw.text((664, 636), status, amber, body)
            draw.rectangle((0, 688, 1280*(i+1)/len(views), 696), fill=mint)
            if i in samples:
                stills.append(np.asarray(frame.resize((960, 522))))
            for _ in range(fps+1 if i == len(views)-1 else 1):
                ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Video encoding failed")
    Image.fromarray(np.vstack(stills)).save(out.with_suffix(".jpg"), quality=93)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--lane", required=True, type=int)
    p.add_argument("--out", required=True, type=Path, help="New filename stem")
    p.add_argument("--tips", required=True, choices=["slim"])
    a = p.parse_args()
    started = perf_counter()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".json", ".mp4", ".jpg"):
        if a.out.with_suffix(ext).exists():
            raise FileExistsError(a.out.with_suffix(ext))
    cfg = json.loads((a.folder.parent/"config.json").read_text())["env"]
    episodes = map(json.loads, (a.folder/"episodes.jsonl").read_text().splitlines())
    row, = [r for r in episodes if r["lane"] == a.lane]
    case = Case(**row["case"])
    assert a.tips == cfg["tips"] and row["case"] == cfg["cases"][a.lane]
    with np.load(a.folder/f"lane_{a.lane}.npz") as log:
        data = dict(log)
    env = Pick(1, a.tips, [case], objective=cfg["objective"], horizon=cfg["horizon"])
    try:
        assert env.spec["dynamics"] == cfg["dynamics"] and env.eye.key == cfg["render"]
        views = repeat(env, data, row)
    finally:
        env.close()
    label = f"{a.folder.parent.name} {a.folder.name}   /   {a.lane}"
    movie(a.out, label, case, views, data, row)
    report = dict(source=str(a.folder), lane=a.lane, case=row["case"], tips=a.tips,
                  reason=row["reason"], decisions=row["length"], solves=int(sum(data["ticks"])),
                  exact_solves=True, exact_judge=True, hold_ticks=row["hold_ticks"],
                  hold_span_mm=row["hold_span_mm"], side_ticks=row["side_ticks"],
                  final_z_cmd_mm=row["final_z_cmd_mm"], wall_s=perf_counter()-started)
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
