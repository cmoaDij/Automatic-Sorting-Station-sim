"""Render a continuous common-pose development recording with the actor handoff marked."""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from vial_task.model import model_for
from vial_task.replay import camera


def render(folder, tips, out):
    pre = np.load(folder/"approach.npz")["qpos"]
    policy = folder/"policy"
    log = np.load(policy/"states.npz")
    report = json.loads((policy/"report.json").read_text())
    assert report["env"]["tips"] == tips
    model, key = model_for("dense",visual=True,tips=tips)
    assert key == report["env"]["render"]
    data = mj.MjData(model)
    poses = np.concatenate((pre,log["qpos"]))
    wide = camera([.22,-.05,.972], .61,116,-33)
    close = camera([.129,-.056,.90], .144,104,-21)
    ffmpeg = ["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1280x640",
              "-r","15","-i","-","-an","-c:v","libx264","-threads","3","-crf","17","-pix_fmt",
              "yuv420p","-movflags","+faststart",str(out)]
    title, text = [ImageFont.load_default(size=n) for n in (25,20)]
    mint, blue, bg = "#83ead4", "#a5c8ff", "#0f2132"
    with mj.Renderer(model,480,640,max_geom=3500) as renderer, subprocess.Popen(ffmpeg,stdin=subprocess.PIPE) as ff:
        for i, pose in enumerate(poses):
            step = i-len(pre)
            data.qpos[:] = pose
            mj.mj_fwdKinematics(model,data)
            frame = Image.new("RGB",(1280,640),bg)
            draw = ImageDraw.Draw(frame)
            for x,cam in [(0,wide if step<0 else close),(640,"wrist")]:
                renderer.update_scene(data,camera=cam)
                frame.paste(Image.fromarray(renderer.render()),(x,62))
            color = mint if step>=0 else blue
            draw.text((20,17),"Piper-X     /     Pick A/F5",font=title,fill="white")
            draw.text((662,17),"Wrist RGB",font=title,fill="white")
            draw.text((1258,21),"MuJoCo    /    0.5x speed",anchor="rt",fill=blue,font=text)
            if step<0:
                mode = "01    /    Scripted approach"
                desc = "Shared survey pose    /    199 free vials" if i<7 else "RGB localization and joint-space approach"
                if i>=len(pre)-16:
                    desc = "Near-view registration and open-jaw descent" if (folder/"near.png").exists() else "Open-jaw descent"
            else:
                mode = "02    /    RGB Pick PPO"
                height = log["lift_mm"][step]
                hold = int(log["judge"][step,2])
                desc = f"Rise   {height:.2f} mm       /       Loaded hold   {hold} of 360 ticks"
                if i==len(poses)-1:
                    status = "Strict pick passed" if report["strict"] else report["reason"].upper()
                    desc = status+"       /       "+desc
            draw.text((20,558),mode,font=title,fill=color)
            draw.text((1258,562),desc,font=text,anchor="rt",fill="white")
            draw.text((20,596),f"Simulation    {(i+1)/30:.2f} s",font=text,fill=blue)
            draw.text((1258,596),"Checkpoint 018    /    30 Hz policy    /    120 Hz control    /    720 Hz physics",font=text,anchor="rt",fill=blue)
            draw.rectangle((0,634,(i+1)*1280/len(poses),640),fill=color)
            for _ in range(20 if i==len(poses)-1 else 1):
                ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Encoding failed")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips", required=True, choices=["slim"])
    p.add_argument("folder",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    render(a.folder,a.tips,a.out)
