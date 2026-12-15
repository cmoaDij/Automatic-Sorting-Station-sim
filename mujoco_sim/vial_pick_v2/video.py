"""Unmarked two-view replay of a completed common-view order."""
import argparse
import json
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vial_task.model import inputs, model_for
from vial_task.replay import camera
from pathlib import Path


def render(case, dest):
    r = json.loads((case/"report.json").read_text())
    if not r["success"] or r["inputs"] != inputs("slim") or r["settings"]["light"] != 1:
        raise ValueError("Expected a completed nominal-light order with the original tool")
    trace = json.loads((case/"trace.json").read_text())
    q = np.load(case/"states.npz")["qpos"]
    m,_ = model_for("dense",visual=True,tips="slim")
    d = mj.MjData(m)
    wide = camera([.23,-.05,.95],.52,110,-37)
    title, body = [ImageFont.load_default(size=n) for n in (24,19)]
    cmd = ["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1280x610",
           "-r","15","-i","-","-an","-c:v","libx264","-threads","3","-crf","17","-pix_fmt",
           "yuv420p","-movflags","+faststart",str(dest)]
    with mj.Renderer(m,480,640,max_geom=3500) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
        for row,pose in zip(trace[::2],q[::2],strict=True):
            d.qpos[:] = pose
            mj.mj_forward(m,d)
            img = Image.new("RGB",(1280,610),"#0e2234")
            draw = ImageDraw.Draw(img)
            for x,cam,label in ((0,wide,"M2    /    Physical replay"),(640,"wrist","Unmarked wrist RGB")):
                renderer.update_scene(d,camera=cam)
                img.paste(Image.fromarray(renderer.render()),(x,57))
                draw.text((x+20,16),label,font=title,fill="white")
            name = "  to  ".join(s[0]+"/"+s[1:] for s in (r["source"],r["destination"]))
            draw.text((1254,16),name,font=title,fill="#96ecdb",anchor="rt")
            draw.text((22,557),f"{row['time_s']:05.2f} s    /    {row['phase'].upper()}",font=title,fill="#96ecdb")
            draw.text((1254,562),"RGB survey selects XY     /     Privileged in-hand control and support check",
                      font=body,fill="white",anchor="rt")
            draw.rectangle((0,604,1280*row["step"]/r["steps"],610),fill="#47cdb9")
            ff.stdin.write(img.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Encoder failure")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",type=Path)
    p.add_argument("dest",type=Path)
    a = p.parse_args()
    render(a.case,a.dest)
