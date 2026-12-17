"""Unmodified stock visual replay, with captions outside the camera views."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .sensor import Cameras

LABEL = {"survey":"Register both racks","approach":"Approach","settle":"Pregrasp","descent":"Descend",
         "clamp":"Grip","lift":"Lift","hold":"Hold","rise":"Clear the rack","travel":"Cross-rack transit",
         "brake":"Settle after transit","entry":"Arrive above vacancy","insert":"Insert","opening":"Open jaws",
         "withdraw":"Withdraw","settle_out":"Settle","dwell":"Verify support","before_release":"Check support"}
PICK = {"descent","clamp","lift","hold"}
PLACE = {"insert","opening","withdraw"}
NAVY = "#0D1C2B"
TEAL = "#6DE2CB"
SKY = "#86BEFF"
AMBER = "#FFBD6D"
WHITE = "#F4F8FA"


def render(folder,out):
    report=json.loads((folder/"report.json").read_text())
    trace=json.loads((folder/"trace.json").read_text())
    qpos=np.load(folder/"states.npz")["qpos"]
    src,dst=(a[0]+"/"+a[1:] for a in (report["source"],report["destination"]))
    eye=Cameras()
    out.parent.mkdir(exist_ok=True)
    command=["ffmpeg","-loglevel","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1280x672",
             "-r","30","-i","-","-an","-c:v","libx264","-crf","17","-threads","3","-pix_fmt","yuv420p",
             "-movflags","+faststart",str(out.with_suffix(".mp4"))]
    fonts = [ImageFont.load_default(size=n) for n in (26,21,17)]
    frame=Image.new("RGB",(1280,672),NAVY)
    draw=ImageDraw.Draw(frame)
    draw.text((22,17),f"{src}   to   {dst}",WHITE,fonts[0])
    draw.text((1256,20),"V4   /   MuJoCo     +     Stock fingers     +     199 vials",SKY,fonts[1],anchor="rt")
    draw.text((660,86),"SIDE    /    D415 RGB",TEAL,fonts[2])
    draw.text((660,502),"WRIST RGB   +   SIDE RGB",SKY,fonts[2])
    try:
        with subprocess.Popen(command,stdin=subprocess.PIPE) as ff:
            for i,(q,row) in enumerate(zip(qpos,trace,strict=True)):
                wrist,side=eye.frames(q)
                frame.paste(Image.fromarray(wrist),(0,64))
                frame.paste(Image.fromarray(side),(640,124))
                draw.rectangle((0,544,1280,672),fill=NAVY)
                phase=row["phase"]
                mode="Pick PPO" if phase in PICK else "Place PPO" if phase in PLACE else (
                    "Verification" if phase in ("dwell","settle_out") else "Motion planner")
                draw.text((22,565),mode+"     /     "+LABEL[phase],TEAL,fonts[0])
                draw.text((1256,565),f"{row['time_s']:.2f} s    /    720 Hz physics",WHITE,fonts[1],anchor="rt")
                x,y=row["pad_n"]
                draw.text((22,613),f"Judge only     |     Pads   {x:.2f} / {y:.2f} N       Floor   {row['floor_n']:.3f} N",
                          SKY,fonts[1])
                draw.rectangle((0,665,1280*(i+1)/len(trace),672),fill=TEAL)
                if i==len(trace)-1:
                    if report.get("success"):
                        message="PASS    /    20 stable samples    /    199 supported"
                        color=TEAL
                    else:
                        message=report["phase"]+"    /    "+report.get("failure","partial run")
                        color=AMBER
                    draw.rectangle((0,544,1280,664),fill=NAVY)
                    draw.text((22,563),message,color,fonts[0])
                    draw.text((22,612),f"Hold   {report['hold_ticks']} / 360 ticks     |     Divider   {report['divider_ticks']} ticks",
                              SKY,fonts[1])
                ff.stdin.write(frame.tobytes())
                if i==len(trace)-1:
                    for _ in range(44):
                        ff.stdin.write(frame.tobytes())
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("Video encoding failed")
    finally:
        eye.close()
    print(out,len(trace),"frames plus end card")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    render(args.folder,args.out)
