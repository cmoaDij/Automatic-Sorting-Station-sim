"""Replay logged physical motion and exact sensor captures, keeping annotations outside the views."""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from .reader import Reader
from .movie import NAVY,TEAL,SKY,WHITE,AMBER,LABEL,PICK,PLACE

PHASES = LABEL | dict(present="Move to reader",turn="Turn joint 6",expose="Capture",
                      restore="Return wrist to neutral",depart="Leave reader",travel="Move to destination")


def movie(folder,path):
    report = json.loads((folder/"report.json").read_text())
    trace = json.loads((folder/"trace.json").read_text())
    frames = np.load(folder/"states.npz")["qpos"]
    readings = report["scan"]["samples"]
    captured = [Image.open(folder/f"reader_{i:02d}.png").convert("RGB") for i in range(len(readings))]
    reader = Reader(report["printed"])
    reader.install(report["angle_deg"])
    side = mj.Renderer(reader.model,360,640,max_geom=3500)
    path.parent.mkdir(exist_ok=True)
    font,title,small = [ImageFont.load_default(size=n) for n in (21,28,17)]
    command = ["ffmpeg","-loglevel","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1280x768",
               "-r","30","-i","-","-an","-c:v","libx264","-threads","3","-pix_fmt","yuv420p",
               "-crf","17","-movflags","+faststart",str(path)]
    src,dst = (key[0]+"/"+key[1:] for key in (report["source"],report["destination"]))
    active = -1
    try:
        with subprocess.Popen(command,stdin=subprocess.PIPE) as ff:
            for i,(q,s) in enumerate(zip(frames,trace,strict=True)):
                tick,phase = s["step"],s["phase"]
                while active+1<len(readings) and tick>=readings[active+1]["step"]:
                    active += 1
                read = readings[active] if active>=0 else None
                decoded = read["decoded"] if read else None
                frame = Image.new("RGB",(1280,768),NAVY)
                canvas = ImageDraw.Draw(frame)
                canvas.text((20,18),f"{src}   to   {dst}       /       Pick     +     Scan     +     Place",WHITE,title)
                canvas.text((1258,22),"MuJoCo     /     Stock fingers     /     199 vials",SKY,font,anchor="rt")
                reader.data.qpos[:] = q
                mj.mj_fwdKinematics(reader.model,reader.data)

                def render(camera,eye=reader.optic):
                    eye.update_scene(reader.data,camera=camera)
                    return Image.fromarray(eye.render())

                if phase in ("turn","expose","restore") or (
                        phase=="present" and tick>report["reader_entry"]-600):
                    ltag = "SCANNER DETAIL    /    REPLAY ONLY"
                    left = render("ScannerDetail")
                    if decoded:
                        right = captured[active]
                        rtag = ("READER    /    VERIFIED CAPTURE" if report["scan"]["success"]
                                else "READER    /    REJECTED CAPTURE")
                    else:
                        right = render("ReadingView")
                        rtag = "READER    /    RGB REPLAY"
                    mode = "Scan PPO" if phase in ("turn","expose") else "Motion planner"
                elif phase in ("present","depart","travel"):
                    left,right = render("view_04"),render("ScannerDetail")
                    ltag,rtag = "STATION    /    REPLAY ONLY","SCANNER DETAIL    /    REPLAY ONLY"
                    mode = "Motion planner"
                else:
                    left,right = render("wrist"),render("SideD415",side)
                    ltag,rtag = "WRIST    /    RGB","SIDE    /    D415 RGB"
                    mode = "Pick PPO" if phase in PICK else "Post-scan Place PPO" if phase in PLACE else (
                        "Verification" if phase in ("settle_out","dwell") else "Motion planner")
                canvas.text((20,70),ltag,TEAL,small)
                canvas.text((660,70),rtag,TEAL,small)
                frame.paste(left,(0,100))
                frame.paste(right,(640,100+(480-right.height)//2))
                canvas.text((20,603),mode+"     /     "+PHASES[phase],TEAL,title)
                canvas.text((1258,610),f"{s['time_s']:.2f} s    /    720 Hz physics",WHITE,font,anchor="rt")
                if decoded:
                    note = f"Read {decoded}     /     Capture {active+1}     /     {read['elapsed_s']:.2f} s at the reader"
                elif read:
                    note = f"No read on capture {active+1}     /     Commanded offset   {read.get('commanded_offset_deg',0):+d} deg"
                else:
                    note = "Reader waiting for presentation"
                canvas.text((20,659),note,WHITE,font)
                x,y=s["pad_n"]
                canvas.text((20,710),f"Judge only      /      Pads  {x:.2f}  +  {y:.2f} N       /       Floor  {s['floor_n']:.3f} N",
                            SKY,small)
                canvas.rectangle((0,761,1280*(i+1)/len(trace),768),fill=TEAL)
                ff.stdin.write(frame.tobytes())
                if i==len(trace)-1:
                    ok = report["success"]
                    message = "PASS     /     "+str(decoded)+" read     /     199 vials supported" if ok else (
                        "STOP     /     "+report.get("failure",report["phase"]))
                    canvas.rectangle((0,580,1280,760),fill=NAVY)
                    canvas.text((20,606),message,TEAL if ok else AMBER,title)
                    canvas.text((20,663),f"Hold   {report['hold_ticks']} / 360 ticks      |      Divider   {report['divider_ticks']} ticks      |      "
                                f"Grip drift   {report['max_grip_drift_mm']:.3f} mm",WHITE,font)
                    if ok:
                        canvas.text((20,711),f"Final center error    {report['destination_xy_error_mm']:.3f} mm      /      "
                                    "20 stable floor observations",SKY,font)
                    for _ in range(54):
                        ff.stdin.write(frame.tobytes())
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("Video encoding failed")
    finally:
        side.close()
        reader.close()
    print(path,len(frames),"frames + 54 end frames")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("folder",type=Path)
    args = p.parse_args()
    movie(args.folder,args.out)
