"""Render a logged stock rollout with exact inspection inputs and text-only receipts."""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw,ImageFont

from vial_ppo_stock_v1.movie import NAVY,TEAL,SKY,WHITE,AMBER,LABEL,PICK,PLACE
from vial_ppo_stock_v1.reader import Reader

PHASES = LABEL | dict(present="Approach inspection point",turn="Orient vial",expose="Settle wrist",
                      restore="Return wrist to neutral",depart="Leave reader",travel="Cross to destination")
FONT = ImageFont.load_default(size=21)
TITLE = ImageFont.load_default(size=28)
SMALL = ImageFont.load_default(size=17)


def phase_at(r,tick,phase):
    if r["pick_end"]<tick<=r["inspect_start"]:
        return "Clear the rack and approach the overhead camera"
    if r["inspect_start"]<tick<=r["inspect_step"]:
        return "Turn wrist 180 deg" if phase in ("turn","expose") else "Lift and tilt the vial 30 deg"
    if r["inspect_step"]<tick<=r["aligned_step"]:
        return "Restore vertical and turn to predicted heading"
    if r["aligned_step"]<tick<=r["reader_entry"]:
        return "Keep heading and move into the read plane"
    if r["reader_entry"]<tick<r["scan"]["step"]:
        return "Try the next precomputed heading"
    return PHASES[phase]


def compose(left,right,ltag,rtag,title,tick,duration):
    frame = Image.new("RGB",(1280,800),NAVY)
    d = ImageDraw.Draw(frame)
    d.text((20,15),title,WHITE,TITLE)
    d.text((1258,20),"MuJoCo     /     Stock fingers     /     199 vials",SKY,FONT,anchor="rt")
    for x,tag,view in ((0,ltag,left),(640,rtag,right)):
        d.text((20+x,66),tag,TEAL,SMALL)
        frame.paste(view,(x,94+(480-view.height)//2))
    d.rectangle((0,793,1279*tick/duration,799),fill=TEAL)
    d.text((1258,599),f"{tick/720:.2f} s    /    720 Hz",WHITE,FONT,anchor="rt")
    return frame,d


def inspection(folder,r,title):
    wrist,top = (Image.open(folder/f"{k}.png").convert("RGB") for k in ("wrist","top"))
    f,d = compose(wrist,top,"WRIST    /    RECORDED RGB","OVERHEAD    /    RECORDED RGB",
                  title,r["inspect_step"],r["steps"])
    d.text((20,590),"One synchronized exposure    /    PPO selects a heading",TEAL,TITLE)
    for x,img,roi,zoom,tag in ((20,wrist,(308,258,360,303),3,"Wrist"),(450,top,(220,373,232,382),14,"Overhead")):
        w,h = roi[2]-roi[0],roi[3]-roi[1]
        crop = img.crop(roi).resize((w*zoom,h*zoom),Image.Resampling.NEAREST)
        f.paste(crop,(x,640))
        d.text((x+190,655),tag,WHITE,FONT)
        d.text((x+190,699),f"{w} x {h} px    /    {zoom}x",SKY,SMALL)
    d.text((880,654),f"Joint 6    {r['scan']['proposals'][0]:+d} deg",AMBER,TITLE)
    d.text((880,702),"Selected before device polling",WHITE,FONT)
    return f


def movie(folder,out):
    r = json.loads((folder/"report.json").read_text())
    trace = json.loads((folder/"trace.json").read_text())
    frames = np.load(folder/"states.npz")["qpos"]
    scan = r["scan"]
    assert r["completed"] and r["success"] and scan["success"]
    src,dst = (code[0]+"/"+code[1:] for code in (r["source"],r["destination"]))
    header = f"{src}  to  {dst}      /      Pick, orient, scan and place"
    reader = Reader(r["printed"])
    reader.install(r["angle_deg"])
    side = mj.Renderer(reader.model,360,640,max_geom=3500)
    out.parent.mkdir(exist_ok=True)
    command = ["ffmpeg","-loglevel","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1280x800",
               "-r","30","-i","-","-an","-c:v","libx264","-threads","3","-pix_fmt","yuv420p",
               "-crf","17","-movflags","+faststart",str(out)]
    paused = confirmed = False
    try:
        with subprocess.Popen(command,stdin=subprocess.PIPE) as ff:
            for i,(q,s) in enumerate(zip(frames,trace,strict=True)):
                tick,phase = s["step"],s["phase"]
                if tick>=r["inspect_step"] and not paused:
                    still = inspection(folder,r,header)
                    pixels = still.tobytes()
                    for _ in range(75):
                        ff.stdin.write(pixels)
                    paused = True
                reader.data.qpos[:] = q
                mj.mj_fwdKinematics(reader.model,reader.data)

                def view(camera,eye=reader.optic):
                    eye.update_scene(reader.data,camera=camera)
                    return Image.fromarray(eye.render())

                focus = r["pick_end"]<tick<r["place_start"]
                left = view("wrist")
                right = view("Overhead") if focus else view("SideD415",side)
                tag = "OVERHEAD    /    RGB REPLAY" if focus else "SIDE D415    /    RGB REPLAY"
                f,d = compose(left,right,"WRIST    /    RGB REPLAY",tag,header,tick,r["steps"])
                mode = "Pick PPO" if phase in PICK else "Place PPO" if phase in PLACE else "Motion"
                state = phase_at(r,tick,phase)
                d.text((20,593),mode+"    /    "+state,TEAL,TITLE)
                if tick>=scan["step"]:
                    note = f"Matched {scan['decoded']}    /    Device polls   {len(scan['samples'])}    /    {scan['inspection_to_read_s']:.2f} s from inspection"
                elif tick>=r["inspect_step"]:
                    note = f"Predicted joint 6 offset    {scan['proposals'][0]:+d} deg    /    No reader pixels supplied to the actor"
                elif tick>=r["pick_end"]:
                    note = "Scan observations    /    Wrist and overhead RGB at the inspection stop"
                else:
                    note = "Transfer observations    /    Wrist and side D415 RGB"
                d.text((20,658),note,WHITE,FONT)
                x,y = s["pad_n"]
                d.text((20,724),f"Logged loads only     /     Fingers   {x:.2f}  +  {y:.2f} N     /     Floor   {s['floor_n']:.3f} N",
                       SKY,SMALL)
                ff.stdin.write(f.tobytes())
                if tick>=scan["step"] and not confirmed:
                    d.rectangle((0,576,980,645),fill=NAVY)
                    d.text((20,593),"Device receipt    /    Identity verified",TEAL,TITLE)
                    for _ in range(30):
                        ff.stdin.write(f.tobytes())
                    confirmed = True
                if i==len(frames)-1:
                    d.rectangle((0,576,1279,792),fill=NAVY)
                    d.text((20,593),f"Passed    /    {scan['decoded']}    /    199 vials supported",TEAL,TITLE)
                    d.text((20,658),f"Hold   {r['hold_ticks']} ticks    /    Divider   {r['divider_ticks']} ticks    /    "
                           f"Peak grip drift   {r['max_grip_drift_mm']:.3f} mm",WHITE,FONT)
                    d.text((20,724),f"Final center error   {r['destination_xy_error_mm']:.3f} mm    /    "
                           "20 stable support checks    /    Simulation only",SKY,FONT)
                    for _ in range(54):
                        ff.stdin.write(f.tobytes())
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("Video encoding failed")
    finally:
        side.close()
        reader.close()
    print(out,len(frames),"logged frames + 159 paused frames")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("folder",type=Path)
    args = p.parse_args()
    movie(args.folder,args.out)
