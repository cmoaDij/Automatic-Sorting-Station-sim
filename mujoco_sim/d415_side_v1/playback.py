"""Review the added D415 without reassigning any original camera."""
import argparse
import csv
import json
import subprocess
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from compare import OUT,V4,record,snapshot
from scene import RUNS,SENSOR,ORIGINAL
from vial_task.replay import camera
from vial_stock_center_v1.station import visual_model

def review():
    m,_ = visual_model()
    d=mj.MjData(m)
    old = ET.parse(ORIGINAL/"station.xml")
    new = ET.parse("models/m2_registered/station.xml")
    cameras = {c.get("name"):c.attrib for c in old.iter("camera")}
    more = {c.get("name"):c.attrib for c in new.iter("camera")}
    assert set(more)-set(cameras)=={SENSOR} and all(more[n]==v for n,v in cameras.items())
    rows=[]
    for start in (0,16,40,64,88,112,"mixed"):
        folder = "mixed" if start=="mixed" else "set"+str(start)
        rows += list(csv.DictReader((OUT/folder/"orders.csv").open()))
    assert len({(r["source"],r["destination"]) for r in rows})==140
    assert all(r["success"]==r["source_empty"]=="True" and r["hold_ticks"]=="360"
               and r["terminal_samples"]=="20" and r["final_supported"]=="199"
               and r["warnings"]=="0" for r in rows)
    with (OUT/"transfers.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader()
        w.writerows(sorted(rows,key=lambda r:(r["source"],r["destination"])))
    q=np.load(OUT/"mounted/states.npz")["qpos"]
    assert np.array_equal(q,record("forward")[0])
    trace=json.loads((OUT/"mounted/trace.json").read_text())
    snap = {r["phase"]:i for i,r in enumerate(trace)}
    snaps = {snap[key]:key for key in ("close","hold","align","seat","withdraw")}
    ff = ["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1280x720","-r","30",
          "-i","-","-an","-c:v","libx264","-threads","3","-crf","16","-pix_fmt","yuv420p",
          "-movflags","+faststart",str(OUT/"D415_RGB.mp4")]
    with mj.Renderer(m,720,1280,max_geom=3500) as r,subprocess.Popen(ff,stdin=subprocess.PIPE) as proc:
        for j,v in enumerate(q):
            snapshot(m,d,v)
            r.update_scene(d,camera=SENSOR)
            img = r.render()
            proc.stdin.write(img.tobytes())
            if j in snaps:
                Image.fromarray(img).save(OUT/(snaps[j]+".jpg"),quality=96)
        proc.stdin.close()
        assert proc.wait()==0
        views=[("station",[.235,-.145,1.005],1.24,125,-38),
               ("mount",[.457,-.375,1.002],.704,52,-20),
               ("overhead",[.230,-.127,.850],1.09,90,-89)]
        for file,look,distance,az,elev in views:
            r.update_scene(d,camera=camera(look,distance,az,elev))
            Image.fromarray(r.render()).save(OUT/(file+".jpg"),quality=96)
    print(len(q),"frames",len(cameras),"original cameras retained")


def visibility():
    m,_=visual_model()
    d=mj.MjData(m)
    groups=np.zeros(m.ngeom+1,np.int32)
    groups[:m.ngeom][m.geom_bodyid==m.body("vial_0").id]=1
    for i in range(m.ngeom):
        for finger in (1,2):
            if m.geom(i).name.startswith(f"Robot_gripper_link{finger}_"):
                groups[i]=1+finger
    with mj.Renderer(m,360,640,max_geom=3500) as renderer,(OUT/"visibility.csv").open("x",newline="") as out:
        renderer.enable_segmentation_rendering()
        w = csv.writer(out)
        w.writerow(["run","frame","phase","vial_pixels","finger_1","finger_2"])
        for name in RUNS:
            states,trace=record(name)
            counts=[]
            for i,q in enumerate(states):
                snapshot(m,d,q)
                renderer.update_scene(d,camera=SENSOR)
                ids=renderer.render()[:,:,0]
                pixels=np.bincount(groups[ids].ravel(),minlength=4)[1:]
                counts.append(pixels)
                w.writerow([name,i,trace[i]["phase"],*pixels])
            print(name,len(states),"minimum",np.min(counts,axis=0),"absent",np.sum(np.array(counts)==0,axis=0))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--visibility",action="store_true")
    if p.parse_args().visibility:
        visibility()
    else:
        review()
