"""Compare RGB visibility using V4 qpos replays. Renderer IDs are offline diagnostics."""
import argparse
import csv
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import xml.etree.ElementTree as ET

from vial_stock_center_v1.station import open_lids
from vial_task.model import SCENE
from geometry import SITES, pose, project, FOV

V4 = Path(os.environ["V4"])
OUT = Path(os.environ["OUT"])


def scalar(v):
    return v.tolist()


def camera_model():
    tree = ET.parse(SCENE/"station.xml")
    world = tree.find("worldbody")
    world.remove(world.find("body[@name='vial_199']"))
    ET.SubElement(world,"camera",name="SideD415",fovy=str(FOV[1]),resolution="1280 720")
    tree.find("compiler").set("assetdir",str(SCENE))
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))
    open_lids(m,"comparison")
    return m,mj.MjData(m),m.cam("SideD415").id


def camera(d,p,cid):
    # Only the rendering data is changed. The v4 physics never sees this camera.
    d.cam_xpos[cid] = p["eye"]/1000
    d.cam_xmat[cid] = p["R"].ravel()


def snapshot(m,d,q):
    d.qpos[:] = q
    mj.mj_fwdKinematics(m,d)
    mj.mj_camlight(m,d)


def record(folder):
    base = V4 if folder in ("forward","rear") else OUT/"checks"
    q = np.load(base/folder/"states.npz")["qpos"]
    trace = json.loads((base/folder/"trace.json").read_text())
    return q,trace


def compare():
    m,d,cid = camera_model()
    addr = list(json.loads((Path("models/m2_registered/station.json")).read_text())["slots"].values())
    caps = np.array(addr)*1000 + [0.,0.,15.]
    names = [m.geom(i).name for i in range(m.ngeom)]
    groups = np.zeros(m.ngeom+1,np.int32)
    groups[m.body("vial_0").geomadr[0]:m.body("vial_0").geomadr[0]+m.body("vial_0").geomnum[0]] = 1
    for i,n in enumerate(names):
        for k in [1,2]:
            if n.startswith("Robot_gripper_link"+str(k)+"_"):groups[i] = k+1
    poses = [pose(site,h,30 if site.endswith("front") and h==300 else None)
             for site in SITES for h in [300,400,500]]
    rows = []
    with mj.Renderer(m,360,640,max_geom=3500) as rend:
        rend.enable_segmentation_rendering()
        for folder in ("forward","rear","AB2","BJ9","AJ9","BB2"):
            states,trace = record(folder)
            for phase in ("settle","close","lift","hold","travel","align","insert","seat","opening","withdraw"):
                ids = [i for i,r in enumerate(trace) if r["phase"]==phase]
                j = ids[len(ids)//2] if phase in ("lift","travel","insert") else ids[-1]
                snapshot(m,d,states[j])
                for p in poses:
                    camera(d,p,cid)
                    rend.update_scene(d,camera=cid)
                    ids = rend.render()[:,:,0]
                    counts = np.bincount(groups[ids].ravel(),minlength=4)
                    fr = abs(project(p,caps))
                    rows.append(dict(site=p["site"],post_mm=p["post_mm"],pitch=p["pitch_deg"],
                        folder=folder,phase=phase,idx=j,target_px=counts[1],finger1=counts[2],
                        finger2=counts[3],in_frame=int((fr.max(1)<=1).sum()),edge=float(fr.max())))
    with (OUT/"comparison.csv").open("x",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for p in poses:
        r = [x for x in rows if (x["site"],x["post_mm"])==(p["site"],p["post_mm"])]
        print(p["site"],p["post_mm"],p["pitch_deg"],r[0]["in_frame"],round(r[0]["edge"],2),
            [min(int(x["target_px"]) for x in r if x["phase"]==phase)
             for phase in ("close","hold","travel","align","insert","seat")],
            "both",sum(min(x["finger1"],x["finger2"])>0 for x in r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tips",required=True,choices=["stock"])
    parser.parse_args()
    compare()
