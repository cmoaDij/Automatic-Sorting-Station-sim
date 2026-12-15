"""Append a side RGB sensor and static conservative mount envelopes to the V4 scene."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from geometry import BASE_Z, CAM_DEPTH, FOV, pose
from compare import OUT, V4, snapshot, record, scalar

SENSOR = "SideD415"
ORIGINAL = V4/"runtime/mujoco_sim/models/m2_registered"
RUNS = ("forward","rear","AB2","BJ9","AJ9","BB2")


def fmt(v):
    return " ".join("%.12g"%n for n in v)


def add(tree,p):
    world = tree.find("worldbody")
    R = np.stack([p["u"],p["v"],p["z"]],axis=1)
    C = np.stack([p["forward"],p["v"],p["up"]],axis=1)
    top = p["top"]
    def box(name,center,size,rotation=np.eye(3),color=".15 .205 .255 1"):
        ET.SubElement(world,"geom",name="D415_"+name,type="box",pos=fmt(center/1000),
            size=fmt(np.array(size)/2000),quat=fmt(Rotation.from_matrix(rotation).as_quat(scalar_first=True)),
            rgba=color,contype="1",conaffinity="1")
    box("Base",np.r_[top[:2],BASE_Z+5],[70,70,10])
    box("Mast",top-[0,0,p["post_mm"]/2],[30,30,p["post_mm"]],color=".46 .51 .53 1")
    box("Foot",top+R@[16.5,0,4],[71,36,8],R)
    box("Web",top+R@[32,0,23.5],[48,18,37],R)
    box("YawBolt",top+R@[0,0,12],[14,14,8],R)
    box("Carrier",p["face_center"]-1.6*p["forward"],[3.2,65,26],C)
    for i,y in enumerate([-22.5,22.5]):
        box("Fastener"+str(i),p["face_center"]+C@[-5.2,y,0],[4,8,8],C)
    box("Housing",p["face_center"]+CAM_DEPTH/2*p["forward"],[CAM_DEPTH,99,23],C,".065 .076 .086 1")
    box("Plug",p["face_center"]+C@[9,-68,0],[20,37,19],C)
    # Keep the conservatively boxed USB lead on the outboard side.
    box("Bend",p["face_center"]+C@[-6,-99,0],[56,27,26],C)
    ET.SubElement(world,"camera",name=SENSOR,pos=fmt(p["eye"]/1000),
                  quat=fmt(Rotation.from_matrix(p["R"]).as_quat(scalar_first=True)),
                  fovy=str(FOV[1]),resolution="1280 720")
    return tree


def load(p,visual=False):
    tree=add(ET.parse(ORIGINAL/"station.xml"),p)
    world=tree.find("worldbody")
    world.remove(world.find("body[@name='vial_199']"))
    tree.find("compiler").attrib.update(assetdir=str(ORIGINAL),discardvisual=str(not visual).lower())
    m=mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))
    return m,mj.MjData(m)


def screen(p):
    m,d = load(p)
    fixed = np.array([i for i in range(m.ngeom) if m.geom(i).name.startswith("D415_")])
    robot = np.array([i for i in range(m.ngeom) if m.geom(i).name.startswith("Robot") and m.geom_contype[i]])
    near = {k:1.0 for k in fixed}
    pairs={}
    for name in RUNS:
        q,_ = record(name)
        for j,v in enumerate(q):
            snapshot(m,d,v)
            # Bounding spheres prune distant pairs before exact MuJoCo geometry queries.
            dist = np.linalg.norm(d.geom_xpos[fixed,None]-d.geom_xpos[robot],axis=-1)
            lower = dist - m.geom_rbound[fixed,None]-m.geom_rbound[robot]
            for a,b in np.argwhere(lower < np.array(list(near.values()))[:,None]):
                g,h=fixed[a],robot[b]
                gap = mj.mj_geomDistance(m,d,g,h,near[g],None)
                if gap<near[g]:
                    near[g]=gap
                    pairs[g]=[m.geom(h).name,name,j]
    return {m.geom(g).name:dict(gap_mm=near[g]*1000,pair=pairs[g]) for g in fixed}


def build(p):
    source = ET.parse(ORIGINAL/"station.xml")
    baseline = {c.get("name"):c.attrib.copy() for c in source.iter("camera")}
    tree = add(source,p)
    after = {c.get("name"):c.attrib.copy() for c in tree.iter("camera")}
    assert {k:v for k,v in after.items() if k!=SENSOR}==baseline
    directory = OUT/"runtime/mujoco_sim/models/m2_registered"
    tree.write(directory/"station.xml",encoding="utf-8")
    (OUT/"camera.json").write_text(json.dumps(dict(camera=p,rgb_hv_degrees=FOV,
        existing_cameras_unchanged=list(baseline),added_camera=after[SENSOR]),indent=2,default=scalar))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--tips",required=True,choices=["stock"])
    a.add_argument("--build",choices=["left_front","right_front"])
    args=a.parse_args()
    if args.build:
        build(pose(args.build,300,30))
    else:
        results={}
        for site in ("left_front","right_front"):
            result=results[site]=screen(pose(site,300,30))
            print(site,[(k,round(v["gap_mm"],1)) for k,v in result.items()])
        (OUT/"arm_screen.json").write_text(json.dumps(results,indent=2))
