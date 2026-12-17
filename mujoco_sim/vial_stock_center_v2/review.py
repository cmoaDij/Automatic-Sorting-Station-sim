"""Compare survey renders and verify the compiled model against the original station."""
import argparse
import json
from pathlib import Path
import tarfile
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vial_rgb_eval_v2.survey import Q
from vial_stock_center_v1.station import open_lids, visual_model
from vial_task.model import SCENE
from vial_task.replay import camera
from .build import ARM, SCANNER
from .station import Center


def original(archive):
    with tarfile.open(archive) as files:
        tree = ET.parse(files.extractfile("mujoco_sim/models/m2_registered/station.xml"))
    world = tree.find("worldbody")
    world.remove(world.find("body[@name='vial_199']"))
    tree.find("compiler").set("assetdir",str(SCENE))
    model = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    open_lids(model,"reference")
    return model


def frame(m, qpos):
    d = mj.MjData(m)
    d.qpos[:] = qpos
    mj.mj_forward(m,d)
    view = camera([.285,-.108,.917],1.245,0,-61)
    with mj.Renderer(m, 830, 780, max_geom=3500) as renderer:
        renderer.update_scene(d,camera=view)
        wide = Image.fromarray(renderer.render())
    with mj.Renderer(m, 480, 640, max_geom=3500) as renderer:
        renderer.update_scene(d,camera="wrist")
        wrist = Image.fromarray(renderer.render())
    return d,wide,wrist


def compare(station, archive, out):
    out.mkdir()
    station.reset()
    before, after = original(archive), visual_model()[0]
    q = station.data.qpos.copy()
    new,b,wb = frame(after, q)
    q[:6] = Q
    old,a,wa = frame(before, q)

    def check(delta, shift):
        np.testing.assert_allclose(delta,shift,atol=1e-9,rtol=0)

    check(new.body("Robot_base_link").xpos-old.body("Robot_base_link").xpos,ARM)
    check(new.geom("RobotMount_Adapter").xpos-old.geom("RobotMount_Adapter").xpos,ARM)
    check(new.cam("ReadingView").xpos-old.cam("ReadingView").xpos,SCANNER)
    check(new.cam("ReadingView").xmat,old.cam("ReadingView").xmat)
    for name in ("RobotOpposite_base_link","Box_A","Box_B","SpareBox"):
        check(new.body(name).xpos,old.body(name).xpos)
    parts = [after.geom(i).name for i in range(after.ngeom)
             if after.geom(i).name.startswith("BarcodeScanner_")]
    assert len(parts)==32
    for name in parts:
        check(new.geom(name).xpos-old.geom(name).xpos,SCANNER)
    for i in range(station.model.ngeom):
        name = station.model.geom(i).name
        if name.startswith("BarcodeScanner_") or name=="RobotMount_Adapter":
            check(new.geom(name).xpos,station.data.geom(i).xpos)
    check(new.cam("ReadingView").xpos,station.data.cam("ReadingView").xpos)
    wrist_error = np.linalg.norm(new.cam("wrist").xpos-old.cam("wrist").xpos)
    orientation = np.max(np.abs(new.cam("wrist").xmat-old.cam("wrist").xmat))
    assert max(orientation,wrist_error) < 1e-7
    stats = dict(scanner_parts=len(parts), survey_position_error_m=wrist_error,
                 survey_rotation_max_abs=orientation,base_m=new.body("Robot_base_link").xpos.tolist(),
                 reader_m=new.cam("ReadingView").xpos.tolist(),survey_rad=station.survey.tolist())
    (out/"geometry.json").write_text(json.dumps(stats,indent=2))
    print(stats)
    for name,panels,labels in (
            ("layout",(a,b),("Original mounting","Arm +75 mm    /    Scanner back 50 mm")),
            ("survey",(wa,wb),("Original wrist RGB","Relocated arm   /   Recomputed survey pose"))):
        w,h = panels[0].size
        canvas = Image.new("RGB",(2*w+6,h+68),"#101F31")
        draw = ImageDraw.Draw(canvas)
        for i,(panel,title) in enumerate(zip(panels,labels)):
            x = i*(w+6)
            canvas.paste(panel,(x,68))
            draw.text((x+20,20),title,"#76eed9" if i else "#ffffff",
                      ImageFont.load_default(size=24))
        canvas.save(out/(name+".jpg"),quality=96)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips",required=True,choices=["stock"])
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    compare(Center(),args.reference,args.out)
