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
    view = camera([.285,-.108,.917],1.275,0,-60)
    with mj.Renderer(m, 830, 780, max_geom=3500) as renderer:
        renderer.update_scene(d,camera=view)
        wide = Image.fromarray(renderer.render())
    with mj.Renderer(m, 480, 640, max_geom=3500) as renderer:
        renderer.update_scene(d,camera="wrist")
        wrist = Image.fromarray(renderer.render())
    return d,wide,wrist


def supports(model,data):
    """Check support from the compiled world meshes, including mesh frame offsets."""
    def bounds(name):
        g = model.geom(name)
        k = g.dataid[0]
        start = model.mesh_vertadr[k]
        points = model.mesh_vert[start:start+model.mesh_vertnum[k]]
        v = points @ data.geom_xmat[g.id].reshape(3,3).T + data.geom_xpos[g.id]
        return np.array([v.min(axis=0),v.max(axis=0)]) * 1000

    original,extension,bench = map(bounds,("PerforatedPlate","ArmSidePlate","Table_Worktop"))
    np.testing.assert_allclose(original[0,1],extension[1,1],atol=.0001)
    np.testing.assert_allclose(original[1,2],extension[1,2],atol=.0001)
    np.testing.assert_allclose(extension[0,2],bench[1,2],atol=.0001)
    np.testing.assert_allclose(extension[1]-extension[0],[602,302,13],atol=.0001)
    result = dict(original_mm=original.tolist(),extension_mm=extension.tolist(),mounts={})
    # All three mounts must have their full bounding footprint on the intended plate.
    for name,surface in (("RobotMount_Adapter","ArmSidePlate"),
                         ("BarcodeScanner_Stand_ScrewPad_1","ArmSidePlate"),
                         ("BarcodeScanner_Stand_ScrewPad_2","PerforatedPlate")):
        pad,board = bounds(name),bounds(surface)
        clearance = np.minimum(pad[0,:2]-board[0,:2],board[1,:2]-pad[1,:2])
        gap = pad[0,2]-board[1,2]
        assert clearance.min()>0,(name,clearance)
        np.testing.assert_allclose(gap,0.,atol=.0001)
        result["mounts"][name] = dict(plate=surface, bounds_mm=pad.tolist(),
                                     gap_mm=float(gap),edge_clearance_mm=clearance.tolist())
    seam = (original[0,1]+extension[1,1])/2
    pad_centers = [bounds(f"BarcodeScanner_Stand_ScrewPad_{i}")[:,1].mean() for i in (1,2)]
    center = float(np.mean(pad_centers))
    bar = bounds("BarcodeScanner_Stand_WhiteCrossbar")[:,1].mean()
    tray = bounds("BarcodeScanner_Stand_Tray")[:,1].mean()
    np.testing.assert_allclose([seam,bar,tray],center,rtol=0,atol=.0001)
    result.update(seam_y_mm=seam,foot_center_y_mm=pad_centers,midpoint_mm=center,
                  stand_offset_mm=seam-center, rear_overhang_mm=original[1,1]-bench[1,1])
    return result


def mount_views(model,data,out,seam_mm):
    with mj.Renderer(model, 620, 860, max_geom=3500) as renderer:
        views = [("Scanner mount   /   Plate joint at the midpoint",camera([.466,seam_mm/1000,.777],.221,0,-76)),
                 ("Active arm   /   Adapter on 13 mm plate",camera([.265,-.339,.786],.410,22,-31))]
        canvas = Image.new("RGB",(1726,680),"#101F31")
        draw = ImageDraw.Draw(canvas)
        for i,(name,view) in enumerate(views):
            renderer.update_scene(data,camera=view)
            canvas.paste(Image.fromarray(renderer.render()),(866*i,60))
            draw.text((866*i+20,17),name,"#76eed9",ImageFont.load_default(size=24))
        # The left view looks along +X with the measured seam on its optical axis.
        # Draw the joint only on this report. The RGB inputs use unmarked plates.
        for y in range(70,668,22):
            draw.line((430,y,430,y+11),fill="#65e9ce",width=3)
        for x,label in [(207,"Original plate"),(654,"New plate")]:
            draw.rounded_rectangle((x-117,580,x+117,633),radius=8,fill="#101F31")
            draw.text((x,606),label,fill="white",anchor="mm",font=ImageFont.load_default(size=24))
        canvas.crop((0,0,860,680)).save(out/"seam.jpg",quality=96)
        canvas.save(out/"mounts.jpg",quality=96)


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
    support = supports(after,new)
    assert support == supports(station.model,station.data)
    mount_views(after,new,out,support["seam_y_mm"])
    stats = dict(support=support,scanner_parts=len(parts), survey_position_error_m=wrist_error,
                 survey_rotation_max_abs=orientation,base_m=new.body("Robot_base_link").xpos.tolist(),
                 reader_m=new.cam("ReadingView").xpos.tolist(),survey_rad=station.survey.tolist())
    (out/"geometry.json").write_text(json.dumps(stats,indent=2))
    print(stats)
    for name,panels,labels in (
            ("layout",(a,b),("Original mounting","Arm +75 mm, up 13 mm    /    Scanner 50 mm toward arm")),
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
