"""Manufacture in mm. Reference camera and USB are excluded from the part exports."""
import argparse
import json
from pathlib import Path
from itertools import combinations

import cadquery as cq
import numpy as np
import trimesh

from geometry import pose, CAM_DEPTH
from drawings import draw

P = pose("right_front",300,30)
L, PITCH, YAW = P["post_mm"],P["pitch_deg"],P["yaw_deg"]
ORIGIN = (0,0,0)
Z = (0,0,1)
XY = [(i,j) for i in (-25,25) for j in (-25,25)]


def box(length,width,height,center):
    return cq.Workplane("XY").box(length,width,height).translate(center)


def drill(body, point, direction, diameter, length):
    bit=cq.Solid.makeCylinder(diameter/2,length,cq.Vector(*point),cq.Vector(*direction))
    return body.cut(bit)


def parts():
    foot=box(70,70,10,(0,0,5)).edges("|Z").fillet(4)
    bar=box(30,30,L,(0,0,L/2))
    for x,y in XY:
        foot=drill(foot,(x,y,-1),Z,7,12)
    for y in [-8,8]:
        foot=drill(foot,(0,y,-1),Z,5.5,12)
        foot=drill(foot,(0,y,-1),Z,9.5,6.5)
        bar=drill(bar,(0,y,-1),Z,4.2,21)
    bar=drill(bar,(0,0,L+1),(0,0,-1),5,21)

    # X is the local forward direction. Positive Y faces the RGB side of the case.
    a=np.deg2rad(PITCH)
    normal=np.array([np.cos(a),0.,-np.sin(a)])
    up=np.array([np.sin(a),0.,np.cos(a)])
    C=np.array([58.,0.,33.])
    block=box(71,36,8,(16.5,0,4)).edges("|Z").fillet(3)
    block=drill(block,(0,0,-1),Z,6.8,10)
    face=box(3.2,65,26,(-1.6,0,0)).edges("|X").fillet(2)
    for y in (-22.5,22.5):
        face=drill(face,(-5,y,0),(1,0,0),3.6,6)
    face=face.rotate(ORIGIN,(0,1,0),PITCH).translate(tuple(C))
    points=[(11,5),(35,5),tuple((C-10*up-normal)[[0,2]]),
            tuple((C+10*up-normal)[[0,2]]),(24,25)]
    web=cq.Workplane("XZ").polyline(points).close().extrude(9,both=True)
    head=block.union(web).union(face).clean()
    cam=box(CAM_DEPTH,99,23,(CAM_DEPTH/2,0,0)).edges("|X").fillet(10.5)
    cam=cam.rotate(ORIGIN,(0,1,0),PITCH).translate(tuple(C))
    usb=box(13,32,10,(10,-65.5,0)).rotate(ORIGIN,(0,1,0),PITCH).translate(tuple(C))
    # Check a straight tool and screw head path from the back of the plate.
    for y in (-22.5,22.5):
        tool=cq.Solid.makeCylinder(4.5,52,cq.Vector(*(C+[0,y,0]-3.201*normal)),cq.Vector(*-normal))
        assert head.val().intersect(tool).Volume()<1.e-6
    assert head.val().intersect(cq.Solid.makeCylinder(7,60,(0,0,8.01),Z)).Volume()<1.e-6
    return dict(Base=foot,Post=bar,Head=head,D415_reference=cam,USB_reference=usb)


def mounted(name,part):
    if name=="Base":
        return part
    if name=="Post":
        return part.translate((0,0,10))
    return part.rotate(ORIGIN,Z,YAW).translate((0,0,L+10))


def export(out):
    out.mkdir(parents=True,exist_ok=True)
    components=parts()
    solids={}
    assembly=cq.Assembly(name="D415_side_station")
    bare=cq.Assembly(name="Side_mount")
    colors=[(.21,.31,.40),(.67,.74,.81),(.035,.53,.53),(.13,.16,.21),(.82,.40,.11)]
    results={}
    for (name,obj),color in zip(components.items(),colors):
        part=obj.val()
        assert part.isValid() and len(part.Solids())==1, name
        ref=name.endswith("_reference")
        fixed=mounted(name,obj).val()
        solids[name]=fixed
        assembly.add(fixed,name=name,color=cq.Color(*color))
        if not ref:
            bare.add(fixed,name=name,color=cq.Color(*color))
            obj.val().exportStep(str(out/(name+".step")))
            obj.val().exportStl(str(out/(name+".stl")),tolerance=.025,angularTolerance=.09,relative=False)
            mesh=trimesh.load_mesh(out/(name+".stl"))
            check=cq.importers.importStep(str(out/(name+".step"))).val()
            assert check.isValid() and abs(check.Volume()-part.Volume())<.001
            assert mesh.is_volume
            faces = mesh.faces
            links = [set() for _ in mesh.vertices]
            for a,b,c in faces:
                links[a].update([b,c])
                links[b].update([c,a])
                links[c].update([a,b])
            seen, stack = set(), [0]
            while stack:
                i = stack.pop()
                if i not in seen:
                    seen.add(i)
                    stack.extend(links[i]-seen)
            assert len(seen)==len(links)
            results[name]=dict(mm3=part.Volume(),watertight=mesh.is_watertight,
                               extent_mm=mesh.extents.tolist(),valid_step=True)
    for n,k in combinations(solids,2):
        overlap=solids[n].intersect(solids[k]).Volume()
        assert overlap<1e-5,(n,k,overlap)
    for name,model,count in (("D415_assembly",assembly,5),("Mount_only",bare,3)):
        model.export(str(out/(name+".step")))
        imported=cq.importers.importStep(str(out/(name+".step"))).val()
        assert imported.isValid() and len(imported.Solids())==count
    # A horizontal section cuts through the small through-holes above the counterbores.
    cq.exporters.export(components["Base"].section(8).translate((0,0,-8)),str(out/"Base_profile.dxf"))
    results.update(yaw_deg=YAW,pitch_deg=PITCH,intersections="none",m3_projection_mm=round(6-.5-3.2,2))
    (out/"validation.json").write_text(json.dumps(results,indent=2))
    draw(str(out/"Fabrication.pdf"),L,PITCH)
    print(results)


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("folder",type=Path)
    export(arg.parse_args().folder)
