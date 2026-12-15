"""Orthographic CAD previews for installation and part identification."""
from pathlib import Path
import sys

import cadquery as cq
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from PIL import Image, ImageDraw, ImageFont
from cad import parts, mounted, YAW, PITCH, Z, ORIGIN, L


def view(items,eye,center,scale,width,height):
    renderer=vtk.vtkRenderer()
    renderer.SetBackground(.947,.964,.974)
    window=vtk.vtkRenderWindow()
    window.SetOffScreenRendering(True)
    window.AddRenderer(renderer)
    window.SetSize(width,height)
    window.SetMultiSamples(8)
    for part,color in items:
        xyz,tri=part.val().tessellate(.02,.09)
        points=vtk.vtkPoints()
        for v in xyz:
            points.InsertNextPoint(v.toTuple())
        cells=vtk.vtkCellArray()
        for t in tri:
            cells.InsertNextCell(3,t)
        poly=vtk.vtkPolyData()
        poly.SetPoints(points)
        poly.SetPolys(cells)
        mapper=vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor=vtk.vtkActor()
        actor.SetMapper(mapper)
        prop=actor.GetProperty()
        prop.SetColor(*color)
        prop.SetAmbient(.28)
        prop.SetDiffuse(.82)
        prop.SetSpecular(.18)
        prop.SetSpecularPower(18.)
        renderer.AddActor(actor)
    cam=renderer.GetActiveCamera()
    cam.SetFocalPoint(*center)
    cam.SetPosition(*eye)
    cam.SetViewUp(0,0,1)
    cam.ParallelProjectionOn()
    cam.SetParallelScale(scale)
    renderer.ResetCameraClippingRange()
    window.Render()
    capture=vtk.vtkWindowToImageFilter()
    capture.SetInput(window)
    capture.ReadFrontBufferOff()
    capture.Update()
    raw=vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars())
    img=Image.fromarray(np.flipud(raw.reshape(height,width,3)).copy())
    window.Finalize()
    return img


def main(output):
    a=parts()
    colors=[(.15,.25,.36),(.60,.69,.75),(.03,.56,.52),(.13,.17,.20),(.87,.45,.13)]
    all_parts=[(mounted(n,p),color) for (n,p),color in zip(a.items(),colors)]
    # Reference lens marks are for orientation only.
    for y,r in [(-35,3.),(-8,4.),(20,3.),(35,3.5)]:
        eye=cq.Workplane("YZ",origin=(20.05,y,0)).circle(r).extrude(.2)
        eye=eye.rotate(ORIGIN,(0,1,0),PITCH).translate((58,0,33))
        all_parts.append((mounted("D415_reference",eye),(.24,.49,.59) if y==35 else (.025,.035,.05)))
    full=view(all_parts,(-540,265,405),(-10,25,177),210,735,1010)
    head=view([(a["Head"],colors[2])],(-155,-211,130),(21,0,22),45,790,454)
    base=view([(a["Base"],colors[0])],(40,-95,-130),(0,0,5),47,790,468)
    canvas=Image.new("RGB",(1580,1136),"#102638")
    for img,x,y in ((full,20,106),(head,770,106),(base,770,648)):
        canvas.paste(img,(x,y))
    draw=ImageDraw.Draw(canvas)
    for x,y,s in ((40,38,"D415    /    Side camera assembly"),(795,38,"03    Fixed 30° head"),(795,585,"01    Base   /   underside")):
        draw.text((x,y),s,fill="#f2f8fd",font=ImageFont.load_default(size=32))
    draw.text((45,700),"02   Post",fill="#173650",font=ImageFont.load_default(size=26))
    draw.text((45,739),"30 x 30 x 300 mm",fill="#335871",font=ImageFont.load_default(size=21))
    draw.text((45,1065),"Camera envelope for reference only",fill="#335871",font=ImageFont.load_default(size=20))
    canvas.save(output)


if __name__=="__main__":
    main(Path(sys.argv[1]))
