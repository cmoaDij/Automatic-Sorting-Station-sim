"""Plate drilling locator and side camera orientation, in the V4 registered frame."""
from pathlib import Path
import math
import sys

import pymupdf
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor

from geometry import pose

NAVY="#122b42"
TEAL="#007f76"
MUTED="#496479"
ICE="#eef5f7"
METAL="#cbd9df"
ORANGE="#c75215"


def render(root):
    spec=pose("right_front",300,30)
    c=canvas.Canvas(str(root/"Installation.pdf"),pagesize=(1200,814))
    def box(x,y,w,h,color,r=0):
        c.setFillColor(HexColor(color))
        c.roundRect(x,y,w,h,r,stroke=0,fill=1)
    def label(x,y,txt,size=14,color=NAVY,bold=False,mid=False):
        c.setFont("Helvetica-Bold" if bold else "Helvetica",size)
        c.setFillColor(HexColor(color))
        (c.drawCentredString if mid else c.drawString)(x,y,txt)
    def line(x,y,xx,yy,color=MUTED,w=1):
        c.setLineWidth(w)
        c.setStrokeColor(HexColor(color))
        c.line(x,y,xx,yy)
    def circle(x,y,r,fill,edge=None):
        c.setFillColor(HexColor(fill))
        c.setStrokeColor(HexColor(edge or fill))
        c.circle(x,y,r,stroke=1,fill=1)
    def arrow(a,b,color):
        x,y=a
        xx,yy=b
        line(x,y,xx,yy,color,3)
        angle=math.atan2(yy-y,xx-x)
        for delta in [-.46,.46]:
            line(xx,yy,xx-12*math.cos(angle+delta),yy-12*math.sin(angle+delta),color,3)
    def xy(x,y):
        return 26+(.98*(140-y)),92+(.98*(x+57))
    def plate(x,y,w,h,col,t=""):
        xx,yy=xy(x-w/2,y+h/2)
        box(xx,yy,h*.98,w*.98,col,4)
        if t:label(xx+h*.49,yy+w*.49-5,t,15,"#ffffff",True,True)

    box(0,726,1200,88,NAVY)
    label(34,769,"D415   /   Side camera installation",29,"#ffffff",True)
    label(35,742,"V4 WORKSTATION      +      ADDITIONAL RGB VIEW      /      TOP CAMERA RETAINED",12,"#8aeee0",True)
    label(925,761,"DIMENSIONS IN MILLIMETERS",14,"#ffffff",True)
    label(27,697,"01    Plan view    /    Scanner at top, active arm at right",16,NAVY,True)
    plate(244,-15.5,602,311,ICE)
    plate(244,-322,602,302,"#e1ecf1")
    for j in range(12):
        for i in range(24):
            circle(*xy(-43.5+25*i,-459.5+25*j),1.65,"#acbfc8")
    line(*xy(-57,-171),*xy(545,-171),MUTED,1.5)
    plate(135,-50,130,130,"#546b80","Rack A")
    plate(325,-50,130,130,"#546b80","Rack B")
    plate(0,0,80,120,MUTED,"04")
    plate(460,0,80,120,MUTED,"03")
    plate(495,-171,100,105,"#3b5065","Scanner")
    plate(256.93,-348.63,220,120,NAVY,"Arm")
    plate(481.5,-409.5,70,70,TEAL)
    for x in [456.5,506.5]:
        for y in [-434.5,-384.5]:
            circle(*xy(x,y),3.4,"#fffdf6")
    top=xy(481.5,-409.5)
    cam=xy(*spec["eye"][:2])
    line(*top,*cam,NAVY,6)
    circle(*cam,8,ORANGE)
    arrow(cam,xy(230,-50),ORANGE)
    label(443,650,"D415",17,TEAL,True)
    line(493,653,530,630,TEAL,1.5)
    label(236,110,"Original plate",12,MUTED,True)
    box(341,99,185,28,"#e1ecf1")
    label(347,110,"New plate   /   arm side",13,MUTED,True)
    label(28,62,"Base center    (481.5, -409.5)        |        Plate surface Z = 773",16,NAVY,True)
    label(28,35,"+X points up. +Y points left. Equipment outlines are simplified.",13,MUTED)
    line(655,32,655,698,METAL,1)
    label(684,697,"02    Bolt pattern    /    New plate, upper right corner",16,NAVY,True)
    x0,y0,s=961,653,2.05
    box(x0-125*s,y0-125*s,125*s,125*s,ICE)
    line(x0-125*s,y0,x0,y0,NAVY,2)
    line(x0,y0,x0,y0-125*s,NAVY,2)
    box(x0-98.5*s,y0-98.5*s,70*s,70*s,"#99ded4",4)
    for i in range(5):
        for j in range(5):
            xx=x0-(13.5+25*i)*s
            yy=y0-(13.5+25*j)*s
            use=i in [1,3] and j in [1,3]
            circle(xx,yy,7 if use else 4.5,TEAL if use else "#adc2cd")
        label(xx,y0+7,str(i+1),12,MUTED,True,True)
        label(x0+13,y0-(13.5+25*i)*s-4,str(i+1),12,MUTED,True,True)
    label(997,622,"From both edges",16,NAVY,True)
    label(997,592,"Holes 2 and 4",18,TEAL,True)
    label(997,562,"Pitch 25",14,MUTED)
    label(997,538,"Bolt square 50 x 50",14,MUTED)
    label(997,514,"Base 70 x 70",14,MUTED)
    label(997,473,"Center inset",14,NAVY,True)
    label(997,448,"63.5 from each edge",14,MUTED)
    label(686,370,"Hole X   456.5, 506.5       /       Y   -434.5, -384.5",15,NAVY,True)
    line(685,346,1162,346,METAL)
    label(685,315,"03    Aim and connect",17,NAVY,True)
    for k,sentence in enumerate(["Align the base with the grid. Tighten the post from below.",
        "Turn the head 30.4° toward A from the direction of the racks.",
        "Yaw is 120.4° counterclockwise from +X. Pitch is 30° down.",
        "Center the RGB image between the two racks. Verify the grip,",
        "lift and release views. Route USB outboard, then down the post.",
        "Check actual bolt threads, cable sweep and overhead clearance."]):
        label(685,282-25*k,sentence,14,MUTED)
    box(681,43,487,85,"#e2f2f0",6)
    label(696,98,"Nominal RGB center    /    333 mm above plate",15,TEAL,True)
    label(696,69,"Keep the existing overhead D455 in place.",14,NAVY)
    c.showPage()
    c.save()
    doc=pymupdf.open(root/"Installation.pdf")
    doc[0].get_pixmap(matrix=pymupdf.Matrix(1.2,1.2)).save(root/"Location.png")


if __name__=="__main__":
    render(Path(sys.argv[1]))
