"""Generate the dimensioned D415 side-stand sheets in millimeters on A3 landscape."""
from math import cos, sin, radians, hypot

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas


INK = HexColor("#142c41")
DIM = HexColor("#066c82")
AUX = HexColor("#809aa9")
TINT = HexColor("#edf4f6")
WARN = HexColor("#924425")


class Sheet:
    def __init__(self, c, index, title, stock, spec):
        self.c = c
        c.scale(mm, mm)
        c.setLineJoin(1)
        self.box(9, 9, 402, 279)
        self.line(9, 254, 411, 254, INK, .5)
        self.line(9, 29, 411, 29, INK, .5)
        self.line(292, 29, 292, 254, AUX, .25)
        self.text(18, 280, "PIPER-X   /   D415 SIDE STAND", 11, DIM, bold=True)
        self.text(18, 266, title, 24, INK, bold=True)
        for x, key, val in [(217, "MATERIAL", stock), (307, "QUANTITY", "1"),
                            (349, "PART", f"D415-S0{index}")]:
            self.text(x, 279, key, 9, DIM, bold=True)
            self.text(x, 267, val, 14, INK, bold=True)
        self.text(18, 19, "PROTOTYPE    /    REV 01", 11, INK, bold=True)
        self.text(97, 19, "All dimensions in mm. Use stated dimensions.", 10)
        self.text(247, 19, spec, 10, DIM, bold=True)
        self.text(402, 19, f"A3     /     {index} OF 3", 11, INK, "r", True)

    def text(self, x, y, s, pt=11, color=INK, align="l", bold=False):
        c = self.c
        c.setFillColor(color)
        c.setFont("Helvetica-Bold" if bold else "Helvetica", pt/mm)
        {"l": c.drawString, "c": c.drawCentredString, "r": c.drawRightString}[align](x, y-pt/mm*.33, s)

    def line(self, x, y, x2, y2, color=AUX, weight=.22, dash=()):
        c = self.c
        c.setStrokeColor(color)
        c.setLineWidth(weight)
        c.setDash(dash)
        c.line(x, y, x2, y2)
        c.setDash()

    def box(self, x, y, w, h, radius=0, fill=None, stroke=INK):
        c = self.c
        c.setLineWidth(.48)
        if fill:
            c.setFillColor(fill)
        if stroke:
            c.setStrokeColor(stroke)
        c.roundRect(x, y, w, h, radius, stroke=int(bool(stroke)), fill=int(bool(fill)))

    def polygon(self, points, fill, stroke=None):
        c = self.c
        p = c.beginPath()
        p.moveTo(*points[0])
        for point in points[1:]:
            p.lineTo(*point)
        p.close()
        c.setFillColor(fill)
        if stroke:
            c.setLineWidth(.46)
            c.setStrokeColor(stroke)
        c.drawPath(p, fill=1, stroke=int(bool(stroke)))

    def center(self, *xy):
        self.line(*xy, DIM, .21, [5, 1, 1, 1])

    def bore(self, x, y, radius, outer=None):
        c = self.c
        c.setFillColor(white)
        c.setStrokeColor(INK)
        c.setLineWidth(.45)
        if outer:
            c.circle(x, y, outer, fill=1)
        c.circle(x, y, radius, fill=1)
        d = (outer or radius) + 2
        self.line(x-d, y, x+d, y, DIM)
        self.line(x, y-d, x, y+d, DIM)

    def arrow(self, x, y, dx, dy):
        scale = 2.8 / hypot(dx, dy)
        u, v = dx*scale, dy*scale
        self.polygon([(x,y),(x+u-v*.21,y+v+u*.21),(x+u+v*.21,y+v-u*.21)], DIM)

    def hdim(self, a, b, start, y, label):
        sign = 1 if y > start else -1
        for x in [a,b]:
            self.line(x, start+sign, x, y+sign*2)
        self.line(a, y, b, y, DIM)
        self.arrow(a, y, 1, 0)
        self.arrow(b, y, -1, 0)
        self.text((a+b)/2, y+3.4, label, 11, DIM, "c", True)

    def vdim(self, a, b, start, x, label):
        sign = 1 if x > start else -1
        for y in [a,b]:
            self.line(start+sign, y, x+sign*2, y)
        self.line(x, a, x, b, DIM)
        self.arrow(x, a, 0, 1)
        self.arrow(x, b, 0, -1)
        self.c.saveState()
        self.c.translate(x-3.2,(a+b)/2)
        self.c.rotate(90)
        self.text(0, 0, label, 11, DIM, "c", True)
        self.c.restoreState()

    def leader(self, x, y, a, b, label, right=True):
        self.line(x, y, a, b, DIM)
        self.arrow(x, y, a-x, b-y)
        s = 1 if right else -1
        self.line(a, b, a+5*s, b, DIM)
        self.text(a+7*s, b, label, 11, DIM, "l" if right else "r", True)

    def caption(self, x, y, text):
        self.text(x, y, text, 10, INK, bold=True)

    def notes(self, top, title, *lines, warn=False):
        color = WARN if warn else DIM
        self.box(299, top-11, 105, 11, fill=HexColor("#fff0e8") if warn else TINT, stroke=None)
        self.text(303, top-5.5, title, 11, color, bold=True)
        for k, s in enumerate(lines):
            self.text(303, top-18-7*k, s, 11)


def base(s):
    s.caption(18, 245, "UNDERSIDE   /   2:1")
    s.box(40, 75, 140, 140, 8, TINT)
    for x in (60,160):
        for y in (95,195):
            s.bore(x,y,7)
    s.center(36,145,134,145)
    s.center(141,145,184,145)
    s.center(110,70,110,219)
    for y in (129,161):
        s.bore(110,y,5.5,9.5)
    s.hdim(40,180,215,234,"70")
    s.hdim(60,160,195,223,"50")
    s.vdim(75,215,40,21,"70")
    s.vdim(95,195,60,31,"50")
    s.vdim(129,161,120,141,"16")
    s.leader(165,200,193,209,"4 x Ø7 THRU")
    s.leader(177.7,212.7,193,227,"4 x R4")
    s.leader(114.1,164.6,133,180,"2 x Ø5.5 THRU")
    for y in (70,219):
        s.line(103,y,116,y,DIM)
        s.arrow(103,y,1,0)
        s.text(119,y,"A",10,DIM,bold=True)

    # Axial section through the two post fasteners. The lower face is recessed.
    s.caption(40, 66, "SECTION A-A   /   2:1")
    def section(left,y,width,k,centers):
        s.box(left,y,width,10*k,fill=TINT)
        for cx in centers:
            a,b = 4.75*k,2.75*k
            h,z = y+5.5*k,y+10*k
            s.polygon([(cx-a,y-1),(cx-a,h),(cx-b,h),(cx-b,z+1),
                       (cx+b,z+1),(cx+b,h),(cx+a,h),(cx+a,y-1)],white)
            for sign in (-1,1):
                outer, inner = cx+sign*a,cx+sign*b
                s.line(outer,y,outer,h,INK,.48)
                s.line(outer,h,inner,h,INK,.48)
                s.line(inner,h,inner,z,INK,.48)
            s.center(cx,y-2,cx,z+2)
    section(40,40,140,2,[94,126])
    s.vdim(40,60,40,25,"10")
    s.caption(195, 161, "COUNTERBORE   /   5:1   /   BOTH HOLES")
    section(200,88,65,5,[232.5])
    s.hdim(218.75,246.25,138,148,"Ø5.5")
    s.hdim(208.75,256.25,88,76,"Ø9.5")
    s.vdim(88,115.5,256.25,281,"5.5")
    s.text(232.5, 66, "UNDERSIDE", 9, DIM, "c", True)
    s.notes(246,"BASE GEOMETRY",
            "Finish at 70 x 70 x 10. Round all four",
            "vertical edges to R4 in plan.",
            "Origin at the plate center. The two",
            "post holes lie on the Y axis.")
    s.notes(191,"M6 MOUNTING PATTERN",
            "4 x Ø7 through. Hole centers lie at",
            "X = ±25 and Y = ±25.",
            "The 50 pitch spans two steps on a",
            "25 pitch fixture plate.")
    s.notes(136,"POST FASTENERS",
            "2 x Ø5.5 through at X = 0, Y = ±8.",
            "Counterbore from below, Ø9.5 x 5.5 deep.",
            "Insert two M5 x 16 screws from below.",
            "Nominal thread engagement is 11.5.")
    s.notes(80,"VERIFY BEFORE CUTTING",
            "Confirm the fixture pitch, M6 thread and",
            "available thread depth on the actual plate.",
            "Check that screw heads sit below the base.",warn=True)


def post(s, length):
    s.caption(18,245,"SIDE ELEVATION   /   BROKEN LENGTH")
    for y, end in [(124,52),(136,212)]:
        s.polygon([(52,end),(52,y),(70,y+4),(84,y),(112,y+4),(112,end)],TINT,INK)

    def blind(x, y, direction, size):
        s.center(x,y-3*direction,x,y+46*direction)
        for sign in (-1,1):
            s.line(x+sign*size,y,x+sign*size,y+32*direction,DIM,.36,[2,1])
            u = x+sign*(size-1)
            s.line(u,y,u,y+40*direction,INK,.32,[2,1])
            s.line(u,y+40*direction,x,y+43*direction,INK,.32)
        s.line(x-size,y+32*direction,x+size,y+32*direction,DIM,.35)
    blind(82,212,-1,6)
    for x in (66,98):
        blind(x,52,1,5)
    s.vdim(52,212,52,23,f"{length:g}   CUT LENGTH")
    s.hdim(52,112,212,227,"30")
    s.vdim(180,212,112,130,"16")
    s.vdim(172,212,112,143,"20")
    s.vdim(52,84,112,130,"16")
    s.vdim(52,92,112,143,"20")
    s.hdim(66,98,52,40,"16")
    s.text(82,155,"M6",12,DIM,"c",True)
    s.text(82,107,"2 x M5",12,DIM,"c",True)

    s.caption(171,245,"TOP FACE   /   2:1")
    s.caption(171,137,"BOTTOM FACE   /   2:1")
    for y in (185,82):
        s.box(191,y-30,60,60,fill=TINT)
        s.center(187,y,255,y)
        s.center(221,y-34,221,y+34)
        s.vdim(y-30,y+30,251,266,"30")
    s.hdim(191,251,215,227,"30")
    s.bore(221,185,5)
    for x in (205,237):
        s.bore(x,82,4.2)
    s.hdim(205,237,82,118,"16")
    s.leader(225,188,233,198,"M6")
    s.leader(208,85,217,97,"2 x M5")
    s.text(221,41,"Horizontal axis in both face views is Y.",10,INK,"c")

    s.notes(246,"SOLID SQUARE BAR",
            f"Cut length {length:g}. Section 30 x 30.",
            "Machine both ends square to the post.",
            "Use the face center as the hole origin.")
    s.notes(196,"TOP END",
            "1 x M6 tapped at X = 0, Y = 0.",
            "16 full thread depth. Pilot depth 20.",
            "The M6 x 20 screw and washer clamp",
            "the printed foot after yaw adjustment.")
    s.notes(141,"BOTTOM END",
            "2 x M5 tapped at X = 0, Y = ±8.",
            "16 full thread depth. Pilot depth 20.",
            "Use the same hole axis as the base.",
            "Fit M5 x 16 from the base underside.")
    s.notes(84,"BLIND HOLES",
            "Both depths start at the end face.",
            "Allow for tap lead and check thread",
            "engagement before final assembly.",warn=True)


def head(s, pitch):
    s.caption(18,245,"PROFILE   /   X RIGHT, Z UP   /   2.2:1")
    a = radians(pitch)
    nx, nz = cos(a), -sin(a)
    ox, oz, k = 80,132,2.2

    def pt(x,z):
        return ox+x*k, oz+z*k

    def plane(u,n):
        return pt(58+u*(-nz)+n*nx,33+u*nx+n*nz)

    cx,cz = plane(0,0)
    # The wider foot and plate obscure the ends of the web in this elevation.
    s.polygon([pt(11,5),pt(35,5),plane(-10,-1),plane(10,-1),pt(24,25)],TINT,INK)
    s.box(*pt(-19,0),71*k,8*k,fill=TINT)
    s.polygon([plane(-13,0),plane(13,0),plane(13,-3.2),plane(-13,-3.2)],white,INK)
    for x in [-3.4,3.4]:
        s.line(*pt(x,0),*pt(x,8),INK,.28,[2,1])
    s.center(ox,oz-4,ox,oz+28)
    s.hdim(ox,cx,oz,120,"58")
    s.line(cx,oz,cx,cz, AUX,.21,[2,1])
    s.vdim(oz,cz,cx,275,"33")
    s.line(ox+52*k,oz,cx,oz)
    s.vdim(oz,oz+8*k,ox-19*k,26,"8")
    s.leader(*plane(9,-3.2),176,231,"3.2 PLATE",False)
    s.leader(*pt(24,25),120,202,"18 WIDE WEB",False)
    s.line(cx,cz,cx+43*nx,cz+43*nz,DIM,.4)
    s.arrow(cx+43*nx,cz+43*nz,-nx,-nz)
    s.c.setStrokeColor(DIM)
    s.c.setLineWidth(.32)
    s.c.arc(cx-23,cz-23,cx+23,cz+23,startAng=-pitch,extent=pitch)
    s.text(cx+34*cos(a/2),cz-34*sin(a/2),f"{pitch:g}°",11,DIM,"c",True)
    s.text(cx+32,cz+5,"+X",10,DIM,bold=True)
    s.c.setFillColor(DIM)
    s.c.circle(cx,cz,1,stroke=0,fill=1)

    s.caption(18,108,"FOOT INTERFACE   /   1.5:1")
    s.box(27,45,106.5,54,4.5,TINT)
    s.center(55.5,42,55.5,102)
    s.center(23,72,137.5,72)
    s.bore(55.5,72,5.1)
    s.hdim(27,55.5,45,36,"19")
    s.hdim(55.5,133.5,45,36,"52")
    s.vdim(45,99,133.5,146,"36")
    s.leader(59,76,73,87,"Ø6.8 THRU")
    s.leader(132.2,46.3,120,58,"4 x R3",False)

    s.caption(164,108,"CAMERA FACE   /   NORMAL VIEW   /   1.5:1")
    s.box(167,52,97.5,39,fill=TINT)
    s.center(163,71.5,268.5,71.5)
    for x in (182,249.5):
        s.bore(x,71.5,2.7)
    s.center(215.75,49,215.75,59)
    s.center(215.75,65,215.75,94)
    s.hdim(167,264.5,52,39,"65")
    s.hdim(182,249.5,71.5,98,"45")
    s.vdim(52,91,264.5,279,"26")
    s.text(215.75,62,"2 x Ø3.6 THRU",11,DIM,"c",True)

    s.notes(246,"PRINT AS ONE PART",
            "The STL governs all blended contours.",
            "The foot spans X = -19 to +52, Y = ±18.",
            "The web spans Y = ±9. The yaw pivot",
            "is at X = 0, Y = 0 on the post top.")
    s.notes(190,"CAMERA DATUM",
            "Rear mounting face center from the pivot",
            "X = 58, Y = 0, Z = 33.",
            f"The face normal points {pitch:g}° below +X.",
            "The plate extends 3.2 behind this plane.",
            "Drill along the normal at Y = ±22.5.")
    s.notes(127,"FASTENERS",
            "Yaw pivot uses M6 x 20 with a washer.",
            "Camera uses two M3 x 6 screws with",
            "one 0.5 washer under each screw head.")
    s.notes(79,"CHECK SCREW PROTRUSION",
            "6 - 0.5 - 3.2 = 2.3 nominal into camera.",
            "Measure before fitting. Maximum 3 mm.",
            "Do not bottom out either screw.",warn=True)


def draw(path, post_mm, pitch_deg):
    """Write a three-sheet A3 vector drawing set for the selected configuration."""
    c = Canvas(str(path), pagesize=landscape(A3), invariant=1)
    c.setTitle("D415 side stand | Part drawings")
    spec = f"Post {post_mm:g} mm    /    Pitch {pitch_deg:g}°"
    base(Sheet(c,1,"Base plate","6061 aluminum",spec))
    c.showPage()
    post(Sheet(c,2,"Upright post","6061 aluminum",spec),post_mm)
    c.showPage()
    head(Sheet(c,3,"Fixed-pitch camera head","3D print",spec),pitch_deg)
    c.save()
