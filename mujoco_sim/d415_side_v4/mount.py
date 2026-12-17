"""Three printed D415 stand parts and reference hardware, all dimensions in mm."""
import math

import cadquery as cq

O = (0, 0, 0)
X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
BASE_XYZ = (481.5, -409.5, 773.)
YAW = 120.40039952652786
PITCH = 30.
TOP = 310.
BACK = (58., 0., TOP + 33.)
TRIPOD = 10.18  # From the rear face. The ROS housing has 9.87 mm to the front.
BOTTOM = -11.5
SEAT = 6.
M6_PATTERN = [(x, y) for x in (-25, 25) for y in (-25, 25)]
LOWER = (112., 156.)
UPPER = (268., TOP)
CROSS_BOLTS = [z for a, b in (LOWER, UPPER) for z in (a + 10, b - 10)]
HALF = 15.  # Half the mast thickness along the fasteners.
HEAD_SEAT = HALF-7
NUT_SEAT = -HALF+6
LENGTH = 25.
WASHER = 1.
LOCKNUT = 5.
NUT_AF = 8.
PARTS = ("Base", "Post", "Head")
COLORS = {
    "Base": (.16, .28, .39), "Post": (.56, .67, .74), "Head": (.018, .56, .52),
    "D415": (.15, .19, .23), "USB": (.90, .45, .12), "steel": (.75, .79, .82),
    "tripod": (.91, .55, .15),
}


def box(x, y, z, center, radius=0):
    b = cq.Workplane().box(x, y, z)
    if radius:
        b = b.edges("|Z").fillet(radius)
    return b.translate(center)


def cyl(d, length, origin, axis=Z):
    return cq.Workplane(obj=cq.Solid.makeCylinder(d/2, length, origin, axis))


def in_camera(obj):
    """Camera axes are forward, left and up. Origin is the center of the back."""
    return obj.rotate(O, Y, PITCH).translate(BACK).rotate(O, Z, YAW)


def hex_prism(af, depth, x, z):
    return cq.Workplane("YZ", origin=(x, 0, z)).polygon(6, af, circumscribed=True).extrude(depth)


def spine(z0, z1):
    return box(2*HALF, 34, z1-z0, (0, 0, (z1+z0)/2), 2)


def joint(lower, upper, span, sign):
    """Clamp the broad faces at X=0. The bottom shoulder carries the weight."""
    z0, z1 = span
    h = z1 - z0
    # A single off-axis key fits only the matching open channel. Leave 0.25
    # each side, 0.4 at the root and 0.4 above the tongue for the lower stop.
    lower = lower.cut(box(20, 40, h+1, (-sign*10, 0, z0+(h+1)/2)))
    lower = lower.union(box(4, 5, h-.4, (-sign, 9.5, z0+(h-.4)/2)))
    upper = upper.cut(box(20, 40, h+1, (sign*10, 0, z1-(h+1)/2)))
    upper = upper.cut(box(5, 5.5, h+1, (-sign*.9, 9.5, z1-(h+1)/2)))
    return lower, upper


def foot():
    base = box(70, 70, 10, (0, 0, 5), 4)
    # The clipped corner points out to the intersection of the +X and -Y edges.
    marker = cq.Workplane().polyline([(26, -36), (36, -36), (36, -26)]).close().extrude(11)
    base = base.cut(marker)
    for x, y in M6_PATTERN:
        base = base.cut(cyl(6.6, 12, (x, y, -1)))
    base = base.union(spine(9, LOWER[1]-.4))
    for angle in (0, 90, 180, 270):
        rib = (cq.Workplane("XZ").polyline([(13, 9), (32, 9), (32, 13), (13, 52)])
               .close().extrude(4, both=True))
        base = base.union(rib.rotate(O, Z, angle))
    return base


def cradle():
    # Two rear pads set the back plane. Short front keepers limit rotation
    # without covering the lenses. The open ends clear the outboard connector.
    tray = box(30, 70, SEAT, (8.5, 0, BOTTOM-SEAT/2), 2)
    tray = tray.cut(cyl(7, SEAT+2, (TRIPOD, 0, BOTTOM-SEAT-1)))
    tray = tray.union(box(5.7, 66, 20.5, (-3.65, 0, -6.75), 1))
    for s in (-1, 1):
        tray = tray.cut(box(10.6, 20, 9, (10.5, 19.5*s, -14.5), 2))
        tray = tray.union(box(2, 9, 10, (-1, 28*s, -1.5)))
        lip = (cq.Workplane("XZ").polyline([(20.35, -12.5), (23.5, -12.5),
                (23.5, -6), (21.15, -6), (20.35, -6.8)])
               .close().extrude(4, both=True).translate((0, s*28, 0)))
        tray = tray.union(lip)
    return in_camera(tray)


def head():
    block = spine(UPPER[0], TOP).union(box(34, 38, 12, (0, 0, TOP+6), 3))
    # Land the web inside the rear wall, behind the tripod screw path.
    def end(height):
        a = math.radians(PITCH)
        return (BACK[0]-4*math.cos(a)+height*math.sin(a),
                BACK[2]+4*math.sin(a)+height*math.cos(a))
    profile = [(-11, TOP+8), (8, TOP+4), end(-16), end(2), (34, TOP+32)]
    web = cq.Workplane("XZ").polyline(profile).close().extrude(10, both=True)
    return block.union(web.rotate(O, Z, YAW)).union(cradle())


def printed():
    base, post = joint(foot(), spine(LOWER[0], TOP-.4), LOWER, 1)
    post, carrier = joint(post, head(), UPPER, -1)
    # The post carries both pairs of nuts. Insert all screws from +X.
    for z in CROSS_BOLTS:
        bore = cyl(5.5, 2*HALF+2, (-HALF-1, 0, z), X)
        pocket = hex_prism(NUT_AF+.5, NUT_SEAT+HALF+1, -HALF-1, z)
        post = post.cut(bore).cut(pocket)
        counterbore = cyl(14, HALF-HEAD_SEAT+1, (HEAD_SEAT, 0, z), X)
        if z < LOWER[1]:
            base = base.cut(bore).cut(counterbore)
        else:
            carrier = carrier.cut(bore).cut(counterbore)
    return dict(Base=base, Post=post, Head=carrier)


def camera():
    # Simplified D415 envelope, tripod insert and nominal RGB aperture.
    shell = box(20.05, 99, 23, (10.025, 0, 0)).edges("|X").fillet(10.5)
    shell = shell.cut(cyl(6.35, 10.5, (TRIPOD, 0, BOTTOM-1)))
    for y, r in ((-35, 3.), (-8, 3.5), (20, 3.), (35, 3.5)):
        shell = shell.cut(cyl(2*r, 1, (19.55, y, 0), X))
    usb = box(13, 32, 10, (10, -65.5, 0)).edges("|Y").fillet(1.8)
    return {"D415": in_camera(shell), "USB": in_camera(usb)}


def socket_cap(d, length, head_d, key):
    """Smooth major diameter with a hex recess. Shaft points down from Z=0."""
    obj = cyl(d, length, (0, 0, -length)).union(cyl(head_d, d, O))
    recess = cq.Workplane().polygon(6, key, circumscribed=True).extrude(d).translate((0, 0, d/2))
    return obj.cut(recess)


def hardware():
    pieces = {}
    m6 = socket_cap(6, 20, 10, 5)
    w6 = cq.Workplane().circle(6).circle(3.2).extrude(1.6)
    for i, (x, y) in enumerate(M6_PATTERN, 1):
        pieces[f"M6x20_{i}"] = m6.translate((x, y, 11.6))
        pieces[f"M6_washer_{i}"] = w6.translate((x, y, 10))
    m5 = socket_cap(5, LENGTH, 8.5, 4).rotate(O, Y, 90)
    w5 = cq.Workplane("YZ").circle(5).circle(2.65).extrude(WASHER)
    nut = hex_prism(NUT_AF, LOCKNUT, -LOCKNUT, 0).cut(cyl(5, LOCKNUT+2, (-LOCKNUT-1, 0, 0), X))
    for i, z in enumerate(CROSS_BOLTS, 1):
        pieces[f"M5x25_{i}"] = m5.translate((HEAD_SEAT+WASHER, 0, z))
        pieces[f"M5_washer_{i}"] = w5.translate((HEAD_SEAT, 0, z))
        pieces[f"M5_locknut_{i}"] = nut.translate((NUT_SEAT, 0, z))
    # The head is a representative slotted type. The fit check uses a larger
    # insertion envelope than this head so a folded ring can also pass.
    stud = cyl(16, 4, (0, 0, -4)).cut(box(18, 1.8, 2, (0, 0, -3.6)))
    stud = stud.union(cyl(4.8, 5, O)).union(cyl(6.35, 5, (0, 0, 5)))
    pieces["tripod"] = in_camera(stud.translate((TRIPOD, 0, BOTTOM-SEAT)))
    return pieces
