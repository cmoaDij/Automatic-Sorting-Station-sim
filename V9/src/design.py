"""V9 in the registered 4.4 mm entry frame. Lengths are millimetres."""

import argparse
import json
from itertools import combinations
from math import hypot, sqrt

import cadquery as cq
import numpy as np
import trimesh
from shapely.geometry import Polygon, Point

from common import ROOT, sha

Z8 = -5.45
ENTRY = 4.4
H = 6.18
EDGE = 0.20
S = 0.040
L = hypot(1, S)
RT = sqrt(2)
T = 0.40
W = 2.8
OFFSET = 0.30
MOUNT = 17.0
UPPER = (5.29, 0.40)
LOWER = (5.99, -5.22)


def rotate(part, j):
    return part.rotate((0, 0, 0), (1, 0, 0), (2 * j - 3) * MOUNT)


def arrange(part, j):
    return part if j == 1 else part.rotate((0, 0, 0), (0, 0, 1), 180)


def polygon(points):
    return cq.Wire.makePolygon([cq.Vector(*p) for p in points], close=True)


def cushion(r, a, length):
    d = r - S * a
    center = np.array([(d + OFFSET) / RT, (d - OFFSET) / RT, a])
    half = np.array([1.0, -1.0, 0.0]) * (W / (2 * RT))
    rise = np.array([-S / RT, -S / RT, 1.0]) * (length / L)
    normal = np.array([1.0 / RT, 1.0 / RT, S]) * (T / L)
    face = [center - half, center + half, center + half + rise, center - half + rise]
    return cq.Solid.extrudeLinear(polygon(face), [], tuple(normal))


def extension(end):
    # Continue the existing lower seat's 0.040 taper, staying inside the old XY envelope.
    top = Z8 + 0.25

    def diag(z):
        return LOWER[0] + T * L - S * z

    edge = [(diag(end), end), (diag(top), top), (10.0, top), (10.0, end)]
    slab = cq.Workplane("XZ").polyline(edge).close().extrude(8.0, both=True).val()
    slab = slab.rotate((0, 0, 0), (0, 0, 1), 45.0)
    border = [(0, 0), (H, 0), (H, H - EDGE), (H - EDGE, H), (0, H)]
    mask = cq.Workplane("XY", origin=(0, 0, end)).polyline(border).close().extrude(top - end).val()
    return slab.intersect(mask).clean()


def rail(end, slope):
    # Tangent t = (x-y)/sqrt(2). Start at -1.25, outside the pad's -1.10 edge.
    # Fill the unused part of the fork towards x=2.70, leaving the outer walls unchanged.
    def y(x, z):
        d = LOWER[0] + T * L - S * z
        return (RT * (d + 1.25 * slope) - (1 - slope) * x) / (1 + slope)

    base = polygon(
        [(2.7, y(2.7, end), end), (4.55, y(4.55, end), end), (4.55, 7.0, end), (2.7, 7.0, end)]
    )
    up = 0.6 - end
    body = cq.Solid.extrudeLinear(base, [], (0.0, -RT * S * up / (1 + slope), up))
    return body.intersect(cq.Solid.makeBox(5.0, H, up, (0.0, 0.0, end))).clean()


def chamfer(end, offset, slope, sign):
    # C2 oblique relief cuts in the compensated frame. Land is checked on the lip below.
    y = offset - slope * (1.0 - 5.1)
    y1 = y + sign * 3.2
    w = polygon([(1.0, y, end - 2.0), (1.0, y, end), (1.0, y1, end + 0.8), (1.0, y1, end - 2.0)])
    return cq.Solid.extrudeLinear(w, [], (6.0, -6.0 * slope, 0.0))


def export(part, path, count=1):
    assert part.isValid() and len(part.Solids()) == count, path
    cq.exporters.export(part, str(path))
    back = cq.importers.importStep(str(path)).val()
    assert back.isValid() and len(back.Solids()) == count
    assert abs(back.Volume() - part.Volume()) < 0.01
    return back


def fit(jaw, pads, end):
    # Corner, shoulder and lower cylindrical band of the archived cap envelope.
    zr = [
        (-20, 6.05),
        (-7.90, 6.05),
        (-1.50, 5.78),
        (-0.70, 5.01),
        (2.75, 4.872),
        (3.05, 4.86),
        (3.70, 4.5),
    ]
    contour = [(0.0, -20.0), *((r, z) for z, r in zr), (0.0, 3.70)]
    cap = cq.Workplane("XZ").polyline(contour).close().revolve(360, (0, 0), (0, 1)).val()
    cushion_set = cq.Compound.makeCompound(pads)
    gaps = []
    for w in (4.4, 3.4, 3.0, 2.8):
        for dz in (-0.3, 0.0, 0.3):
            d = ((w - ENTRY) / 2, 0.0, dz)
            h = jaw.translate(d).distance(cap)
            p = cushion_set.translate(d).distance(cap)
            gaps.append(dict(width=w, dz=dz, hard=h, pad=p))
            if w >= 3.0:
                assert h > 0
            if w == ENTRY:
                assert p > 0.22
    ends = [f for f in jaw.Faces() if abs(f.Center().z - end) < 1e-5]
    assert len(ends) == 2
    foot = max(ends, key=lambda f: f.Center().y)
    tip = np.array([p.toTuple()[:2] for p in foot.Vertices()])
    press = Polygon(tip - [5.1, 0.0]).convex_hull
    rmin = press.distance(Point(0.0, 0.0))
    rmax = np.linalg.norm(tip - [5.1, 0.0], axis=1).max()
    assert abs(press.area - foot.Area()) < 1e-6
    assert rmin >= 3.501 and rmax <= 4.498
    return dict(
        cap_gaps=gaps,
        land_area_mm2=press.area,
        lip_min_r_mm=rmin,
        lip_max_r_mm=rmax,
        vertical_to_divider_mm=11.3 + end,
        pad_xy_max_mm=max(p.BoundingBox().xmax for p in pads),
    )


def build(folder, length, drop, rib, lower_length):
    folder.mkdir(exist_ok=True, parents=True)
    end = Z8 - length
    bands = [UPPER, (LOWER[0], LOWER[1] - drop)]
    lengths = [W, lower_length]
    pads = []
    for (r, z), height in zip(bands, lengths):
        c = cushion(r, z, height)
        pads.extend((c, c.mirror("XZ")))
    extra = extension(end)
    if rib:
        extra = extra.fuse(rail(end, rib)).clean()
    tools = [chamfer(end, 3.705, 0.27, -1), chamfer(end, 4.285, 0.12, 1)]
    tools += [x.mirror("XZ") for x in tools]
    mount = cq.Solid.makeBox(110, 110, 90, (-55, -55, 30.02))
    report = dict(
        extension_mm=length,
        lower_shift_mm=drop,
        end_z_mm=end,
        bands=bands,
        rib=rib,
        pad_center_span_z_mm=bands[0][1] - bands[1][1] + (W - lower_length) / (2 * L),
        entry_mm=ENTRY,
        pad_mm=T,
        pad_lengths_mm=lengths,
        pad_width_mm=W,
        pad_offset_mm=OFFSET,
        pad_slope=S,
        jaws=[],
        assembly=[],
    )
    assembly = []
    for j in (1, 2):
        # Trim the released V9 solid above the extension, retaining its mounting datums.
        source = ROOT / "parts" / "hard" / f"V9_J{j}.step"
        released = cq.importers.importStep(str(source)).val()
        plane = cq.Solid.makeBox(120, 120, 200, (-60, -60, Z8 + 0.20))
        original = released.intersect(rotate(plane, j)).clean()
        solid = original.fuse(rotate(extra, j), rotate(extra.mirror("XZ"), j)).clean()
        solid = solid.cut(*[rotate(tool, j) for tool in tools]).clean()
        path = folder / f"V9_J{j}.step"
        jaw = export(solid, path)
        work = rotate(jaw, 3 - j)
        a, b = original.intersect(mount), jaw.intersect(mount)
        delta = a.cut(b).Volume() + b.cut(a).Volume()
        assert delta < 1e-4
        assert abs(work.BoundingBox().zmin - end) < 1e-4
        assert jaw.Volume() > original.Volume()
        if (length, drop, rib, lower_length) == (2.2, 1.88, 0.6, 4.4):
            assert jaw.cut(released).Volume() + released.cut(jaw).Volume() < 1.0e-4
        mesh = path.with_suffix(".stl")
        jaw.exportStl(str(mesh), tolerance=0.003, angularTolerance=0.038, relative=False)
        tr = trimesh.load_mesh(mesh)
        assert tr.is_volume and tr.body_count == 1 and abs(tr.volume - jaw.Volume()) < 0.30
        areas = []
        for i, pad in enumerate(pads):
            assert work.intersect(pad).Volume() < 1e-6
            bond = max(work.intersect(f).Area() for f in pad.Faces())
            assert abs(bond - W * lengths[i // 2]) < 0.001, bond
            areas.append(bond)
        item = dict(
            jaw=j,
            source=sha(source),
            step=sha(path),
            stl=sha(mesh),
            mount_mm3=original.Volume(),
            v9_mm3=jaw.Volume(),
            stl_mm3=float(tr.volume),
            mount_delta_mm3=delta,
            bond_mm2=areas,
            triangles=len(tr.faces),
            watertight=tr.is_watertight,
            bodies=int(tr.body_count),
        )
        report["jaws"].append(item)
        assembly.append([arrange(p, j) for p in [jaw, *(rotate(p, j) for p in pads)]])
        if j == 1:
            report.update(fit(work, pads, end))
        print(item, flush=True)
    if lower_length == W:
        export(cq.Solid.makeBox(W, W, T), folder / "Pad_x8.step")
    else:
        export(cq.Solid.makeBox(W, W, T), folder / "Upper_x4.step")
        export(cq.Solid.makeBox(W, lower_length, T), folder / "Lower_x4.step")
    for w, name in ((ENTRY, "entry"), (3.0, "free"), (0.0, "closed")):
        groups = [
            [p.translate((sign * (w - ENTRY) / 2, 0, 0)) for p in parts]
            for sign, parts in zip((1, -1), assembly)
        ]
        clearance = min(x.distance(y) for x in groups[0] for y in groups[1])
        assert clearance > 0
        shapes = groups[0] + groups[1]
        if w == ENTRY:
            for x, y in combinations(shapes, 2):
                assert x.intersect(y).Volume() < 1e-6
        pair = export(cq.Compound.makeCompound(shapes), folder / f"review_{name}.step", 10)
        for original, back in zip(shapes, pair.Solids()):
            assert (original.Center() - back.Center()).Length < 1e-4
        report["assembly"].append(dict(state=name, width_mm=w, air_gap_mm=clearance))
    (folder / "cad.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        "span / vertical / lip area",
        report["pad_center_span_z_mm"],
        report["vertical_to_divider_mm"],
        report["land_area_mm2"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name", nargs="?", default="rebuild")
    cli.add_argument("--length", type=float, default=2.2)
    cli.add_argument("--drop", type=float, default=1.88)
    cli.add_argument("--lower", type=float, default=4.4)
    opt = cli.parse_args()
    if not opt.name.isidentifier():
        cli.error("Use a new folder name inside work.")
    build(ROOT / "work" / opt.name, opt.length, opt.drop, 0.6, opt.lower)
