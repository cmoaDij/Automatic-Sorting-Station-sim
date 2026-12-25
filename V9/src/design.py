"""Regenerate V9's working ends. The two released V9 STEPs supply the mounting geometry.
All lengths in mm. Outputs stay under work/. No external reference or earlier jaw files required.
"""

import argparse
import json
from math import sqrt

import cadquery as cq
import trimesh

from common import ROOT

PINS = ROOT / "parts/hard"
RT = sqrt(2.0)
SPLIT = -5.30


def turn(body, j):
    return body.rotate((0, 0, 0), (1, 0, 0), (2 * j - 3) * 17.0)


def wire(points):
    return cq.Wire.makePolygon([cq.Vector(*xyz) for xyz in points], close=True)


def bearing(band, centre, width):
    lo, hi, r, s, h, seat = (band[k] for k in ("z0", "z1", "r", "slope", "run", "seat"))
    t = centre - width / 2
    profile = [
        (lo, seat - 0.04 * lo),
        (lo + h, r - s * (lo + h)),
        (hi - h, r - s * (hi - h)),
        (hi, seat - 0.04 * hi),
    ]
    path = wire([((d + t) / RT, (d - t) / RT, z) for z, d in profile])
    return cq.Solid.extrudeLinear(path, [], (width / RT, -width / RT, 0.0))


def both(items):
    return [f for part in items for f in (part, part.mirror("XZ"))]


def end_profile(spec, end):
    # Cross-section of the outer beam and inner rail. The inclined side cut
    # meets the unmodified part at a fixed height in the compensated frame.
    seat = spec["bands"][1]["seat"]
    ref = spec["end_z_mm"]
    base = spec["foot_y_mm"]
    root = spec["wall_y_mm"]
    seam = base + (root - base) * (SPLIT - ref) / (0.32 - ref)

    def leg(z):
        return seat - 0.04 * z

    edge = wire([(leg(end), -8, end), (leg(SPLIT), -8, SPLIT), (10, -8, SPLIT), (10, -8, end)])
    flat = cq.Solid.extrudeLinear(edge, [], (0, 16, 0)).rotate((0, 0, 0), (0, 0, 1), 45)
    rim = [(0, 0), (6.18, 0), (6.18, 5.98), (5.98, 6.18), (0, 6.18)]
    mask = cq.Workplane("XY", origin=(0, 0, end)).polyline(rim).close().extrude(SPLIT - end).val()
    flat = flat.intersect(mask)

    def y(x):
        return (RT * (leg(end) + 1.25 * 0.6) - 0.4 * x) / 1.6

    start = wire([(2.7, y(2.7), end), (4.55, y(4.55), end), (4.55, 7.0, end), (2.7, 7.0, end)])
    rise = SPLIT - end
    rail = cq.Solid.extrudeLinear(start, [], (0, -RT * 0.04 * rise / 1.6, rise)).intersect(mask)
    shell = flat.fuse(rail).clean()
    relief = (
        cq.Workplane("YZ")
        .polyline([(base, end), (seam, SPLIT), (10, SPLIT), (10, end)])
        .close()
        .extrude(14.0, both=True)
        .val()
    )
    tools = [relief]
    for intercept, slope, sign in ((3.705, 0.27, -1), (4.285, 0.12, 1)):
        y0 = intercept - slope * (1.0 - 5.1)
        y1 = y0 + 3.2 * sign
        start = wire([(1, y0, end - 2), (1, y0, end), (1, y1, end + 0.8), (1, y1, end - 2)])
        tools.append(cq.Solid.extrudeLinear(start, [], (6.0, -6.0 * slope, 0.0)))
    return shell.cut(*tools).clean()


def rebuild(master, j, spec, extra):
    original = turn(master, 3 - j)
    width = spec["width_mm"]
    centre = spec["tangent_center_mm"]
    lands = both([bearing(b, centre, width) for b in spec["bands"]])
    plain = original.cut(*lands).clean()
    # Integrate the small feature itself to avoid subtracting two curved mounts.
    assert abs(original.cut(plain).Volume() - sum(f.Volume() for f in lands)) < 1.0e-4
    assert plain.cut(original).Volume() < 1.0e-5
    upper = plain.intersect(cq.Solid.makeBox(140, 140, 110, (-70, -70, SPLIT)))
    end = spec["end_z_mm"] - extra
    tip = end_profile(spec, end)
    new = upper.fuse(tip, tip.mirror("XZ")).clean()
    low = spec["bands"][1]
    shifted = dict(low, z0=low["z0"] - extra)
    # The inclined face follows a constant radius intercept. Its deep end
    # and the two lead-outs are included in the one-piece boolean union.
    lands[2:] = both([bearing(shifted, centre, width)])
    finished = new.fuse(*lands).clean()
    assert abs(finished.cut(new).Volume() - sum(f.Volume() for f in lands)) < 1.0e-4
    assert new.cut(finished).Volume() < 1.0e-5
    assert finished.isValid() and len(finished.Solids()) == 1
    assert abs(finished.BoundingBox().zmin - end) < 1.0e-5
    return turn(finished, j)


def export(body, path, count):
    cq.exporters.export(body, str(path))
    back = cq.importers.importStep(str(path)).val()
    assert back.isValid() and len(back.Solids()) == count
    assert abs(body.Volume() - back.Volume()) < 0.01
    return back


def build(extra=0.0):
    spec = json.loads((ROOT / "design.json").read_bytes())
    out = ROOT / "work" / ("rebuild" if extra == 0 else "study")
    out.mkdir(parents=True, exist_ok=True)
    pair = []
    for j in (1, 2):
        name = f"V9_J{j}"
        master = cq.importers.importStep(str(PINS / (name + ".step"))).val()
        part = rebuild(master, j, spec, extra)
        checked = export(part, out / (name + ".step"), 1)
        if extra == 0:
            # Independent boolean difference in both directions after STEP round trip.
            error = checked.cut(master).Volume() + master.cut(checked).Volume()
            assert error < 1.0e-4, error
            print(name, "symmetric difference (mm^3)", round(error, 8))
        stl = out / (name + ".stl")
        checked.exportStl(str(stl), tolerance=0.003, angularTolerance=0.038, relative=False)
        mesh = trimesh.load_mesh(stl)
        assert (
            mesh.is_volume and mesh.body_count == 1 and abs(mesh.volume - checked.Volume()) < 0.30
        )
        pair.append(checked if j == 1 else checked.rotate((0, 0, 0), (0, 0, 1), 180))
    for slide, label in ((4.4, "entry"), (3.0, "free"), (0.0, "closed")):
        members = [p.translate((sign * (slide - 4.4) / 2, 0, 0)) for p, sign in zip(pair, (1, -1))]
        gap = members[0].distance(members[1])
        assert gap > 0
        export(cq.Compound.makeCompound(members), out / f"review_{label}.step", 2)
        print(label, "solid-to-solid gap (mm)", round(gap, 6))
    print("Tip below cap (mm)", spec["tip_below_cap_mm"] + extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--extra-mm",
        type=float,
        default=0.0,
        help="Engineering study only. Does not update the frozen simulation or printable release.",
    )
    a = parser.parse_args()
    build(a.extra_mm)
