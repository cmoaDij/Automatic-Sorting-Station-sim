"""Deterministic local experiments for the six-command pickup candidate."""
import argparse
from itertools import product
import json
from pathlib import Path



SITES = ("AF5", "BE1", "BA1", "BF6")
AXES = {"xp": (1, 0), "xm": (-1, 0), "yp": (0, 1), "ym": (0, -1)}


def case(src, group, suffix, xy=(0., 0.), **kwargs):
    return dict(name=f"{src}_{group}_{suffix}", source=src,
                destination="BF6" if src.startswith("A") else "AF5",
                pick_mm=list(xy)) | kwargs


def axes():
    for size, src, (direction, unit) in product((50, 150, 200, 250, 300), SITES, AXES.items()):
        yield case(src, direction, size, [x*size/1000 for x in unit])


def stress():
    for src in SITES:
        for mm, sx, sy in product((.1/2**.5, .1), (1, -1), (1, -1)):
            yield case(src, "diag", f"{round(mm*1000)}_{sx}_{sy}", (sx*mm, sy*mm))
        for sign in (1, -1):
            for size in (100, 300, 600):
                yield case(src, "z", size*sign, z_mm=size*sign/1000)
            yield case(src, "tilt", sign, tilt_deg=sign*.2)
            for group, pose in (("shift", [.2*sign, 0., 0.]), ("yaw", [0., 0., .2*sign])):
                yield case(src, group, sign, rack=src[0], rack_pose=pose)
                yield case(src, group+"fit", sign, rack=src[0], rack_pose=pose, fit_mm=.20)
            yield case(src, "mix", sign, (.05*sign, -.05), rack=src[0],
                       rack_pose=[-.05*sign, .05, .05*sign], z_mm=.1*sign, tilt_deg=.2*sign)
        # The same occupied cell with the vacancy moved to the opposite corner.
        yield case(src, "heading", "A1", destination=("BA1" if src[0]=="A" else "AA1"))


def controls():
    yield case("AF5", "xp", 50, (.05, 0.))
    yield case("BE1", "ym", 150, (0., -.15))
    yield case("BA1", "z", 100, z_mm=.1)
    yield case("BF6", "yaw", 1, rack="B", rack_pose=[0., 0., .2])
    yield case("BA1", "tilt", -1, tilt_deg=-.2)
    yield case("AF5", "diag", "71_1_1", (.1/2**.5, .1/2**.5))
    yield case("BE1", "mix", 1, (.05, -.05), rack="B", rack_pose=[-.05, .05, .05],
               z_mm=.1, tilt_deg=.2)
    yield case("BA1", "shiftfit", -1, rack="B", rack_pose=[-.2, 0., 0.], fit_mm=.20)


def refine(root):
    # Bracket both first contact and loss of grip/strict pass. Retain reversals.
    for src, (key, unit) in product(SITES, AXES.items()):
        states = {}
        for n in range(0, 301, 50):
            if n in (0, 100):
                path = root / "slow" / f"pick_{src}_{key if n else 'n'}"
            else:
                path = root / "stress" / f"{src}_{key}_{n}"
            r = json.loads((path / "result/report.json").read_text())
            states[n] = "fail" if not r["success"] else "touch" if r["contacts"] else "clear"
        for n in range(50, 301, 50):
            if states[n] != states[n-50]:
                for u in range(n-40, n, 10):
                    yield case(src, key, u, [x*u/1000 for x in unit])


def write(path, cases):
    cases = list(cases)
    if len({c["name"] for c in cases}) != len(cases):
        raise ValueError("Duplicate case ID")
    with path.open("x") as f:
        json.dump(cases, f, indent=2)
    print(path, len(cases))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=["plan", "refine"])
    a = p.parse_args()
    if a.phase == "plan":
        pilot = list(controls())
        rest = [c for c in [*axes(), *stress()] if c not in pilot]
        if len(rest) != 80 + 4*27 - len(pilot):
            raise ValueError("Check pilot membership")
        write(a.root/"pilot.json", pilot)
        write(a.root/"stress.json", rest)
    else:
        write(a.root/"refine.json", refine(a.root))
