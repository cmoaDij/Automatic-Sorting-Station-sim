"""Write the explicit signed and coupled error manifest, excluding the pilot."""
from itertools import product
import json
from pathlib import Path
import sys

from .batch import SITES, plan


def axis_cases(microns, sites):
    for dst, direction in product(sites, ("xp", "xm", "yp", "ym")):
        d = microns/1000 if direction[1] == "p" else -microns/1000
        xy = [d, 0.] if direction[0] == "x" else [0., d]
        yield f"{dst}_{direction}{microns:03}", dict(destination=dst, place_mm=xy)


def coarse():
    for um in [100, 150, 50, 200, 250, 300]:
        yield from axis_cases(um, SITES)
    for a, b in product([1, -1], repeat=2):
        for dst in SITES:
            key = "".join("p" if i > 0 else "m" for i in (a, b))
            yield f"{dst}_xy{key}", dict(destination=dst, place_mm=[a*.10, b*.10])
    for sign, d in [("p", 1), ("m", -1)]:
        for dst in SITES:
            for um in [50, 100]:
                yield f"{dst}_z{sign}{um:03}", dict(destination=dst, z_mm=d*um/1000)
            yield f"{dst}_axis{sign}", dict(destination=dst, axis_deg=d*.25)
            yield f"{dst}_off{sign}", dict(destination=dst, pick_mm=[.1*d, 0.])
            yield f"{dst}_cal{sign}", dict(destination=dst, calib=[d*.10, 0., d*.15])
            yield f"{dst}_mix{sign}", dict(destination=dst, calib=[.05, -.05, d*.05],
                                            place_mm=[d*.05, .05], axis_deg=d*.10,
                                            pick_mm=[0., d*.05], rack_pose=[.05, d*.05, d*.05])
    for dst in SITES:
        yield f"{dst}_shift", dict(destination=dst, rack_pose=[.20, 0., 0.])
        yield f"{dst}_spin", dict(destination=dst, rack_pose=[0., 0., .20])


if __name__ == "__main__":
    cases = dict(coarse())
    for name, spec in plan("pilot"):
        assert cases.pop(name) == spec
    with Path(sys.argv[1]).open("x") as f:
        json.dump(cases, f, indent=2)
