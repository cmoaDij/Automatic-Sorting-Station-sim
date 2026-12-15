"""Additional points and matched checks motivated by the coarse and fine runs."""
import json
from pathlib import Path
import sys

from .design import SITES, axis_cases


def save(root, key, cases):
    with (root/(key + ".json")).open("x") as f:
        json.dump(cases, f, indent=2)


def followups(root):
    save(root, "micro", dict(row for um in (112, 118) for row in axis_cases(um, SITES)))
    vertical = {}
    for um in (5, 10, 15, 25, -25, -200):
        for dst in SITES:
            key = "p" if um > 0 else "m"
            vertical[f"{dst}_z{key}{abs(um):03}"] = dict(destination=dst, z_mm=um/1000)
    save(root, "vertical", vertical)
    comparisons = {}
    for dst in SITES:
        for key, pose in [("shift", [.20, 0., 0.]), ("spin", [0., 0., .20])]:
            comparisons[f"{dst}_{key}_fit"] = dict(destination=dst, rack_pose=pose, fit_mm=.20)
    save(root, "fit", comparisons)
    paired = {f"BA1_yp{um}_straight": dict(destination="BA1", place_mm=[0., um/1000])
              for um in (100, 200, 250, 300)}
    save(root, "relief", paired)
    slowed = {key+"_slow": dict(cfg, insert_samples=12) for key, cfg in axis_cases(125, SITES)}
    save(root, "slow", slowed)


if __name__ == "__main__":
    followups(Path(sys.argv[1]))
