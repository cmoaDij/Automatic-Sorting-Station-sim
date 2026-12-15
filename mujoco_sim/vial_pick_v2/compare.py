"""Repeat the weak neighborhood for both pickup trajectories on the same sites."""
from functools import partial
from hashlib import sha256
from itertools import product
from pathlib import Path

from .design import AXES, SITES, case, write
from .motion import run
from .lead import Lead
from .sweep import parser, schedule


if __name__ == "__main__":
    p = parser()
    p.add_argument("series", choices=["fill", "corrected"])
    a = p.parse_args()
    changed = a.series == "corrected"
    cases = []
    for src, (direction, unit), u in product(SITES, AXES.items(), (80, 90, 110, 120, 130, 140, 150)):
        row = case(src, direction, u, [x*u/1000 for x in unit],
                   lift_samples=6, z_mm=0., relief=None)
        if changed:
            if src.startswith("A"):
                continue
            row.update(lead_um=25, lead_sha256=sha256(Path(__file__).with_name("lead.py").read_bytes()).hexdigest())
        elif (a.root.parent/"stress"/row["name"]).exists():
            continue
        cases.append(row)
    write(a.root.with_suffix(".json"), cases)
    schedule(partial(run, profile=Lead) if changed else run, a, cases, stop_on_failure=False)
