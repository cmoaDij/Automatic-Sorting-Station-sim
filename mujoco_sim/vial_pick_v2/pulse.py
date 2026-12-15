"""Reduce the launch pulse to avoid introducing a new B/K10 brush."""
from functools import partial
from hashlib import sha256
from pathlib import Path

from .sweep import manifest, parser, schedule
from .motion import run
from .lead import Lead


if __name__ == "__main__":
    p = parser()
    p.add_argument("phase", choices=["probe","pilot","expand"])
    p.add_argument("--um", required=True, type=int)
    a = p.parse_args()
    grid = [r for r in manifest() if r["source"].startswith("B")]
    faults = {"pick_BE1_ym", "pick_BA1_ym", "pick_BK10_xm", "pick_BA4_ym"}
    group = {"probe": [r for r in grid if r["name"] in faults],
             "pilot": [r for r in grid[:20] if r["name"] not in faults],
             "expand": [r for r in grid[20:] if r["name"] not in faults]}[a.phase]
    cases = [dict(lift_samples=6, z_mm=0., relief=None, lead_um=a.um,
                  lead_sha256=sha256(Path(__file__).with_name("lead.py").read_bytes()).hexdigest()) | row
             for row in group]
    schedule(partial(run, profile=Lead), a, cases, stop_on_failure=True)
