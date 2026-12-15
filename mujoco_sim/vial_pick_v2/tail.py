"""Replay three B rack outliers on the paired motion derivative."""
from functools import partial
import json

from .lead import Lead
from .motion import run
from .sweep import parser, schedule


if __name__ == "__main__":
    args = parser().parse_args()
    cases = json.loads((args.root.parent.parent/"tail.json").read_text())
    samples = [c | dict(lift_samples=6, lead_um=25, relief=None, z_mm=0.) for c in cases
               if c["source"].startswith("B")]
    schedule(partial(run, profile=Lead), args, samples, stop_on_failure=False)
