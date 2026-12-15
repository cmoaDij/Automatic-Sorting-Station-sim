"""Run the prior straight relief in an isolated process for paired comparisons."""
from pathlib import Path
from runpy import run_module
import sys

from vial_task import model


if __name__ == "__main__":
    model.SLIM_ASSET = Path("runs/m2_v1_200.U82ZEUfH/straight.xml").resolve(strict=True)
    if sys.argv[1] == "--render":
        sys.argv.pop(1)
        run_module("vial_robust.clips", run_name="__main__")
    else:
        run_module("vial_insert_v2.trial", run_name="__main__")
