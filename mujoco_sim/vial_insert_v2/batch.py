"""Launch bounded, independent stress cases. Run from mujoco_sim/."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

SITES = ("BF6", "BE1", "BA1", "AK9")


def plan(stage):
    if stage == "control":
        yield "BF6_ref", dict(destination="BF6")
    elif stage == "pilot":
        yield "BE1_yp150", dict(destination="BE1", place_mm=[0., .15])
        yield "BA1_xm200", dict(destination="BA1", place_mm=[-.2, 0.])
        yield "AK9_yp100", dict(destination="AK9", place_mm=[0., .1])
        yield "BF6_zp100", dict(destination="BF6", z_mm=.1)
    else:
        yield from json.loads(Path(stage).read_text()).items()


def run(path, entry):
    start = time.monotonic()
    with (path/"log").open("xb") as log:
        status = subprocess.run(["timeout", "-k", "2", "55", "python", "-m",
                                 f"vial_insert_v2.{entry}", "--tips", "slim", str(path)],
                                stdout=log, stderr=subprocess.STDOUT).returncode
    wall = time.monotonic()-start
    (path/"time.txt").write_text(f"wall_s={wall:.3f}\nexit={status}\n")
    print((path/"log").read_text().strip(), "wall", round(wall, 3), status, flush=True)
    report = json.loads((path/"result"/"report.json").read_text())
    if status != int(not report["success"]) or any(report["warnings"]):
        raise RuntimeError(f"Incomplete case {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--entry", choices=["trial", "variant", "seat"], default="trial")
    args = parser.parse_args()
    args.root.mkdir(exist_ok=False)
    folders = []
    for name, cfg in plan(args.stage):
        path = args.root/name
        path.mkdir()
        (path/"case.json").write_text(json.dumps(cfg))
        folders.append(path)
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(lambda path: run(path, args.entry), folders))
