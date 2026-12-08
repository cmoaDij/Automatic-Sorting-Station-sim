"""Replay every successful GPU grip/return endpoint with continuous collision detection."""

import argparse
import json
import subprocess
from pathlib import Path

from m2_layout import CURRENT_SCENE, INSTALLATIONS


def confirm(runs, scene_dir):
    runner = Path(__file__).with_name("run_m1.sh")
    for name in INSTALLATIONS:
        records = json.loads((runs / f"grasp_{name}/grip_slots.json").read_text())
        for row in records:
            if row["parameter"] != "nominal" or not (
                row["grasp_trajectory_tested"]
                and row["cleared_mouth"]
                and row["endpoint_candidate"]
            ):
                continue
            rack, slot = row["rack"], row["slot"]
            label = "" if name == "observed" else name + "_"
            target = runs / f"cycle_{label}{rack}_{slot}"
            if (target / "contact.json").exists():
                continue
            scene = ("station" if name == "observed" else name) + ".usda"
            subprocess.run(
                [
                    runner,
                    "m2-contacts",
                    "--scene",
                    scene_dir / scene,
                    "--grip-routes",
                    (runs / f"local_{name}/pick_paths.json")
                    if (runs / f"local_{name}/pick_paths.json").exists()
                    else runs / f"exit_{name}/routes.json",
                    "--arm-gravity-control",
                    "--contact-rack",
                    rack,
                    "--contact-slot",
                    slot,
                    "--output",
                    target,
                ],
                check=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--scene-dir", type=Path, default=CURRENT_SCENE.parent)
    args = parser.parse_args()
    confirm(args.runs, args.scene_dir)
