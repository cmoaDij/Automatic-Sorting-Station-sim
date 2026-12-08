"""Run and collect native full-stock local pickup and return at each addressed seat."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from m2_layout import (
    CURRENT_SCENE,
    REGISTERED_FIXTURE,
    SLOTS,
    current_routes,
    fixture_directory,
)


def run(args):
    plans = json.loads(args.routes.read_text())
    lookup = {(row["rack"], row["slot"]): row for row in plans}
    addresses = [(rack, slot) for rack, _, _, slot in SLOTS]
    if len(plans) != len(addresses) or set(lookup) != set(addresses):
        raise ValueError("Expected one pickup route for each of the 200 rack addresses")
    args.output.mkdir(parents=True, exist_ok=False)
    runner = Path(__file__).with_name("run_m2.sh")
    adaptive = args.adaptive_insertion
    if adaptive is None:
        adaptive = fixture_directory(args.scene) == REGISTERED_FIXTURE
    print(
        "Insertion controller:",
        "wrist-guided expert" if adaptive else "scripted replay",
        flush=True,
    )

    def evaluate(index):
        rack, slot = addresses[index]
        row = lookup[rack, slot]
        if not row["pick_lift_path"]:
            return {
                "rack": rack,
                "slot": slot,
                "trajectory_tested": False,
                "cycle_pass": False,
            }
        name = f"{rack}_{slot}"
        directory = args.output / name
        command = [
            runner,
            "agent-contacts" if adaptive else "contacts",
            "--scene",
            args.scene.resolve(),
            "--grip-routes",
            args.routes.resolve(),
            "--output",
            directory,
            "--contact-rack",
            rack,
            "--contact-slot",
            slot,
            "--arm-gravity-control",
            "--stop-on-missed-pickup",
            "--hold-seconds",
            str(args.hold_seconds),
        ]
        if adaptive:
            command.extend(("--bias-xy-mm", *(str(x) for x in args.bias_xy_mm)))
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=args.devices[index % len(args.devices)],
            PXR_WORK_THREAD_LIMIT="2",
            OMNI_KIT_ACCEPT_EULA="YES",
        )
        with (args.output / f"{name}.log").open("x") as log:
            subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
            )
        [record] = json.loads((directory / "contact.json").read_text())
        return record

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate, range(len(addresses))))
    (args.output / "cycles.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(
        f"{sum(row['cycle_pass'] for row in rows)}/{len(rows)} full-stock cycles passed."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    derivative = CURRENT_SCENE.parent
    parser.add_argument("--scene", type=Path, default=derivative / "station.usda")
    parser.add_argument("--routes", type=Path, default=current_routes())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", default=["0"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--hold-seconds", type=float, default=0.5)
    parser.add_argument(
        "--adaptive-insertion",
        action=argparse.BooleanOptionalAction,
        help="Use live wrist guidance (default for the photo-registered fixture). Use --no-adaptive-insertion to replay the scripted control.",
    )
    parser.add_argument("--bias-xy-mm", nargs=2, type=float, default=(0.0, 0.0))
    run(parser.parse_args())
