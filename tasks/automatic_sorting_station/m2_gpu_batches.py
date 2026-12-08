"""Run each GPU contact batch in a fresh native process on the selected GPU."""

import argparse
import json
import math
import subprocess
from pathlib import Path

from m2_gpu_sweep import screen_cases
from m2_jaw import cycle_timing
from m2_layout import SLOTS


def run(args):
    routes = None
    if args.grip_routes is not None:
        routes = {
            (r["rack"], r["slot"]): r for r in json.loads(args.grip_routes.read_text())
        }
    cases = screen_cases(routes, args.paired_factor)
    timing = [
        cycle_timing(routes[SLOTS[i][0], SLOTS[i][3]]) if routes else ()
        for i, _, _ in cases
    ]
    if not cases:
        raise ValueError("No planned addresses for a paired grip comparison")
    shards = next(
        n
        for n in range(math.ceil(len(cases) / args.envs), len(cases) + 1)
        if all(len(set(timing[k::n])) <= 1 for k in range(n))
    )
    args.output.mkdir(parents=True, exist_ok=False)
    runner = Path(__file__).with_name("run_m1.sh")
    filename = "grip_slots.json" if routes else "gpu_slots.json"
    rows = {}
    for k in range(shards):
        group = cases[k::shards]
        output = args.output / f"batch_{k}"
        command = [
            runner,
            "m2-gpu-sweep",
            "--scene",
            args.scene,
            "--output",
            output,
            "--shard",
            str(k),
            "--shards",
            str(shards),
            "--envs",
            str(len(group)),
            "--hold-seconds",
            str(args.hold_seconds),
        ]
        if args.grip_routes is not None:
            command.extend(("--grip-routes", args.grip_routes))
        if args.paired_factor:
            command.extend(("--paired-factor", args.paired_factor))
        if args.arm_gravity_control:
            command.append("--arm-gravity-control")
        with (args.output / f"batch_{k}.log").open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        for row in json.loads((output / filename).read_text()):
            key = (
                row["rack"],
                row["slot"],
                row.get("paired_parameter", row["parameter"]),
                row.get("paired_value", row["value"]),
            )
            if key in rows:
                raise ValueError(f"Duplicate GPU address and factor {key}")
            rows[key] = row
    ordered = [rows[SLOTS[i][0], SLOTS[i][3], dim, value] for i, dim, value in cases]
    if len(ordered) != len(rows):
        raise ValueError("Unexpected GPU records outside the requested cases")
    (args.output / filename).write_text(json.dumps(ordered, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--grip-routes", type=Path)
    p.add_argument(
        "--envs", type=int, choices=range(1, 257), default=29, metavar="1..256"
    )
    p.add_argument("--paired-factor", choices=("baseline", "varied"))
    p.add_argument("--hold-seconds", type=float, default=0.5)
    p.add_argument("--arm-gravity-control", action="store_true")
    run(p.parse_args())
