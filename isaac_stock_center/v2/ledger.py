"""Account for each launched station, including diagnostic cutoffs and aborted batches."""

import argparse
import re
import shlex
from pathlib import Path

from orders import load
from results import write_csv
from timing import measure, read, timing


def launch(folder, formal):
    args = shlex.split((folder / "command.txt").read_text())

    def option(key, default=None):
        return args[args.index("--" + key) + 1] if "--" + key in args else default

    data = folder / "data"
    orders_file = option("orders")
    cases = load(orders_file) if orders_file else [(option("source"), option("destination"))]
    gpu = int(re.search(r"STATION_GPU=(\d+)", (folder / "runtime.env").read_text())[1])
    mode = (folder / "budget.txt").read_text().split()[0].split("=")[1]
    wall, exit_code, rss = timing(folder)
    until = option("until")
    scope = "diagnostic"
    if folder.name in formal:
        scope = "I3"
    elif until == "place":
        if option("control") == "no-close":
            scope = "negative control"
        elif "--video" in args:
            scope = "RTX"
        elif orders_file and Path(orders_file).stem.startswith("rate"):
            scope = "throughput"
        else:
            scope = "pilot"
    runtime = data / "runtime.json"
    stock = min(read(runtime)["settled_support"]) if runtime.exists() else ""
    result = data / "result.json"
    motion = read(result) if result.exists() else {}
    if result.exists():
        status = motion["status"]
        step = motion["step"]
    elif exit_code == 0 and until in ("jaw", "startup"):
        status = "completed control"
        step = read(data / "clock.json")["clock"]["steps"] + 2
    else:
        status = "timeout" if exit_code == 124 else "process or startup fault"
        step = ""
    verified = 0
    if motion.get("success") and exit_code == 0:
        if (folder / "verification.json").exists():
            verified = read(folder / "verification.json")["passed"]
        else:
            lanes = read(folder / "audit.json")["lanes"]
            verified = sum(
                x["source_empty"]
                and x["terminal_samples"] == 20
                and x["terminal_min_support_count"] == 199
                and not x["ticks_after_last_inventory"]
                for x in lanes
            )
        if verified != len(cases):
            raise ValueError(f"Incomplete verification of {folder.name}")
    record = {
        "run": folder.name,
        "scope": scope,
        "mode": mode,
        "gpu": gpu,
        "envs_attempted": len(cases),
        "distinct_orders": len(set(cases)),
        "stage": until,
        "start": option("start", "survey"),
        "control": option("control", "centered"),
        "rtx": "--video" in args,
        "initial_support_min": stock,
        "phase": motion.get("phase", until if not exit_code else ""),
        "step": step,
        "status": status,
        "reason": motion.get("reason", ""),
        "failed_lane": motion.get("failed_lane", ""),
        "full_transfers_verified": verified,
        "process_exit": exit_code,
        "wall_s": wall,
        "peak_host_rss_MiB": rss,
        "wrapper_issue": {
            "012_pilot4": "Shell exit 143 after simulator completion. Short device log.",
            "014_rate1": "Shell exit 2 after simulator completion. Quote parsing error.",
        }.get(folder.name, ""),
    }
    rows = []
    for i, (src, dst) in enumerate(cases):
        rows.append(
            {
                "run": folder.name,
                "scope": scope,
                "lane": i,
                "source": src,
                "destination": dst,
                "status": status,
                "full_transfer_verified": i < verified,
                "phase": record["phase"],
                "reason": record["reason"],
            }
        )
    return record, rows


def report(root, output):
    launches, rows, phases, timings = [], [], [], []
    formal = set()
    if (root / "i3.json").exists():
        formal = {w["run"] for w in read(root / "i3.json")["measured"]["workers"]}
    for folder in sorted(root.glob("[0-9][0-9][0-9]_*")):
        record, lanes = launch(folder, formal)
        launches.append(record)
        rows.extend(lanes)
        path = folder / "data/result.json"
        if path.is_file():
            for name, event in read(path)["events"].items():
                phases.append(
                    {
                        "run": folder.name,
                        "scope": record["scope"],
                        "phase": name,
                        "envs": len(lanes),
                        "first_step": event["first_step"],
                        "last_step": event["step"],
                        "batch_wall_s": event["wall_s"],
                        "world_step_s": event["physics_s"],
                    }
                )
        if record["full_transfers_verified"] and not record["rtx"]:
            speed = measure(folder)
            # The I2 launch-to-exit times for 028_single192 and 030_parallel16.
            speed["vs_v1_single"] = 502.44 / speed["wall_s_per_transfer"]
            speed["vs_v1_16"] = (884.04 / 16) / speed["wall_s_per_transfer"]
            timings.append(speed)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "attempts.csv", launches)
    write_csv(output / "attempted_orders.csv", rows)
    write_csv(output / "phases.csv", phases)
    keys = list(dict.fromkeys(key for speed in timings for key in speed))
    write_csv(output / "performance.csv", [{k: r.get(k, "") for k in keys} for r in timings])
    print(len(launches), "launches,", len(rows), "station starts,", len(timings), "headless measurements")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.root, args.output)
