"""Shard complete M2 sort transactions across up to two physical GPUs."""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from simulation.results import write_json


SCAN_OFFSETS = (0, -12, 12, -24, 24)


def addresses(value):
    if not re.fullmatch(r"[AB]/[ABCDEFGHJK](?:10|[1-9]):[AB]/[ABCDEFGHJK](?:10|[1-9])", value):
        raise argparse.ArgumentTypeError("Use source:destination, for example A/F5:A/G5.")
    source, destination = value.split(":")
    if source == destination:
        raise argparse.ArgumentTypeError("Use distinct source and destination slots.")
    return source, destination


def replica_case(value):
    route, separator, angle = value.partition("@")
    source, destination = addresses(route)
    if not separator:
        return source, destination, None
    if angle not in {str(offset) for offset in SCAN_OFFSETS}:
        raise argparse.ArgumentTypeError(f"Use a scanner angle from {SCAN_OFFSETS}.")
    return source, destination, int(angle)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    runner = Path(__file__).with_name("run_m2.sh")
    jobs = list(enumerate(args.case * args.repeat))
    groups = [jobs[i:i + args.stations_per_gpu] for i in range(0, len(jobs), args.stations_per_gpu)]
    stopped = Event()

    def shard(gpu, assigned):
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)}
        rows = []
        for group in assigned:
            if stopped.is_set():
                break
            index, (source, destination, scan_angle) = group[0]
            replicated = args.stations_per_gpu > 1
            output = args.output / (f"replicas_{index:04d}" if replicated else f"sort_{index:04d}")
            command = [runner, "sort", "--backend", "gpu-pgs", "--scene", args.scene,
                       "--grip-routes", args.grip_routes, "--scan-frames", str(args.scan_frames), "--output", output]
            if replicated:
                for _, (origin, target, angle) in group:
                    route = f"{origin}:{target}"
                    if angle is not None:
                        route += f"@{angle}"
                    command.extend(("--case", route))
            else:
                rack, slot = source.split("/")
                command.extend(("--contact-rack", rack, "--contact-slot", slot, "--destination", destination))
                if scan_angle is not None:
                    command.extend(("--scan-offset", str(scan_angle)))
            if args.record_demo:
                command.append("--record-demo")
            log_path = output.with_suffix(".log")
            print(f"GPU {gpu} starting {output.name} with {len(group)} sort(s)", flush=True)
            started = time.perf_counter()
            with log_path.open("x") as log:
                process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
            elapsed = time.perf_counter() - started
            for lane, (index, (source, destination, _)) in enumerate(group):
                row = {"index": index, "gpu_index": gpu, "source": source, "destination": destination,
                       "wall_s": elapsed, "exit_code": process.returncode, "log": log_path.name}
                report_dir = output / f"station_{lane:02d}" if replicated else output
                report_path = report_dir / "report.json"
                if report_path.is_file():
                    report = json.loads(report_path.read_text())
                    row.update(status=report["status"], report=str(report_path.relative_to(args.output)),
                               timing_s=report["timing_s"])
                if process.returncode == 0 and row.get("status") == "placed_verified":
                    simulated = report["phases"][-1]["simulation_s"]
                    row.update(simulation_s=simulated, rtf=simulated / elapsed)
                else:
                    stopped.set()
                rows.append(row)
        return rows

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        shards = [pool.submit(shard, gpu, groups[lane::len(args.gpus)]) for lane, gpu in enumerate(args.gpus)]
        rows = sorted((row for task in shards for row in task.result()), key=lambda row: row["index"])
    elapsed = time.perf_counter() - started
    verified = [row for row in rows if "rtf" in row]
    summary = {"requested": len(jobs), "attempted": len(rows), "verified": len(verified),
               "scene": str(args.scene.resolve()), "grip_routes": str(args.grip_routes.resolve()),
               "scan_frames": args.scan_frames, "gpus": args.gpus, "stations_per_gpu": args.stations_per_gpu,
               "wall_s": elapsed,
               "verified_sorts_per_hour": 3600 * len(verified) / elapsed,
               "aggregate_rtf": sum(row["simulation_s"] for row in verified) / elapsed, "runs": rows}
    if verified:
        latencies = sorted(row["wall_s"] for row in verified)
        summary.update(median_wall_s=statistics.median(latencies),
                       p95_wall_s=latencies[math.ceil(0.95 * len(latencies)) - 1],
                       median_rtf=statistics.median(row["rtf"] for row in verified))
    write_json(args.output / "batch.json", summary)
    print(f"Verified {len(verified)}/{len(jobs)} sorts in {elapsed:.2f} s", flush=True)
    return len(verified) == len(jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--grip-routes", type=Path, required=True)
    parser.add_argument("--case", type=replica_case, action="append", required=True, metavar="SOURCE:DESTINATION[@DEGREES]")
    parser.add_argument("--stations-per-gpu", type=int, choices=(1, 2), default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--gpus", type=int, nargs="+", required=True, metavar="INDEX")
    parser.add_argument("--scan-frames", type=int, default=24, choices=range(1, 25), metavar="1..24")
    parser.add_argument("--record-demo", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if len(arguments.gpus) > 2 or len(set(arguments.gpus)) != len(arguments.gpus) or min(arguments.gpus) < 0:
        parser.error("Supply one or two distinct physical GPU indices.")
    if arguments.repeat < 1:
        parser.error("--repeat must be positive.")
    raise SystemExit(0 if run(arguments) else 1)
