"""Whole-process timing, concurrent throughput, memory and contact utilization."""

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

import orjson


def read(path):
    return orjson.loads(path.read_bytes())


def timing(folder):
    result = re.search(r"wall_s=([0-9.]+) exit=(\d+) max_rss_kib=(\d+)", (folder / "timing.txt").read_text())
    elapsed, status, rss = result.groups()
    return float(elapsed), int(status), int(rss) / 1024


def device_samples(path):
    with path.open() as f:
        for row in csv.reader(f, skipinitialspace=True):
            if row[0] == "timestamp":
                continue
            stamp = datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f").replace(
                tzinfo=ZoneInfo("Asia/Shanghai")
            )
            yield stamp.timestamp(), int(row[1]), row[2], *map(float, row[3:])


def measure(folder):
    wall, status, rss = timing(folder)
    r = read(folder / "data/result.json")
    cfg = read(folder / "data/runtime.json")
    n, duration = r["envs"], r["task_wall_s"]
    clock = r["clock"]
    steps = r["step"] - cfg["settled"]["step"]
    if status or not r["success"] or not r["transfer_complete"]:
        raise ValueError(f"{folder} did not complete all stations")
    verified = read(folder / "verification.json")
    if verified["passed"] != n:
        raise ValueError(f"Missing audit of {folder}")
    log = (folder / "run.log").read_text()
    for line in log.splitlines():
        if re.search(r"\[Error\]|\b(overflow|out of memory)\b|drop(ped|ping).*contact", line, re.I):
            raise ValueError(f"Inspect {folder} before timing: {line}")
    gpu = cfg["gpu_index"]
    samples = list(device_samples(folder / "device.csv"))
    if not all(i == gpu and uuid == "GPU-" + cfg["gpu_uuid"] for _, i, uuid, *_ in samples):
        raise ValueError(f"Wrong sampled device for {folder}")
    motion = []
    if "motion_start_ns" in r:
        motion = [s for s in samples if r["motion_start_ns"] <= s[0] * 1e9 <= r["motion_end_ns"]]
    before = r.get("clock_before_motion", {})
    phases = list(r["events"].values())
    solver = sum(phase["physics_s"] for phase in phases)
    records = list(r["memory"].values())
    p = dict(
        run=folder.name,
        gpu=gpu,
        envs=n,
        distinct_orders=len(set(map(tuple, r["orders"]))),
        steps_per_lane=steps,
        wall_s=wall,
        motion_s=duration,
        wall_s_per_transfer=wall / n,
        throughput_per_hour=n * 3600 / wall,
        motion_lane_steps_s=n * steps / duration,
        aggregate_realtime=n * steps / (480 * duration),
        reset_s=clock["reset_s"],
        world_step_s=solver,
        step_share_pct=100 * solver / duration,
        peak_host_rss_MiB=rss,
        gpu_process_settled_MiB=records[0]["gpu_process_MiB"],
        gpu_process_peak_MiB=max(x["gpu_process_MiB"] for x in records),
        gpu_process_end_MiB=records[-1]["gpu_process_MiB"],
        device_peak_MiB=max(s[3] for s in samples),
        device_total_MiB=samples[0][4],
        device_samples=len(samples),
        motion_samples=len(motion),
        max_buffer_pct=100 * max(b["peak"] / b["capacity"] for b in r["buffers"].values()),
    )
    if motion:
        p.update(
            gpu_motion_pct=mean(s[5] for s in motion),
            memory_motion_pct=mean(s[6] for s in motion),
            power_W=mean(s[7] for s in motion),
            sm_MHz=mean(s[8] for s in motion),
            max_C=max(s[9] for s in motion),
        )
    for key in ("read_s", "drive_s", "measure_s", "contact_s", "log_s"):
        if key in clock and (key in before or key not in ("read_s", "drive_s")):
            p[key] = clock[key] - before.get(key, 0)
    scores = verified["lanes"]
    p.update(
        min_foot_um=min(
            min(t["min_gap_um"], t["min_neighbor_gap_um"], t["startup_min_gap_um"]) for t in scores
        ),
        min_wall_um=min(t["min_immersed_wall_clearance_mm"] for t in scores) * 1000,
        min_pad_N=min(t["min_pad_N"] for t in scores),
        max_drift_um=max(t["max_grip_drift_mm"] for t in scores) * 1000,
        max_xy_um=max(t["destination_xy_error_mm"] for t in scores) * 1000,
        divider_load_ticks=sum(t["loaded_divider_ticks"] for t in scores),
    )
    return p


def together(folders):
    results = [measure(folder) for folder in folders]
    begin = [
        datetime.fromisoformat((folder / "start.utc").read_text().strip()).timestamp() for folder in folders
    ]
    end = [datetime.fromisoformat((folder / "end.utc").read_text().strip()).timestamp() for folder in folders]
    elapsed = max(end) - min(begin)
    count = sum(r["envs"] for r in results)
    return dict(
        workers=results,
        envs=count,
        combined_wall_s=elapsed,
        wall_s_per_transfer=elapsed / count,
        throughput_per_hour=3600 * count / elapsed,
        launch_skew_s=max(begin) - min(begin),
        overlapped_s=min(end) - max(begin),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--concurrent", action="store_true")
    args = parser.parse_args()
    values = together(args.folders) if args.concurrent else [measure(p) for p in args.folders]
    print(json.dumps(values, indent=2, allow_nan=False))
