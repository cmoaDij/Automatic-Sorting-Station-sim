"""Run two disjoint throughput batches per selected card with separate CPU sets."""

import argparse
import os
import subprocess
from pathlib import Path

import psutil

OUT = Path("outputs/isaac_stock_center_v2")
HERE = OUT / "intake/placement_v2"
CODE = OUT / "intake/cpu_source"
TRIAL = Path("isaac_stock_center/v2/trial.sh")


def run(width, devices, first):
    if len(devices) not in (1, 2) or len(devices) != len(set(devices)):
        raise ValueError("Choose one or two different physical GPUs")
    directory = HERE / f"{len(devices)}gpu_{width}"
    subprocess.run(["sha256sum", "--quiet", "-c", directory / "inputs.sha256"], check=True)
    subprocess.run(["sha256sum", "--quiet", "-c", "../cpu_source.sha256"], cwd=CODE, check=True)
    jobs = []
    for i, gpu in enumerate(g for g in devices for _ in range(2)):
        node = 0 if gpu < 5 else 48
        start = node + (i % 2) * 24
        env = dict(
            os.environ, STATION_VERSION=str(CODE), STATION_CPUS=f"{start}-{start + 23}", STATION_GPU=str(gpu)
        )
        name = f"{first + i:03}_shared_{2 * len(devices) * width}_{i}"
        if (OUT / name).exists():
            raise FileExistsError(name)
        command = [
            TRIAL,
            "acceptance",
            name,
            "--seed",
            "0",
            "--scene",
            "isaac_stock_center/v1/visual.usda",
            "--orders",
            directory / f"rate{width}_{i}.csv",
            "--until",
            "place",
        ]
        jobs.append((command, env))
    processes = [subprocess.Popen(cmd, env=env) for cmd, env in jobs]
    live = {p.pid: p for p in processes}
    while live:
        pid, status = os.wait()
        proc = live.pop(pid)
        proc.returncode = os.waitstatus_to_exitcode(status)
        if proc.returncode:
            for peer in live:
                for child in psutil.Process(peer).children(recursive=True):
                    if child.name() == "timeout":
                        child.terminate()
    codes = [p.returncode for p in processes]
    print("Trial shell exits", codes)
    if any(codes):
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("width", type=int)
    p.add_argument("first", type=int)
    p.add_argument("devices", type=int, nargs="+")
    options = p.parse_args()
    run(options.width, options.devices, options.first)
