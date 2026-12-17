"""Run the two frozen I3 shards once, on separate physical GPUs."""

import argparse
import json
import os
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from hashlib import sha256
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
OUT = Path("outputs/isaac_stock_center_v2")


def jobs(candidate, names, devices):
    config = json.loads((candidate / "candidate.json").read_text())
    hashes = candidate / "manifest.sha256"
    if sha256(hashes.read_bytes()).hexdigest() != config["sha256"]:
        raise ValueError("Incorrect manifest digest")
    subprocess.run(["sha256sum", "--quiet", "--check", hashes], check=True)
    source = candidate / "code"
    if (source / "trial.sh").read_bytes() != (HERE / "trial.sh").read_bytes():
        raise ValueError("Use the frozen trial wrapper")
    if len(set(devices)) != 2 or len(set(names)) != 2:
        raise ValueError("Choose two different devices and two fresh job names")
    for name, gpu, worker in zip(names, devices, config["workers"], strict=True):
        if (OUT / name).exists():
            raise FileExistsError(OUT / name)
        env = dict(os.environ, STATION_VERSION=str(source), STATION_GPU=str(gpu))
        command = [
            HERE / "trial.sh",
            "acceptance",
            name,
            "--scene",
            worker["scene"],
            "--orders",
            worker["orders"],
            "--seed",
            str(config["seed"]),
            "--until",
            config["until"],
        ]
        yield command, env


def run(candidate, names, devices):
    launches = list(jobs(candidate, names, devices))
    processes = [subprocess.Popen(cmd, env=env) for cmd, env in launches]
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = {pool.submit(proc.wait): proc for proc in processes}
        done, pending = wait(tasks, return_when=FIRST_COMPLETED)
        if any(job.result() for job in done):
            for job in pending:
                peer = tasks[job]
                if peer.poll() is None:
                    # GNU timeout forwards TERM to the whole simulator group.
                    for child in psutil.Process(peer.pid).children(recursive=True):
                        if child.name() == "timeout":
                            child.terminate()
        return [job.result() for job in tasks]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("names", nargs=2)
    parser.add_argument("--gpus", nargs=2, type=int, required=True)
    args = parser.parse_args()
    codes = run(args.candidate, args.names, args.gpus)
    if any(codes):
        raise SystemExit(f"Worker exit codes {codes}")
