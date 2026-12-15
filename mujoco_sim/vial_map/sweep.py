"""Run independent M2 development probes. No scalar scene or trace is shared."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import time

ROWS = "ABCDEFGHJK"
START = {"A": "BF6", "B": "AF5"}
OFFSETS = {"n": (0, 0), "xp": (.10, 0), "xm": (-.10, 0), "yp": (0, .10), "ym": (0, -.10)}


def cases():
    for key, (dx, dy) in OFFSETS.items():
        for row in ROWS:
            for col in range(1, 11):
                for rack, src in START.items():
                    dst = f"{rack}{row}{col}"
                    yield f"{dst}_{key}", (src, dst, dx, dy)


def read_case(folder, spec):
    src, dst, dx, dy = spec
    r = json.loads((folder / "result/report.json").read_text())
    cfg = r["settings"]
    timing = dict(s.split("=") for s in (folder / "time.txt").read_text().splitlines())
    if not (r["source"] == src and r["destination"] == dst and cfg["place_mm"] == [dx, dy]
            and cfg["insert_samples"] == 8 and cfg["release_mm"] == 8.2 and cfg["record"]
            and r["until"] == "place" and r["tips"] == "slim" and r["stock"] == "dense"
            and r["physics_hz"] == 720 and r["control_hz"] == 120
            and not any(r["warnings"]) and r["initial_supported"] == 199
            and int(timing["exit"]) == int(not r["success"])
            and (folder / "result/states.npz").stat().st_size):
        raise ValueError(f"Inspect inputs, exit or solver at {folder}")
    if r["success"] and not (all(r["stages"].values()) and r["source_empty"]
                             and r["final_supported"] == 199 and r["terminal"]["passed"]
                             and r["terminal"]["floor"] == r["terminal"]["samples"] == 20):
        raise ValueError(f"Incomplete placement at {folder}")
    return r


def run_one(root, item):
    name, spec = item
    folder = root / name
    if not folder.exists():
        src, dst, dx, dy = spec
        proc = subprocess.run(["bash", "vial_robust/one.sh", str(folder), "--source", src,
                               "--destination", dst, "--place-mm", str(dx), str(dy),
                               "--insert-samples", "8", "--release-mm", "8.2", "--record"],
                              stdout=subprocess.PIPE, text=True)
        if proc.returncode not in (0, 1) or not (folder/"result/report.json").exists():
            raise RuntimeError(f"{folder} exit {proc.returncode} {proc.stdout}")
    r = read_case(folder, spec)
    print(name, r["steps"], r["phase"], r.get("failure", "pass"),
          ",".join(r["contacts"]) or "-", round(r["sim_s"], 4), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, required=True)
    a = p.parse_args()
    start = time.monotonic()
    a.root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(lambda item: run_one(a.root, item), cases()))
    print("Complete", time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main()
