"""Join two independently verified, frozen I3 partitions and the archived MuJoCo reference."""

import argparse
import csv
import json
import subprocess
from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from orders import load, reference, shards
from timing import read, together

FIELDS = {
    "lift_mm": "lift_mm",
    "max_grip_drift_mm": "max_grip_drift_mm",
    "neighbor_max_mm": "neighbor_max_mm",
    "destination_xy_error_mm": "destination_xy_error_mm",
    "min_pad_N": "min_pad_n",
}


def write_csv(path, rows):
    with path.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_candidate(candidate, folders):
    meta = read(candidate / "candidate.json")
    manifest = candidate / "manifest.sha256"
    if sha256(manifest.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Changed candidate manifest")
    subprocess.run(["sha256sum", "--check", "--quiet", manifest], check=True)
    frozen = {p.name: p.read_bytes() for p in (candidate / "code").iterdir()}
    for plan, folder, pairs in zip(meta["workers"], folders, shards(), strict=True):
        code = {p.name: p.read_bytes() for p in (folder / "code").iterdir()}
        if code != frozen:
            raise ValueError(f"Different candidate in {folder}")
        start = datetime.fromisoformat((folder / "start.utc").read_text().strip())
        if start <= datetime.fromisoformat(meta["created"]):
            raise ValueError("Candidate must predate both workers")
        data = folder / "data"
        runtime = read(data / "runtime.json")
        result = read(data / "result.json")
        if not (
            result["seed"] == meta["seed"]
            and result["start"] == meta["start"]
            and result["until"] == meta["until"]
            and result["control"] == "centered"
            and result["envs"] == plan["count"]
            and runtime["scene"] == plan["scene"]
            and load(data / "orders.csv") == load(plan["orders"]) == pairs
        ):
            raise ValueError(f"Candidate binding mismatch in {folder}")
        subprocess.run(["sha256sum", "--check", "--quiet", folder / "scenes.sha256"], check=True)
    return meta


def lane_rows(folder, ref):
    audit = read(folder / "verification.json")
    cad = read(folder / "stand_cad.json")
    result = read(folder / "data/result.json")
    gpu = read(folder / "data/runtime.json")["gpu_index"]
    if cad["steps"] != audit["motion_records"] or cad["run"] != audit["run"] or audit["run"] != folder.name:
        raise ValueError("Motion record count or run mismatch")
    for t, dist, live, pair in zip(
        audit["lanes"], cad["lanes"], result["lanes"], result["orders"], strict=True
    ):
        src, dst = pair
        if (src, dst) != (t["source"], t["destination"]) or t["lane"] != dist["lane"]:
            raise ValueError(f"Lane mismatch in {folder}")
        record = dict(
            source=src,
            destination=dst,
            group="matching" if src[2:] == dst[2:] else "mixed",
            direction=src[0] + "_to_" + dst[0],
            success=result["success"] and live["terminal"]["passed"],
            phase=result["phase"],
            failure="",
            run=folder.name,
            gpu=gpu,
            **{k: v for k, v in t.items() if k not in ("source", "destination")},
            carry_xy_error_mm=live["carry_xy_error_mm"],
            min_stand_distance_mm=dist["distance_mm"],
            terminal_target_N=live["terminal_samples"][-1]["floor_normal_N"],
        )
        base = ref[(src, dst)]
        record["mujoco_success"] = base["success"]
        record["mujoco_divider_ticks"] = int(base["divider_ticks"])
        record["mujoco_hold_ticks"] = int(base["hold_ticks"])
        for name, key in FIELDS.items():
            value = float(base[key])
            record["mujoco_" + name] = value
            record["delta_" + name] = t[name] - value
        yield record


def join(candidate, folders, output):
    meta = check_candidate(candidate, folders)
    perf = together(folders)
    if perf["overlapped_s"] <= 0 or len({r["gpu"] for r in perf["workers"]}) != 2:
        raise ValueError("Expected concurrent workers on distinct GPUs")
    ref = reference()
    rows = [r for folder in folders for r in lane_rows(folder, ref)]
    index = {(row["source"], row["destination"]): row for row in rows}
    if len(rows) != len(ref) or index.keys() != ref.keys():
        raise ValueError("Expected exactly one result per directed reference order")
    counts = Counter((r["group"], r["direction"], r["success"]) for r in rows)
    summary = [
        {"group": k[0], "direction": k[1], "success": k[2], "orders": v} for k, v in sorted(counts.items())
    ]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "transfers.csv", [index[p] for p in ref])
    write_csv(output / "breakdown.csv", summary)
    values = {
        "candidate": meta,
        "measured": perf,
        "breakdown": summary,
        "orders": len(rows),
        "passed": sum(r["success"] for r in rows),
        "motion_records": sum(r["steps"] for r in rows),
        "final_inventories": sum(r["terminal_samples"] for r in rows),
    }
    with (output / "i3.json").open("x") as fp:
        json.dump(values, fp, indent=2, allow_nan=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("folders", nargs=2, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(join(args.candidate, args.folders, args.output), indent=2))
