"""Reconstruct I1/I2 measurements from step logs without loading Kit or the scene."""

import argparse
import json
from pathlib import Path

import numpy as np
from review import read, rows

LOADED = (
    "lift",
    "hold",
    "rise",
    "travel",
    "brake",
    "entry",
    "align",
    "insert",
    "fine",
    "seat",
    "support",
)


def minimum(samples, field):
    return min((s[field] for s in samples if s[field] is not None), default=None)


def lane_summary(samples, terminal, start, hz):
    # The contact tensors describe the pre-integration pose. Project measured
    # pad normals onto the inward slider directions from that pose as a
    # cross-check on the independent scalar contact loads.
    previous = start
    opposed = []
    off_pad = 0
    by_phase = {}
    for s in samples:
        by_phase.setdefault(s["phase"], []).append(s)
        if s["phase"] in LOADED:
            inward = np.zeros(2)
            for i, forces, normals, mask in s["pads"]:
                inward[i] = -(forces[mask] @ normals[mask]) @ previous[i, :3, 2]
                off_pad += np.count_nonzero(forces[~mask])
            opposed.append(inward)
        previous = s["fingers"]
    loaded = [s for s in samples if s["phase"] in LOADED]
    summary = {
        "phases": {phase: [group[0]["step"], group[-1]["step"]] for phase, group in by_phase.items()},
        "last": samples[-1]["phase"],
        "steps": len(samples),
        "peak_actual_joint_speed_rad_s": np.max(abs(np.diff([s["q"][:6] for s in samples], axis=0)), axis=0)
        * hz,
        "min_foot_um": minimum(samples, "gap_um"),
        "min_neighbor_foot_um": minimum(samples, "min_neighbor_gap_um"),
        "min_nonfinger_contact_um": minimum(samples, "nonfinger_separation_um"),
        "min_pad_separation_um": minimum(samples, "pad_separation_um"),
        "min_immersed_mm": minimum(samples, "immersed_wall_clearance_mm"),
        "min_prism_mm": minimum(samples, "prism_mm"),
        "divider_candidate_ticks": sum(s["divider_points"] > 0 for s in samples),
        "divider_force_ticks": sum(s["divider_N"] > 0 for s in samples),
        "peak_divider_N": max(s["divider_N"] for s in samples),
        "peak_neighbor_motion_mm": max(s["neighbor_max_mm"] for s in samples),
        "unexpected_robot_ticks": sum(bool(s["unexpected_pairs"]) for s in samples),
        "neighbor_contact_ticks": sum(s["neighbor_points"] > 0 for s in samples),
    }
    if loaded:
        summary.update(
            loaded_ticks=len(loaded),
            min_loaded_pad_N=np.min([s["pad_N"] for s in loaded], axis=0),
            min_inward_pad_N=np.min(opposed, axis=0),
            loaded_forces_outside_pad=off_pad,
            peak_tilt_deg=max(s["tilt_deg"] for s in loaded),
        )
    if "hold" in by_phase:
        hold = by_phase["hold"]
        ends = np.asarray([s["ends_in_jaw_mm"] for s in loaded])
        summary.update(
            hold_s=len(hold) / hz,
            hold_ticks=len(hold),
            hold_airborne_ticks=sum(max(s["foot_N"]) == 0 for s in hold),
            min_hold_above_mouth_mm=minimum(hold, "base_z_mm"),
            lift_mm=hold[-1]["base_z_mm"] - by_phase["close"][-1]["base_z_mm"],
            peak_endpoint_drift_mm=np.linalg.norm(ends - hold[0]["ends_in_jaw_mm"], axis=2).max(axis=0),
        )
    if "support" in by_phase:
        support = by_phase["support"]
        summary.update(
            loaded_floor_ticks=sum(s["floor_normal_N"] > 0 for s in support),
            preopen_load_N=support[-1]["floor_normal_N"],
            preopen_gap_um=support[-1]["gap_um"],
        )
    if "withdraw" in by_phase:
        out = [s for s in samples if s["phase"] in ("withdraw", "settle_out", "dwell")]
        summary.update(
            after_release_min_load_N=minimum(out, "floor_normal_N"),
            after_release_gap_um=[
                minimum(out, "gap_um"),
                max(s["gap_um"] for s in out),
            ],
            after_release_touch_ticks=sum(s["finger_points"] > 0 for s in out),
        )
    if terminal:
        loads = np.array([s["load_N"] for s in terminal])
        summary.update(
            terminal_samples=len(terminal),
            target=terminal[-1]["target_prim"],
            source_empty=all(s["source_empty"] for s in terminal),
            terminal_min_support_count=(loads > 0).sum(axis=1).min(),
            terminal_min_load_N=loads.min(),
            terminal_xy_mm=terminal[-1]["slot_delta_mm"][0][:2],
        )
    return summary


def audit(folder):
    data = folder / "data"
    result = read(data / "result.json")
    runtime = read(data / "runtime.json")
    n = result["envs"]
    samples = [[] for _ in range(n)]
    terminal = [[] for _ in range(n)]
    start = runtime["settled"]
    for index, s in enumerate(rows(data / "ticks.jsonl")):
        if (s["lane"], s["step"]) != (index % n, start["step"] + 1 + index // n):
            raise ValueError(f"Missing or reordered physics row at {index}")
        s["pads"] = [
            (
                c["filter"],
                np.array(c["force_N"]),
                np.array(c["normal"]),
                np.array(c["on_pad"]),
            )
            for c in s.pop("contacts")
            if c["filter"] < 2
        ]
        s["base_z_mm"] = s["tube_base_in_slot_mm"][2]
        s["fingers"] = np.array(s["fingers"])
        samples[s["lane"]].append(s)
    if (data / "inventory.jsonl").exists():
        for row in rows(data / "inventory.jsonl"):
            terminal[row["lane"]].append(row)
    records = []
    for i, (trace, inventory) in enumerate(zip(samples, terminal, strict=True)):
        if trace[-1]["step"] != result["step"]:
            raise ValueError("Truncated physics trace")
        if result.get("transfer_complete"):
            stride = result["physics_hz"] // result["observation_hz"]
            recorded = [s["step"] for s in inventory]
            dwell = {s["step"] for s in trace if s["phase"] == "dwell"}
            if len(recorded) != 20 or not dwell.issuperset(recorded) or (np.diff(recorded) != stride).any():
                raise ValueError("Missing terminal inventory sample")
        records.append(lane_summary(trace, inventory, np.array(start["fingers"][i]), runtime["physics_hz"]))
        if inventory:
            records[-1]["ticks_after_last_inventory"] = result["step"] - inventory[-1]["step"]
    return {
        "run": folder.name,
        "status": result["status"],
        "reason": result.get("reason"),
        "lanes": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(
        json.dumps(
            audit(parser.parse_args().folder),
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist(),
        )
    )
