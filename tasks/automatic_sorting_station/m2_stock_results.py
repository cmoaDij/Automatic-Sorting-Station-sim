"""Publish full-stock native evidence and replayable routes for the nominal installation."""

import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

from m2_layout import SLOTS


def milestones(record):
    """Prefer the full cycle, then the existing pickup checks, for a development replay."""
    motion = record["jaw_cycle"]
    held = motion["held_throughout"]
    clear = (
        not motion["unintended_finger_contacts"]
        and not motion["neighbor_slots_cleared"]
    )
    return (
        record["cycle_pass"],
        held and clear and motion["at_apex"]["worst_separation_so_far_um"] >= 0,
        held and clear,
        held,
        clear,
        bool(
            record.get("inside")
            and record.get("floor_contact")
            and record.get("released")
        ),
        record.get(
            "minimum_separation_um", motion["at_apex"]["worst_separation_so_far_um"]
        )
        >= 0,
    )


def failure_stage(record):
    motion = record["jaw_cycle"]
    if record["cycle_pass"]:
        return ""
    if not motion["held_throughout"]:
        return "pickup lost opposed pad contact or clearance"
    if motion["unintended_finger_contacts"] or motion["neighbor_slots_cleared"]:
        return "unintended contact or neighbor exit"
    for phase, sample in (
        ("closure", "at_close"),
        ("lift", "at_apex"),
        ("return", "before_release"),
    ):
        if motion[sample]["worst_separation_so_far_um"] < 0:
            return "first recorded penetration by " + phase
    if record["minimum_separation_um"] < 0:
        return "first recorded penetration after opening the jaws"
    if not record["inside"]:
        return "shaft outside addressed opening after release"
    return "release or sustained seating"


def publish(scene, routes, baseline, trials, output):
    addresses = [(rack, slot) for rack, _, _, slot in SLOTS]
    plans = {(r["rack"], r["slot"]): r for r in json.loads(routes.read_text())}
    attempts = {key: [] for key in addresses}
    for rack, slot in addresses:
        attempts[rack, slot].append(
            ("baseline", baseline / f"{rack}_{slot}" / "contact.json", routes)
        )
    for item in json.loads(trials.read_text()):
        attempts[item["rack"], item["slot"]].append(
            (item["trial"], Path(item["contact"]), Path(item["route"]))
        )
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    selected_paths = []
    baseline_passes = 0
    attempts_with_neighbor_exit = 0
    with zipfile.ZipFile(
        output / "native_evidence.zip", "x", zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        archive.write(routes, "baseline_routes.json")
        for rack, slot in addresses:
            chosen = None
            count = 0
            for name, path, route_path in attempts[rack, slot]:
                [record] = json.loads(path.read_text())
                if (record["rack"], record["slot"]) != (rack, slot):
                    raise ValueError(f"Wrong address in {path}")
                motion = record["jaw_cycle"]
                if motion["rack_inventory"] != "200 tubes" or motion["hold_s"] != 0.5:
                    raise ValueError(f"Incompatible manipulation trial in {path}")
                attempts_with_neighbor_exit += bool(motion["neighbor_slots_cleared"])
                baseline_passes += name == "baseline" and record["cycle_pass"]
                member = f"{rack}_{slot}/{name}"
                archive.write(path, member + "/contact.json")
                if name != "baseline":
                    archive.write(route_path, member + "/route.json")
                if chosen is None or milestones(record) > milestones(chosen[1]):
                    chosen = (name, record, route_path)
                count += 1
            name, record, route_path = chosen
            route = (
                plans[rack, slot]
                if name == "baseline"
                else next(
                    r
                    for r in json.loads(route_path.read_text())
                    if (r["rack"], r["slot"]) == (rack, slot)
                )
            )
            selected_paths.append(route)
            m = record["jaw_cycle"]
            close = m["at_close"]
            min_sep = record.get(
                "minimum_separation_um", m["at_apex"]["worst_separation_so_far_um"]
            )
            rows.append(
                {
                    "rack": rack,
                    "slot": slot,
                    "trial": name,
                    "attempts": count,
                    "geometric_pick_path": route["fine_replay"]["passed"],
                    "held_clear_0_5s": m["held_throughout"],
                    "clean_sustained_pickup": milestones(record)[1],
                    "lift_mm": round(m["lift_mm"], 4),
                    "loaded_opening_mm": round(close["slider_width_mm"], 4),
                    "left_pad_load_at_close_N": round(
                        close["pad_normal_load_N"]["gripper_link1"], 4
                    ),
                    "right_pad_load_at_close_N": round(
                        close["pad_normal_load_N"]["gripper_link2"], 4
                    ),
                    "min_separation_through_lift_um": round(
                        m["at_apex"]["worst_separation_so_far_um"], 4
                    ),
                    "unintended_finger_contacts": len(m["unintended_finger_contacts"]),
                    "neighboring_tubes_left_slot": len(m["neighbor_slots_cleared"]),
                    "neighbor_peak_rise_mm": round(
                        m["neighbor_max_rise_in_rack_mm"], 5
                    ),
                    "unintended_other_tube": any(
                        p.startswith("/World/Tubes/")
                        for p in m["unintended_finger_contacts"]
                    ),
                    "placement_tested": record["placement_tested"],
                    "released": record.get("released"),
                    "inside_addressed_slot": record.get("inside"),
                    "floor_supported": record.get("floor_contact"),
                    "min_separation_um": round(min_sep, 4),
                    "continuous_settled_s": record.get("continuous_eligible_s"),
                    "full_cycle": record["cycle_pass"],
                    "failure_stage": failure_stage(record),
                }
            )
    with (output / "slots.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    (output / "selected_paths.json").write_text(
        json.dumps(selected_paths, indent=2) + "\n"
    )
    inputs = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(scene.parent.glob("*.usd[ac]"))
    }
    summary = {
        "scope": "Nominal full-stock local return to the same vacated seat",
        "addresses": len(rows),
        "native_attempts": sum(r["attempts"] for r in rows),
        "held": sum(r["held_clear_0_5s"] for r in rows),
        "held_without_finger_interference_or_penetration": sum(
            r["clean_sustained_pickup"] for r in rows
        ),
        "placements": sum(r["placement_tested"] for r in rows),
        "inside_after_placement": sum(r["inside_addressed_slot"] is True for r in rows),
        "bystander_exit": sum(bool(r["neighboring_tubes_left_slot"]) for r in rows),
        "non_target_finger_contact": sum(
            bool(r["unintended_finger_contacts"]) for r in rows
        ),
        "native_attempts_with_neighbor_exit": attempts_with_neighbor_exit,
        "baseline_passes": baseline_passes,
        "passed": sum(r["full_cycle"] for r in rows),
        "remaining_failure_stages": dict(
            Counter(r["failure_stage"] for r in rows if not r["full_cycle"])
        ),
        "rack_passes": {
            rack: sum(r["full_cycle"] for r in rows if r["rack"] == rack)
            for rack in "AB"
        },
        "scene_sha256": inputs,
        "baseline_routes_sha256": hashlib.sha256(routes.read_bytes()).hexdigest(),
        "controller": "scripted joint trajectories, CPU PhysX CCD at 3840 Hz",
        "admission": "Local development evidence; the full sorting/box exchange gate is separate.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "routes", "baseline", "trials", "output"):
        p.add_argument(name, type=Path)
    print(json.dumps(publish(**vars(p.parse_args())), indent=2))
