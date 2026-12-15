"""Audit recorded independent trials, retaining first faults and both contact labels."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .sweep import manifest


def read(folder, inputs):
    result = folder/"result"
    r = json.loads((result/"report.json").read_text())
    cfg = r["settings"]
    timing = dict(line.split("=") for line in (folder/"time.txt").read_text().splitlines())
    ok = r["success"]
    src = r["source"]
    trace = json.loads((result/"trace.json").read_text())
    with np.load(result/"states.npz", allow_pickle=False) as state:
        if (not np.isfinite(state["qpos"]).all() or len(state["qpos"]) != len(trace)
                or len(state["actions"]) != (r["steps"]+5)//6):
            raise ValueError(f"Invalid state or action log at {folder}")
    if (any(r["warnings"]) or r["initial_supported"] != 199 or r["stock"] != "dense"
            or r["tips"] != "slim" or r["until"] != "pickup" or r["physics_hz"] != 720
            or r["control_hz"] != 120 or r["stages"]["pickup"] != ok
            or int(timing["exit"]) != int(not ok) or r["stages"]["carry"] is not None
            or any(r["inputs"][k] != v for k,v in inputs.items() if k != "slim_tips.xml")
            or (not cfg.get("relief") and r["inputs"] != inputs)):
        raise ValueError(f"Check inputs, inventory, warning or incomplete trial at {folder}")
    hold = r.get("hold_metrics", {})
    if ok and (r["phase"] != "hold" or r["steps"]-r["events"]["lift"]["step"] != 360
               or ("lift_samples" in cfg and hold["ticks"] != 360)):
        raise ValueError(f"Incomplete hold in {folder}")
    contacts = r["contacts"]
    divider = contacts.get("tube_divider", {})
    if ok and contacts and (set(contacts) != {"tube_divider"} or divider["deepest"]["distance_um"] < 0):
        raise ValueError(f"Inspect unexpected contact at {folder}")
    event = next(iter(contacts.values()), {})
    side = event.get("first", {})
    rack = cfg["rack_pose"] or [0., 0., 0.]
    x, y = cfg["pick_mm"]
    return dict(case=folder.name, source=src, vacancy=r["destination"], x_mm=x, y_mm=y,
                z_mm=cfg.get("z_mm", 0.), yaw_deg=r["approach"]["yaw_deg"],
                samples=cfg.get("lift_samples", 4), tool=cfg.get("relief") or "slim",
                rack_x_mm=rack[0], rack_y_mm=rack[1], rack_yaw_deg=rack[2],
                fit_noise_mm=cfg["fit_mm"], tilt_reset_deg=cfg["tilt_deg"],
                settled_deg=r["events"]["settle"]["tilt_deg"], strict_pass=int(ok),
                label="fail" if not ok else "touch" if divider else "clear",
                phase=r["phase"], step=r["steps"], fault=r.get("failure",""),
                contact="|".join(contacts), first_phase=side.get("phase"), first_tick=side.get("step"),
                min_gap_um=event.get("deepest",{}).get("distance_um"),
                peak_point_n=event.get("peak",{}).get("normal_n"),
                divider_ticks=divider.get("ticks",0), rib_wall_mm=r["rib_wall_clearance"].get(src,{}).get("mm"),
                lift_mm=r.get("lift_mm"), min_pad_n=min(r["min_pad_n"]) if "min_pad_n" in r else None,
                drift_mm=r.get("max_grip_drift_mm") if ok else None,
                hold_slip_mm=hold.get("max_slip_mm"), hold_bottom_mm=hold.get("min_bottom_mm"),
                hold_min_n=hold.get("min_pad_n"), hold_max_deg=hold.get("max_tilt_deg"),
                peak_tilt_30hz_deg=max(q["tilt_deg"] for q in trace+[r.get("sample",r["at_reset"])]),
                neighbor_mm=r["neighbor_max_mm"], warnings=sum(r["warnings"]),
                sim_s=r["sim_s"], wall_s=float(timing["wall_s"]))


def collect(root, group, inputs):
    base = root if group == "original" else root/group
    if group in ("slow", "original"):
        specs = list(manifest())[:40 if group=="original" else 1000]
        with Path("vial_rgb_plan/pick_plan.csv").open() as f:
            meta = {r["case_id"]: r for r in csv.DictReader(f)}
        rows = []
        for spec in specs:
            name = spec["name"]
            row = read(base/name, inputs)
            plan = meta[name]
            if (spec["source"] != row["source"] or spec["destination"] != row["vacancy"]
                    or spec["pick_mm"] != [row["x_mm"],row["y_mm"]]
                    or row["samples"] != (6 if group=="slow" else 4)
                    or any(row[k] for k in ("z_mm","tilt_reset_deg","rack_x_mm","rack_y_mm","rack_yaw_deg"))):
                raise ValueError(f"Wrong test conditions for {name}")
            rows.append(row | dict(batch=plan["batch"], zone=plan["zone"], direction=name.split("_")[-1]))
        if len(set((r["source"], r["x_mm"], r["y_mm"]) for r in rows)) != len(specs):
            raise ValueError("Duplicate conditions")
        return rows
    return [read(p.parent.parent, inputs) for p in sorted(base.glob("*/result/report.json"))]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("groups", nargs="+")
    a = p.parse_args()
    inputs = json.loads((a.root/"pick_AF5_n/result/report.json").read_text())["inputs"]
    for group in a.groups:
        rows = collect(a.root, group, inputs)
        print(group,len(rows),Counter(r["label"] for r in rows),Counter(r["fault"].split(":")[0] for r in rows))
        with (a.output/f"{group}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
