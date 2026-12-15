"""Collect strict outcomes and the measured shaft clearance for the M2 maps."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from mj_station.station import seat
from vial_task.environment import VialEnv
from .sweep import cases, read_case


def shaft_trace(folder, s, r):
    """Re-evaluate the station's cylindrical shaft bound on recorded 30 Hz poses."""
    trace = json.loads((folder/"trace.json").read_text())
    slot = r["destination"]
    rack = slot[0]
    idx = [i for i, row in enumerate(trace) if row["phase"] in ("insert", "fine", "seat", "support")]
    if not idx:
        return {}
    with np.load(folder/"states.npz") as arrays:
        adr = s.model.joint("Box_" + rack + "_free").qposadr[0]
        poses = arrays["qpos"][idx, adr:adr+7]
    box = Rotation.from_quat(poses[:, 3:], scalar_first=True).inv()
    p = box.apply(np.array([trace[i]["bottom_m"] for i in idx])-poses[:, :3]) - s.local[slot]
    axis = box.apply([trace[i]["axis"] for i in idx])
    # Only include frames with the cylindrical part (above the curved foot)
    # inside the mouth. This estimate never affects the physics or the judge.
    inside = p[:, 2] + .0061*axis[:, 2] <= 0
    if not inside.any():
        return {}
    margin, _ = seat(p, axis, s.radius, s.depth[rack], s.half)
    j = int(np.argmin(np.where(inside, margin, np.inf)))
    return dict(shaft_um=round(float(margin[j])*1e6, 4), shaft_step=trace[idx[j]]["step"],
                shaft_phase=trace[idx[j]]["phase"], shaft_depth_mm=round(-1000*p[j, 2], 4))


def summarize(root, s, item):
    name, spec = item
    folder = root / name
    r = read_case(folder, spec)
    src, dst, dx, dy = spec
    hits = r["contacts"]
    div = hits.get("tube_divider")
    # Source touches precede transit. A trace can contain both episodes.
    start = r["events"].get("travel", {}).get("step", r["steps"])
    source_touch = bool(div and div["first"]["step"] <= start)
    dest_touch = bool(div and div["last_step"] > start)
    hard = any(k.startswith("robot_") or k in ("tube_wall", "tube_neighbor", "tube_rigid_finger") for k in hits)
    if hard:
        category = "collision"
    elif not r["success"]:
        category = "failed"
    elif dest_touch:
        category = "touch"
    else:
        category = "clear"
    timer = dict(s.split("=") for s in (folder/"time.txt").read_text().splitlines())
    rib = r["rib_wall_clearance"].get(dst, {})
    terms = r.get("terminal", {})
    row = dict(case=name, source=src, destination=dst, rack=dst[0], slot=dst[1:],
               offset=name.split("_")[1], dx_mm=dx, dy_mm=dy, category=category,
               strict_pass=int(r["success"]), failure=r.get("failure",""), phase=r["phase"],
               steps=r["steps"], yaw_deg=r["approach"]["yaw_deg"], turn_deg=r["approach"]["turn_deg"],
               sim_s=round(r["sim_s"], 6), process_s=timer["wall_s"], warnings=sum(r["warnings"]),
               pickup_touch=int(source_touch), place_touch=int(dest_touch), contact_types=" ".join(hits),
               divider_ticks=div["ticks"] if div else 0,
               first_divider=div["first"]["phase"] if div else "",
               last_tick_divider=div["last_step"] if div else "",
               peak_point_n=div["peak"]["normal_n"] if div else "",
               deepest_um=div["deepest"]["distance_um"] if div else "",
               rib_gap_mm=rib.get("mm",""), rib_phase=rib.get("phase",""),
               min_pad_n=min(r["min_pad_n"]) if "min_pad_n" in r else "",
               drift_mm=r.get("max_grip_drift_mm",""), neighbor_mm=r.get("neighbor_max_mm",""),
               initial_supported=r["initial_supported"], final_supported=r.get("final_supported",""),
               terminal_floor=terms.get("floor",""), source_empty=r.get("source_empty",""),
               final_xy_mm=r.get("destination_xy_error_mm",""), final_margin_mm=terms.get("min_wall_mm",""),
               floor_n=r.get("before_release",{}).get("floor_normal_N",""),
               shaft_um="", shaft_phase="", shaft_step="", shaft_depth_mm="")
    row.update(shaft_trace(folder/"result", s, r))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("csv", type=Path)
    p.add_argument("--subset", type=Path, help="Optional explicit case IDs, one per line")
    a = p.parse_args()
    ids = dict(cases())
    if a.subset:
        ids = {k: ids[k] for k in a.subset.read_text().splitlines()}
    s = VialEnv(tips="slim")
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda k: summarize(a.root, s, k), ids.items()))
    with a.csv.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), Counter((r["rack"], r["category"]) for r in rows), flush=True)


if __name__ == "__main__":
    main()
