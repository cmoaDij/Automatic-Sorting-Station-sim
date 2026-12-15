"""Verify strict runs and export tables, reports and failure videos."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import zipfile

from vial_task import model


def read(path):
    spec = json.loads((path/"case.json").read_text())
    dst = spec["destination"]
    src = "AF5" if dst[0] == "B" else "BF6"
    # The prior map reader hard-codes eight samples. Preserve all checks
    # while verifying the actual 8/12 matched timing and asset per series.
    row = json.loads((path/"result/report.json").read_text())
    cfg = row["settings"]
    timing = dict(line.split("=") for line in (path/"time.txt").read_text().splitlines())
    expected = model.inputs("slim")
    if path.parent.name == "relief":
        expected.pop("slim_tips.xml")
        asset = Path("runs/m2_v1_200.U82ZEUfH/straight.xml")
        expected[asset.name] = hashlib.sha256(asset.read_bytes()).hexdigest()
    count = 12 if path.parent.name == "slow" else 8
    if not (row["source"] == src and row["destination"] == dst and row["inputs"] == expected
            and cfg["place_mm"] == spec.get("place_mm", [0., 0.])
            and cfg["insert_samples"] == count and cfg["release_mm"] == 8.2 and cfg["record"]
            and row["until"] == "place" and row["tips"] == "slim" and row["stock"] == "dense"
            and row["physics_hz"] == 720 and row["control_hz"] == 120
            and not any(row["warnings"]) and row["initial_supported"] == 199
            and int(timing["exit"]) == int(not row["success"])
            and (path/"result/states.npz").stat().st_size):
        raise ValueError(f"Inspect inputs, exit or solver at {path}")
    if row["success"] and not (all(row["stages"].values()) and row["source_empty"]
                               and row["final_supported"] == 199 and row["terminal"]["passed"]
                               and row["terminal"]["floor"] == row["terminal"]["samples"] == 20):
        raise ValueError(f"Incomplete placement at {path}")
    if not all(row["settings"][k] == val for k, val in spec.items()):
        raise ValueError(path)
    return row


def summarize(path, r):
    cfg = r["settings"]
    label = path.name.split("_")[1]
    family = re.sub(r"[pm]\d*$", "", label)
    if label.startswith("xy"):
        family = "xy"
    if label in ("spin", "shift"):
        family = label
    div = r["destination_contacts"].get("tube_divider")
    row = r["stop_in_destination"]
    pre = r.get("before_release", {})
    success = r["success"]
    if success and (set(r["destination_contacts"]) - {"tube_divider"}
                    or (div and div["deepest"]["distance_um"] < 0)):
        raise ValueError(f"Inspect contact classification: {path}")
    rack = cfg.get("rack_pose", [0., 0., 0.])
    wall = dict(s.split("=") for s in (path/"time.txt").read_text().splitlines())
    return dict(series=path.parent.name, case=path.name, family=family,
                src=r["source"], dst=r["destination"],
                x_mm=cfg["place_mm"][0], y_mm=cfg["place_mm"][1], z_mm=cfg["z_mm"],
                pick_x_mm=cfg["pick_mm"][0], pick_y_mm=cfg["pick_mm"][1],
                tilt_axis_deg=cfg["axis_deg"], rack_x_mm=rack[0], rack_y_mm=rack[1],
                rack_yaw_deg=rack[2], camera_x_mm=cfg["calib"][0], camera_y_mm=cfg["calib"][1],
                camera_yaw_deg=cfg["calib"][2], net_camera_x_mm=r["calibration_mm"][0],
                net_camera_y_mm=r["calibration_mm"][1], fit_sigma_mm=cfg["fit_mm"],
                insert_samples=cfg["insert_samples"], allowance_mm=cfg.get("allowance_mm", 0.),
                success=int(success),
                outcome=("touch" if div else "clear") if success else "fail",
                failure=r.get("failure", ""), phase=r["phase"], step=r["steps"],
                pick_hits=" ".join(r["pick_contacts"]), place_hits=" ".join(r["destination_contacts"]),
                divider_ticks=div["ticks"] if div else 0,
                deepest_um=div["deepest"]["distance_um"] if div else "",
                peak_point_n=div["peak"]["normal_n"] if div else "",
                first_phase=div["first"]["phase"] if div else "",
                min_rib_gap_mm=r["rib_wall_clearance"].get(r["destination"], {}).get("mm",""),
                min_pad_n=min(r["min_pad_n"]), drift_mm=r["max_grip_drift_mm"],
                neighbor_mm=r["neighbor_max_mm"], floor_n_before_open=pre.get("floor_normal_N", ""),
                stop_floor_n=row["floor_normal_N"], stop_gap_um=row["gap_um"],
                stop_margin_mm=row["immersed_wall_clearance_mm"],
                terminal_samples=r.get("terminal", {}).get("samples", 0),
                source_empty=r.get("source_empty", ""), final_supported=r.get("final_supported", ""),
                warnings=sum(r["warnings"]), sim_s=r["sim_s"], wall_s=wall["wall_s"],
                video=f"video/{path.name}.mp4" if (path/"motion.mp4").exists() else "")


def render(paths, straight):
    missing = [p for p in paths if not (p/"motion.mp4").exists() and not read(p)["success"]]
    entry = ["vial_insert_v2.variant", "--render"] if straight else ["vial_robust.clips"]
    for i in range(0, len(missing), 12):
        subprocess.run(["timeout", "-k", "2", "55", "python", "-m",
                        *entry, *missing[i:i+12]], check=True)


def export(root, paths, out):
    rows = [summarize(p, read(p)) for p in paths]
    if len(set(r["case"] for r in rows)) != len(rows):
        raise ValueError("Duplicate case name")
    out.mkdir()
    (out/"video").mkdir()
    with (out/"cases.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with zipfile.ZipFile(out/"evidence.zip", "x", zipfile.ZIP_DEFLATED) as z:
        for path, row in zip(paths, rows, strict=True):
            if row["video"]:
                dest = out/row["video"]
                shutil.copyfile(path/"motion.mp4", dest)
                subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-threads", "1",
                                "-i", dest, "-f", "null", "-"], check=True)
            elif not row["success"]:
                raise ValueError(f"Missing failure clip {path}")
            for file in ["case.json", "log", "time.txt", "result/report.json", "result/trace.json"]:
                z.write(path/file, (path/file).relative_to(root))
        for file in root.glob("*.*"):
            if file.is_file():
                z.write(file, file.name)
        for name in ("vial_insert_v2", "vial_task", "vial_robust", "vial_map"):
            for file in Path(name).glob("*.py"):
                z.write(file)
    with (out/"delivery.sha256").open("x") as f:
        for file in [out/"cases.csv", out/"evidence.zip", *sorted((out/"video").glob("*.mp4"))]:
            print(hashlib.sha256(file.read_bytes()).hexdigest(), file.relative_to(out), sep="  ", file=f)
    print(f"{len(rows)} cases, {sum(r['success'] for r in rows)} passes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("series", nargs="+")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--straight", action="store_true")
    args = parser.parse_args()
    paths = [p for s in args.series for p in sorted((args.root/s).iterdir()) if p.is_dir()]
    if args.out:
        export(args.root, paths, args.out)
    else:
        render(paths, args.straight)
