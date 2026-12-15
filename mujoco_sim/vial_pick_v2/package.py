"""Join the order receipts and produce a read-only evidence bundle."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import csv
import json
import shutil
import sys

import numpy as np


def orders(root, out):
    rows = []
    for case in sorted((root/"orders").glob("*/result")):
        name = case.parent.name
        r = json.loads((case/"report.json").read_text())
        events = r["events"]
        a = np.load(case/"states.npz")
        scene = Path("runs/rgb_eval_v2")/name
        matches = sum((case/f"{i}.png").read_bytes()==(scene/f"{i}.png").read_bytes() for i in range(5))
        if (r["initial_supported"]!=199 or any(r["warnings"]) or not np.isfinite(a["qpos"]).all()
                or len(a["actions"]) != (r["steps"]+5)//6 or r["tips"]!="slim"
                or not (case.parent.with_suffix(".log")).read_text().endswith("exit=0\n")):
            raise ValueError(f"Inspect {name}")
        if not (r["success"] and all(r["stages"].values()) and r["final_supported"]==199
                and r["terminal"]["samples"]==r["terminal"]["floor"]==20 and r["source_empty"]
                and r["terminal"]["passed"] and events["hold"]["step"]-events["lift"]["step"]==360):
            raise ValueError(f"Missing success evidence at {name}")
        src,dst=r["source"],r["destination"]
        start,end = r["measurements"][src],r["measurements"][dst]
        rows.append(dict(scene=name,source=src,destination=dst,tip=r["tips"],matched_images=matches,
                         pick_state=start["state"],place_state=end["state"],
                         pick_x_mm=start["xy"][0],pick_y_mm=start["xy"][1],
                         place_x_mm=end["xy"][0],place_y_mm=end["xy"][1],
                         yaw_deg=r["measured_route_yaw"],lift_mm=r["lift_mm"],min_pad_n=min(r["min_pad_n"]),
                         grip_drift_mm=r["max_grip_drift_mm"],neighbor_mm=r["neighbor_max_mm"],
                         contacts="|".join(r["contacts"]),supported=r["final_supported"],dwell=r["terminal"]["floor"],
                         source_empty=r["source_empty"],strict_pass=r["success"],steps=r["steps"],sim_s=r["sim_s"],
                         final_xy_mm=r["destination_xy_error_mm"],wall_s=r["episode_wall_s"]))
    print("Order count",len(rows),"matching frames",sum(r["matched_images"] for r in rows))
    with (out/"orders.csv").open("x", newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def package(root):
    out = root/"delivery"
    orders(root,out)
    counts = Counter()
    videos = out/"video"
    videos.mkdir()
    with ZipFile(out/"evidence.zip", "x", compression=ZIP_DEFLATED, compresslevel=4) as evidence:
        for p in sorted(root.rglob("report.json")):
            case = p.parent.parent
            group = case.parent.name if case.parent!=root else "original"
            if case.name=="first_order":
                group="bridge_control"
            r = json.loads(p.read_text())
            counts[group,r["success"]] += 1
            if not r["success"]:
                video = videos / f"{group}_{case.name}.mp4"
                shutil.copyfile(case/"motion.mp4",video)
            for path in [p, p.with_name("trace.json"),case/"time.txt",case/"log"]:
                if path.is_file():
                    evidence.write(path,path.relative_to(root))
            if group in ("orders","bridge_control"):
                for path in [p.with_name("states.npz"),*p.parent.glob("*.png")]:
                    evidence.write(path,path.relative_to(root))
        for folder in (root,root/"source_v2",root/"vision",root/"orders"):
            for p in folder.iterdir():
                if p.is_file():
                    evidence.write(p,p.relative_to(root))
        for p in [*Path("vial_pick_v2").glob("*.py"), *Path("vial_pick_v2").glob("*.json"),
                  Path("vial_rgb_plan/pick_plan.csv")]:
            evidence.write(p,"current/"+str(p))
    print(counts)
    print("Total",sum(counts.values()),"failed",len(list(videos.glob("*.mp4"))))
    shutil.copyfile(root/"pick_AF5_n/result/transfer.mp4",out/"initial_control.mp4")
    shutil.copyfile(root/"vision/grid.py",out/"grid.py")
    shutil.copyfile(Path("vial_rgb_plan/pick_plan.csv"),out/"pick_plan.csv")


if __name__=="__main__":
    package(Path(sys.argv[1]))
