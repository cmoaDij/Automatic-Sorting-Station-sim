"""Read the saved evidence and replay each scanner choice from PNG pixels on CPU."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from vial_ppo_stock_v1.episode import save_json
from .registered import plan


def load(path):
    return json.loads(path.read_text())


def expected_pairs():
    matched = {(a+r+c,b+r+c) for a,b in ("AB","BA") for r in "BCDEFGHJ" for c in "23456789"}
    forward = [("AB2","BJ9"),("AB9","BJ2"),("AJ9","BB2"),
               ("AJ2","BB9"),("AF5","BB9"),("AB2","BF6")]
    mixed = set(forward) | {(b,a) for a,b in forward}
    return matched,mixed


def describe(values):
    return dict(min=min(values),median=np.median(values),mean=np.mean(values),max=max(values))


def verify(folder,scanner):
    manifest = load(folder/"manifest.json")
    for name,digest in manifest["actors"].items():
        path = Path(name)
        if not scanner:
            path = folder.parent/path
        assert sha256(path.read_bytes()).hexdigest()==digest,name
    with (folder/"orders.csv").open() as table:
        rows = list(csv.DictReader(table))
    pairs = [(r["source"],r["destination"]) for r in rows]
    matched,mixed = expected_pairs()
    assert len(rows)==len(set(pairs))==140 and set(pairs)==matched|mixed
    assert set(tuple(p[:2]) for i,p in manifest["orders"])==set(pairs)
    settings = {(a,b):angle for _,(a,b,angle) in manifest["orders"]} if scanner else {}
    stats = Counter()
    moves = []
    floors,labels = [],[]
    decisions = Counter()
    for row,(a,b) in zip(rows,pairs):
        path = folder/(a+"_"+b)
        r = load(path/"report.json")
        assert (r["source"],r["destination"])==(a,b) and row["success"]=="True" and r["success"]
        assert r["tips"]=="stock" and r["completed"] and not sum(r["warnings"])
        assert r["grasp"] and r["pick"] and r["carry"] and r["side_visual"]["detected"]
        assert r["pick_end"]-r["hold_start"]==r["hold_ticks"]==360 and r["lift_command_mm"]>=36
        assert r["initial_supported"]==r["final_supported"]==199 and r["source_empty"]
        terminal = r["terminal"]
        assert terminal["passed"] and terminal["samples"]==terminal["floor"]==20
        floors.append(r["before_release"]["floor_normal_N"])
        assert floors[-1]>0
        assert r["destination_xy_error_mm"]==float(row["destination_xy_error_mm"])
        stats[a[0]+b[0]+("_matched" if (a,b) in matched else "_mixed")] += 1
        for task in ("pick","place"):
            with np.load(path/(task+".npz")) as archive:
                acts = archive["action"]
                assert len(acts[0])==6 and np.isfinite(acts).all() and np.max(np.abs(acts))<=1
                assert (np.diff(archive["step"])==24).all()
                decisions[task] += len(acts)
        if scanner:
            scan = r["scan"]
            expected = f"{a[0]}{'ABCDEFGHJK'.index(a[1])+1:02d}{int(a[2:]):02d}"
            assert scan["success"] and scan["decoded"]==expected==row["decoded"]==r["printed"]
            labels.append(expected)
            assert r["pick_end"]<r["reader_entry"]<=scan["step"]<r["place_start"]
            assert scan["moves"]==len(scan["samples"])-1
            moves.append(scan["moves"])
            assert r["actors"]==manifest["actors"]
            assert r["expected"]==expected==row["expected"]
            assert settings[a,b]==r["angle_deg"]==float(row["angle_deg"])
            assert r["pick_end"]<r["inspect_start"]<r["inspect_step"]<r["aligned_step"]<r["reader_entry"]
            assert scan["first"]==(scan["moves"]==0)==(row["initial_read"]=="True")
            assert scan["elapsed_s"]==(scan["step"]-r["reader_entry"])/720<90
            assert scan["inspection_to_read_s"]==(scan["step"]-r["inspect_step"])/720
            assert sorted(p.name for p in path.glob("*.png"))==["top.png","wrist.png"]
            views = [cv2.cvtColor(cv2.imread(str(path/f"{name}.png")),cv2.COLOR_BGR2RGB)
                     for name in ("wrist","top")]
            proposed = plan(scanner,*views)
            assert proposed==scan["proposals"] and proposed[0]==int(row["heading_deg"])
            decisions["scan"] += 1
            assert len(scan["samples"])<=len(proposed)
            for i,x in enumerate(scan["samples"]):
                assert x["relative_j6_deg"]==proposed[i]
                assert x["decoded"]==(expected if i==scan["moves"] else None)
                assert x["step"]>=(scan["samples"][i-1]["step"]+1 if i else r["reader_entry"])
            assert scan["step"]==scan["samples"][-1]["step"]
    result = dict(suite=str(folder),success=len(rows),orders=stats,actor_decisions=decisions,
                  hold=360,terminal=20,supported=199,solver_warnings=0,
                  affected_by_divider=sum(int(x["divider_ticks"])>0 for x in rows),
                  total_divider_ticks=sum(int(x["divider_ticks"]) for x in rows),
                  floor_before_release_N=describe(floors),wall_s=load(folder/"summary.json")["wall_s"])
    for name in ("lift_mm","max_grip_drift_mm","destination_xy_error_mm","neighbor_max_mm"):
        result[name] = describe([float(x[name]) for x in rows])
    if scanner:
        result.update(moves=describe(moves),move_counts=Counter(moves),unique_codes=len(set(labels)),
                      first_read=moves.count(0),
                      bearing_error_deg=describe([abs((float(x["heading_deg"])-float(x["angle_deg"])+180)%360-180)
                                                  for x in rows]),
                      inspection_to_read_s=describe([float(x["inspection_to_read_s"]) for x in rows]),
                      total_sim_s=describe([float(x["steps"])/720 for x in rows]),
                      needed_turns=sum(i>0 for i in moves),
                      scan_seconds=describe([float(x["scan_s"]) for x in rows]),
                      distinct_angles=len(set(x["angle_deg"] for x in rows)))
    return result


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--direct",type=Path,required=True)
    p.add_argument("--scan",type=Path,required=True)
    p.add_argument("--scanner",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    scanner = torch.jit.load(str(args.scanner),map_location="cpu").eval()
    assert str(args.scanner) in load(args.scan/"manifest.json")["actors"]
    report = dict(direct=verify(args.direct,None),scan=verify(args.scan,scanner))
    save_json(args.out,report)
    print(args.out,report)
