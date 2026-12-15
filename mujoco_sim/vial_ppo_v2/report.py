"""Reduce saved development runs without rerunning a policy or changing verdicts."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from vial_ppo_v1.plot import plot, COLORS

RUNS = ("axis", "early", "risk", "brake", "lead", "align", "control",
        "align43", "control43", "hybrid42", "hybrid43")
CHECKS = ("init", "cue", "check_mixed", "check_early", "unseen", "higher", "ablated")


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(path, rows):
    with path.open("x",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def detail(name, folder):
    for e in lines(folder/"episodes.jsonl"):
        with np.load(folder/f"lane_{e['lane']}.npz") as data:
            cmd = data["command_pose"]*1000
            ticks = data["solves"]
            touch = np.flatnonzero(ticks[:,:,1:3].max((1,2))>0)
            before = int(touch[0]) if touch.size else len(cmd)
            xy = cmd[before-1,:2] if before else np.zeros(2)
            yield dict(probe=name,lane=e["lane"],**e["case"],reason=e["reason"],
                       first_pad_step=before+1 if touch.size else None,precontact_x_mm=xy[0],precontact_y_mm=xy[1],
                       lowest_z_mm=cmd[:,2].min(),hold_span_mm=e["hold_span_mm"] if e["hold_ticks"] else None,
                       **{k:e[k] for k in ("lift_onset","peak_lift_mm","length","hold_ticks","drift_mm",
                           "lower_hits","upper_hits","collision","side_ticks","light_only","last_request")})


def report(root, output):
    output.mkdir()
    results, training, timing, curves = [], [], [], {}
    for name in (*RUNS,*CHECKS):
        folder = root/name
        for part in ("before","after"):
            if (folder/part).is_dir():
                results.extend(detail(name+"/"+part,folder/part))
        if name not in RUNS:
            continue
        episodes = lines(folder/"episodes.jsonl")
        rows = curves[name] = lines(folder/"metrics.jsonl")
        steps = 1024*len(rows)
        total = lambda key: sum(r[key] for r in rows)
        mean = lambda key: total(key)/len(rows)
        elapsed = total("rollout_s")+total("update_s")
        count = lambda key: sum(e[key] for e in episodes)
        b = [e for e in episodes if e["case"]["src"]=="BG7" and e["case"]["dx"]<-.15]
        training.append(dict(run=name,steps=steps,episodes=len(episodes),grasp=count("grasp"),lift=count("lift"),
                        strict=count("strict"),light=count("light_only"),collision=count("collision"),
                        lower_hits=count("lower_hits"),upper_hits=count("upper_hits"),
                        historic_BG7=sum(e["strict"] for e in b),BG7_trials=len(b)))
        timing.append(dict(run=name,steps=steps,sample_sps=steps/total("rollout_s"),train_sps=steps/elapsed,
                          wall_sps=steps/total("wall_s"),wall_s=total("wall_s"),
                          physical_ticks_per_s=sum(r["ticks_per_s"]*r["rollout_s"] for r in rows)/total("rollout_s"),
                          physics_stage_fps=mean("physics_fps"),rgb_stage_fps=mean("rgb_fps"),
                          forward_ms=mean("inference_ms"),update_s=mean("update_s"),cpu_cores=mean("cpu_cores"),
                          gpu_pct=mean("gpu_pct"),gpu_peak_mib=max(r["gpu_peak_mib"] for r in rows)))
    for name in ("common_align","common_align_survey"):
        results.extend(detail(name,root/name/"policy"))
    save(output/"evaluation.csv",results)
    save(output/"training.csv",training)
    save(output/"timing.csv",timing)
    for name, group in (("pilot",RUNS[:3]),("braking",RUNS[3:5]),
                        ("seed42",("align","control","hybrid42")),
                        ("seed43",("align43","control43","hybrid43"))):
        im = plot([(c,n,curves[n]) for c,n in zip(COLORS,group)])
        with (output/f"curves_{name}.png").open("xb") as f:
            im.save(f,format="PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    report(args.root,args.out)
