"""Freeze matched circle-pick policies and compare their paired physical outcomes."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path
import secrets

import numpy as np

from campaign import HERE, digest, dump_new
from train_goal_pick import freeze


def read(path):
    return json.loads(path.read_text())


def arm_paths(study):
    names = read(study / "design.json")["arms"]
    arms = {key: study.parent / names[key] for key in ("upright", "free")}
    for key, run in arms.items():
        contract = read(run / "contract.json")
        if contract.get("attitude", "upright") != key or contract["observation"] not in ("lk-circle", "lk-circle-rgb"):
            raise ValueError(f"Unexpected observation or attitude in {run}")
        if Path(read(run / "comparison.json")["study"]).resolve() != study:
            raise ValueError(f"Run belongs to another study: {run}")
    return arms


def register(study, upright, free):
    paths = dict(upright=upright.resolve(), free=free.resolve())
    if any(p.parent != study.parent for p in paths.values()):
        raise ValueError("Keep both initialized runs and the study in the same results directory.")
    for key, p in paths.items():
        c = read(p / "contract.json")
        if c["observation"] not in ("lk-circle", "lk-circle-rgb") or c.get("attitude", "upright") != key or list(p.glob("train_*.json")):
            raise ValueError(f"Register a fresh circle {key} run before sampling: {p}")
    study.mkdir(exist_ok=False)
    dump_new(study / "design.json", dict(arms={k: p.name for k, p in paths.items()},
             training="Identical round sizes and paired starts; balanced sampling independent of outcomes.",
             evaluation="Same selected round, whole-rack development and one freshly seeded paired final panel."))
    for key, p in paths.items():
        dump_new(p / "comparison.json", dict(study=str(study), attitude=key, development_sampling="balanced"))


def validate(study, rounds):
    arms = arm_paths(study)
    upright, free = arms.values()
    a, b = [read(run / "contract.json") for run in arms.values()]
    for key in ("scene_sha256", "calibration_sha256", "pairs", "horizon", "initialization_seed", "observation"):
        if a[key] != b[key]:
            raise ValueError(f"The two arms differ in {key}.")
    if a.get("actor_inputs") != b.get("actor_inputs"):
        raise ValueError("The actor input contract differs between arms.")
    totals = Counter()
    selection = {}
    public_sources = ("vial_learning/lk_circle.py", "vial_learning/goal_pick_policy.py",
                      "vial_learning/goal_pick_deploy.py", "vial_learning/goal_pick_native.py", "simulation/cameras.py")
    if a["observation"] == "lk-circle-rgb":
        public_sources += ("vial_learning/rgb_circle.py", "vial_learning/native_run.py", "vision.py")
    current = {k: digest(HERE.parent / k) for k in public_sources}
    for prefix in ("verification", "coverage"):
        panel = f"{prefix}_{rounds:03d}"
        files = [r / panel / "schedule.json" for r in arms.values()]
        if all(f.exists() and (f.parent / "summary.json").exists() for f in files):
            if all(all(read(f)["code"].get(k) == v for k, v in current.items()) for f in files):
                break
    else:
        raise ValueError("Verify both candidates on the full open rack with the deployment observer before freezing.")
    for name, run in arms.items():
        parent = digest(run / "weights/initial.pt")
        if parent != read(run / "contract.json")["initial_sha256"]:
            raise ValueError(f"The random initialization changed in {run}.")
        for i in range(1, rounds + 1):
            tag = f"train_{i:03d}"
            if (upright / (tag + ".json")).read_bytes() != (free / (tag + ".json")).read_bytes():
                raise ValueError(f"Different station starts in {tag}.")
            # The initial upright collection predates the free-action implementation.
            # Later open rounds capture one worker source for both action interfaces.
            if i >= 3 or a["observation"] == "lk-circle-rgb":
                worker_sources = [read(r / tag / "schedule.json")["code"] for r in arms.values()]
                if worker_sources[0] != worker_sources[1]:
                    raise ValueError(f"Different native implementations in matched {tag}.")
            summary = read(run / tag / "summary.json")
            fit = read(run / f"weights/ppo_{i:03d}.json")
            other = read((free if name == "upright" else upright) / f"weights/ppo_{i:03d}.json")
            if (fit.get("grip_reward_sha256") != other.get("grip_reward_sha256") or
                    fit.get("exploration_sha256") != other.get("exploration_sha256") or
                    fit.get("approach_update", {}).get("sha256") != other.get("approach_update", {}).get("sha256") or
                    fit.get("contact_update", {}).get("sha256") != other.get("contact_update", {}).get("sha256")):
                raise ValueError(f"Different training settings in {tag}.")
            checkpoint = run / f"weights/ppo_{i:03d}.pt"
            if (fit["parent"] != parent or fit["checkpoint"] != digest(checkpoint) or
                    read(run / tag / "schedule.json")["weights"]["pick"]["sha256"] != parent):
                raise ValueError(f"Inconsistent on-policy lineage at {checkpoint}.")
            parent = fit["checkpoint"]
            totals[name] += summary["scheduled"]
        coverage = read(run / panel / "summary.json")
        if read(run / panel / "schedule.json")["weights"]["pick"]["sha256"] != parent:
            raise ValueError("Open whole-rack coverage must use the selected checkpoint.")
        if read(upright / (panel + ".json")) != read(free / (panel + ".json")):
            raise ValueError("Different open coverage scenes.")
        selection[name] = dict(checkpoint=str(checkpoint), sha256=parent, training_episodes=totals[name],
                               open_panel=panel, open_correct=coverage["success"], open_trials=coverage["scheduled"])
    return selection


def freeze_pair(study, rounds):
    arms = arm_paths(study)
    with (study / ".selection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        choice = dict(round=rounds, arms=validate(study, rounds))
        path = study / "selection.json"
        if path.exists():
            if read(path) != choice:
                raise ValueError("This study already selected different weights.")
        else:
            if any((r / "frozen.json").exists() or (r / "sealed").exists() for r in arms.values()):
                raise ValueError("An arm has already used a final test.")
            dump_new(path, choice)
        panel = study / "final_panel.json"
        if not panel.exists():
            dump_new(panel, dict(selection_sha256=digest(path), seed=70000000 + secrets.randbelow(10000000)))
        outcome = read(panel)
        if outcome["selection_sha256"] != digest(path):
            raise ValueError("Final test seed belongs to another selection.")
        for name, run in arms.items():
            if not (run / "frozen.json").exists():
                freeze(run, Path(choice["arms"][name]["checkpoint"]), paired_seed=outcome["seed"])
            receipt = read(run / "frozen.json")
            if receipt["evaluation_seed"] != outcome["seed"] or receipt["sha256"] != choice["arms"][name]["sha256"]:
                raise ValueError("Mismatched frozen weights or held-out seeds.")


def paired_results(study):
    arms = arm_paths(study)
    selected = read(study / "selection.json")
    final_seed = read(study / "final_panel.json")["seed"]
    cases = [read(run / "sealed.json") for run in arms.values()]
    if cases[0] != cases[1] or cases[0][0]["seed"] != final_seed:
        raise ValueError("The final physical trials are not paired.")
    reports = {}
    for name, run in arms.items():
        header = read(run / "sealed/summary.json")
        schedule = read(run / "sealed/schedule.json")
        if schedule["weights"]["pick"]["sha256"] != read(run / "frozen.json")["actor_sha256"]:
            raise ValueError("The final evaluation used another actor.")
        rows = [read(run / "sealed" / f"pick_{c['seed']}/report.json") for c in cases[0]]
        if len(rows) != header["scheduled"] or sum(bool(r.get("task_success")) for r in rows) != header["success"]:
            raise ValueError("Incomplete final data.")
        reports[name] = rows
    agree = Counter()
    starts = []
    different_headings = 0
    for u, f in zip(*reports.values()):
        us, fs = bool(u.get("task_success")), bool(f.get("task_success"))
        agree["both" if us and fs else "upright_only" if us else "free_only" if fs else "neither"] += 1
        if "shared_start" in u and "shared_start" in f:
            starts.append(np.linalg.norm(np.array(u["shared_start"]["flange"])[:3, 3] -
                                         np.array(f["shared_start"]["flange"])[:3, 3]) * 1000.)
            different_headings += u["shared_start"]["yaw_deg"] != f["shared_start"]["yaw_deg"]
    result = {"round": selected["round"], "final_seed": final_seed, "paired_cases": len(cases[0]),
              "agreement": dict(agree), "compared_starts": len(starts),
              "median_start_difference_mm": float(np.median(starts)) if starts else None,
              "max_start_difference_mm": max(starts, default=None), "different_start_headings": different_headings, "arms": {}}
    for name, rows in reports.items():
        picks = [r.get("pick", {}) for r in rows]
        peaks = [p["peak_axis_tilt_deg"] for p in picks if p.get("decisions") and "peak_axis_tilt_deg" in p]
        gravity = [p["peak_tilt_from_gravity_deg"] for p in picks if p.get("decisions") and "peak_tilt_from_gravity_deg" in p]
        successful_steps = [len(p["decisions"]) for r, p in zip(rows, picks) if r.get("task_success")]
        errors = []
        for case in cases[0]:
            path = arms[name] / "sealed" / f"pick_{case['seed']}/rollout.npz"
            if not path.exists():
                continue
            with np.load(path) as rollout:
                public, judge = rollout["state"], rollout["judge"]
                # Both offsets share the measured fingertip. Opposite signs cancel it.
                residual_mm = public[:, :2] * 12.545 + judge[:, :2] * 10.
                seated = (public[:, 6] == 1.) & (judge[:, 4] < .5) & (np.abs(judge[:, 3]) < .02)
                errors.extend(np.linalg.norm(residual_mm[seated], axis=1))
        result["arms"][name] = dict(correct=sum(bool(r.get("task_success")) for r in rows),
            wrong=sum(bool(p.get("wrong_tube")) for p in picks), decisions=sum(len(p.get("decisions", [])) for p in picks),
            tracking_stops=sum(p.get("tracking_stops", 0) for p in picks),
            reacquisitions=sum(p.get("reacquisitions", 0) for p in picks),
            tracking_failures=sum(p.get("failure_kind") == "tracking" for p in picks),
            measured_tilts=len(peaks), median_peak_axis_tilt_deg=float(np.median(peaks)) if peaks else None,
            max_peak_axis_tilt_deg=max(peaks, default=None),
            median_peak_from_gravity_deg=float(np.median(gravity)) if gravity else None,
            max_peak_from_gravity_deg=max(gravity, default=None),
            median_decisions_per_success=float(np.median(successful_steps)) if successful_steps else None,
            visible_decisions=len(errors), optical_xy_p95_mm=float(np.percentile(errors, 95)) if errors else None,
            optical_xy_max_mm=float(np.max(errors)) if errors else None,
            color_only_starts=sum(r.get("depth_annotator") is False for r in rows),
            failure_reasons=dict(Counter(p.get("error", r.get("error", "unspecified")) for r, p in zip(rows, picks)
                                         if not r.get("task_success"))))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("register", "freeze", "report"))
    cli.add_argument("--study", type=Path, required=True)
    cli.add_argument("--round", type=int)
    cli.add_argument("--upright", type=Path)
    cli.add_argument("--free", type=Path)
    args = cli.parse_args()
    study = args.study.resolve()
    if args.mode == "register":
        if not args.upright or not args.free:
            cli.error("Supply the two separately initialized runs.")
        register(study, args.upright, args.free)
    elif args.mode == "freeze":
        if not args.round or args.round < 1:
            cli.error("Choose a trained round using open whole-rack results for both arms.")
        freeze_pair(study, args.round)
    else:
        result = paired_results(study)
        target = study / "summary.json"
        if target.exists() and read(target) != result:
            raise ValueError("The final comparison has already been recorded.")
        if not target.exists():
            dump_new(target, result)
        print(json.dumps(result, indent=2))
