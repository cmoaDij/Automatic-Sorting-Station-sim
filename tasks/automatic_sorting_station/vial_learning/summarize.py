"""Publish the native skill outcomes, including initializations and failed jobs."""

import argparse
import csv
import json
import os
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def case_row(path, root, category):
    info = read(path)
    kind = info["skill"]
    work = info.get("skills", {})
    relevant = [work[k] for k in ("pick", "place") if k in work]
    error = info.get("error") or next((v.get("error") for v in relevant if v.get("error")), "")
    if not error and not info.get("task_success"):
        error = "Native physical outcome checks failed"
    requested = sum("requested_mm" in phase for v in relevant for phase in v["phases"])
    return {"split":category, "skill":kind, "seed":info["seed"], "source":info["source"],
            "destination":info["destination"], "requested_actions":requested,
            "pick_pass":work.get("pick", {}).get("success"), "place_pass":work.get("place", {}).get("success"),
            "task_pass":bool(info.get("task_success")), "failed_before_first_action":requested == 0,
            "reason":error, "report":str(path.relative_to(root))}


def read_group(path, root, category):
    manifest = read(path / "schedule.json")
    rows = []
    for case in manifest["cases"]:
        receipt = path / f"{case['skill']}_{case['seed']}" / "report.json"
        if not receipt.exists():
            raise ValueError(f"Missing planned evaluation case {receipt}")
        rows.append(case_row(receipt, root, category))
    return rows


def counts(rows, skill):
    subset = [row for row in rows if row["skill"] == skill]
    return {"passed":sum(row["task_pass"] for row in subset), "attempted":len(subset),
            "before_first_action":sum(row["failed_before_first_action"] for row in subset)}


def fraction(n):
    return f"{n['passed']}/{n['attempted']}"


def checkpoint_history(final):
    receipts = {read(f)["checkpoint_sha256"]: f for f in final.parents[1].glob("*/training.json")}
    current = final.with_name("training.json")
    history = []
    while current is not None:
        record = read(current)
        history.append((current.parent, record))
        parent = record.get("previous_sha256")
        current = receipts[parent] if parent else None
    return list(reversed(history))


def paired_development(family, skill, checkpoint_hash):
    for schedule in sorted((family / "development").glob("*/schedule.json")):
        if read(schedule)["weights"].get(skill) == checkpoint_hash:
            return schedule.parent
    raise ValueError(f"No development evaluation of {skill} checkpoint {checkpoint_hash}")


def mixed_placement_starts(root, recoveries):
    totals = {}
    for manifest in sorted(root.glob("**/rollouts/ppo_*/schedule.json")):
        cases = [c for c in read(manifest)["cases"] if c["skill"] == "place"]
        if not any(c.get("place_start") == "expert-grasp" for c in cases):
            continue
        for case in cases:
            path = manifest.parent / f"place_{case['seed']}" / "report.json"
            original = str(path.relative_to(root))
            if original in recoveries:
                replacement = root / recoveries[original]
                before, after = read(path), read(replacement)
                if (before.get("skills") or any(before.get(k) != after.get(k)
                        for k in ("skill","source","destination","seed","place_start"))):
                    raise ValueError(f"Recovery must precede control and preserve the original case: {original}")
                path = replacement
            outcome = case_row(path, root, "online training")
            group = totals.setdefault(case.get("place_start","staged"), {"passed":0, "attempted":0, "before_first_action":0})
            group["attempted"] += 1
            group["passed"] += int(outcome["task_pass"])
            group["before_first_action"] += int(outcome["failed_before_first_action"])
    return totals


def write_summary(root):
    pins = read(root / "freeze.json")
    held = read_group(root / "heldout", root, "heldout")
    selected = {skill:Path(path) for skill,path in pins["paths"].items()}
    import hashlib
    for skill, f in selected.items():
        if hashlib.sha256(f.read_bytes()).hexdigest() != pins["weights"][skill]:
            raise ValueError(f"Frozen {skill} weights changed.")
    handover = root / "policies"
    handover.mkdir(exist_ok=True)
    for skill, path in selected.items():
        link = handover / (skill + ".pt")
        if link.is_symlink() and link.resolve() == path.resolve():
            continue
        link.symlink_to(os.path.relpath(path, handover))
    groups, training = {}, {}
    all_rows = list(held)
    local_link = lambda p: os.path.relpath(p, root)
    for skill, final in selected.items():
        # Each registered family has its own IL, RL and matched development runs.
        family = final.parents[3]
        lineage = checkpoint_history(final)
        il_path = paired_development(family, skill, lineage[0][1]["checkpoint_sha256"])
        rl_path = paired_development(family, skill, pins["weights"][skill])
        dev_il = read_group(il_path, root, f"{skill}_development_il")
        dev_rl = read_group(rl_path, root, f"{skill}_development_ppo")
        dev_il = [r for r in dev_il if r["skill"] == skill]
        dev_rl = [r for r in dev_rl if r["skill"] == skill]
        if [(r["seed"],r["source"],r["destination"]) for r in dev_il] != [(r["seed"],r["source"],r["destination"]) for r in dev_rl]:
            raise ValueError("Development comparisons must be paired by scene and seed.")
        all_rows.extend(dev_il + dev_rl)
        groups[skill] = {"IL_dev":counts(dev_il,skill), "RL_dev":counts(dev_rl,skill),"RL_heldout":counts(held,skill)}
        notes = []
        for item, receipt in lineage:
            notes.append({"mode":receipt["mode"],"checkpoint":local_link(item / "policy.pt"),
                          "training_report":local_link(item / "training.json"),"trials":len(receipt["trials"]),
                          "decisions":sum(t["steps"] for t in receipt["trials"]),
                          "training_rows":sum(t.get("training_rows", t["steps"]) for t in receipt["trials"]),
                          "actor_updates":receipt["updates"], "action_frame":receipt.get("action_frame","flange")})
        training[skill] = notes
    groups["chained"] = counts(held, "both")
    io = {"weights_sha256":pins["weights"], "image":{"layout":"HWC uint8 RGB", "shape":[120,160,3],
          "processing":"Draw the persistent slot marker and accepted forward/backward LK pairs at 640x480, then resize."},
          "state":["phase one-hot (4)", "(tracked pixel - phase reference) / 36 (2)",
                   "nominal tool-to-cell displacement in base XY metres * 250 (2)",
                   "(base flange height in metres - 0.210) / 0.045", "jaw gap in metres / 0.030",
                   "jaw force in newtons", "J2 motor current in amperes / 4",
                   "zero-based row / 9", "zero-based column / 9", "image-supported target flag"],
          "pixel_reference":{"pick":[339.63,343.31],"place":"nominated opening reprojected from the rack survey"},
          "commands":["lateral X (mm)", "lateral Y (mm)", "flange height (mm)", "jaw width (mm)"],
          "action_frame":{skill:notes[-1]["action_frame"] for skill,notes in training.items()},
          "hardware_registration":["wrist intrinsics and hand-eye","rack support and release planes",
                                   "tool center point","grip, current and insertion interlocks"],
          "physical_validation":"pending"}
    (handover / "io.json").write_text(json.dumps(io, indent=2) + "\n")
    photo = root / "appearance/photometry.json"
    recovery_file = root / "training_recoveries.json"
    recoveries = read(recovery_file) if recovery_file.exists() else {}
    starts = mixed_placement_starts(root, recoveries)
    final_report = {"backend":"Isaac Sim 5.1, CPU PhysX, RTX camera, CUDA PyTorch training",
                    "physical_validation":"pending", "metrics":groups, "selected_training":training,
                    "place_starts_in_mixed_training":starts, "training_infrastructure_recoveries":recoveries,
                    "heldout_cases":held, "photometry":read(photo) if photo.exists() else None}
    (root / "results.json").write_text(json.dumps(final_report, indent=2) + "\n")
    with (root / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=all_rows[0].keys())
        writer.writeheader()
        writer.writerows(all_rows)
    import cv2
    import numpy as np
    examples = []
    for skill in ("pick","place"):
        for row in held:
            f = (root / row["report"]).parent / skill / "transitions.npz"
            if row["skill"] == skill and f.exists():
                with np.load(f, allow_pickle=False) as data:
                    marked = cv2.cvtColor(data["image"][0], cv2.COLOR_RGB2BGR)
                tile = cv2.resize(marked, (320,240), interpolation=cv2.INTER_NEAREST)
                tile = cv2.copyMakeBorder(tile, 24, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(tile, f"{skill}  {row['seed']}", (8,17), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
                examples.append(tile)
                break
    if examples and not cv2.imwrite(str(root / "policy_input.png"), np.hstack(examples)):
        raise OSError("Could not save actual network inputs.")
    lines = [
        "# V4 vial skills with ReinFlow", "",
        "Each count is a complete native attempt. Initialization failures count in the denominator. "
        "The independent placement starts with a dynamically held vial. The chained test uses the actual learned pick.", "",
        "| Skill | Imitation development | ReinFlow development | Frozen ReinFlow test | Failed before a test action |",
        "|---|---:|---:|---:|---:|"]
    for skill in ("pick","place"):
        g=groups[skill]
        lines.append(f"| {skill.capitalize()} | {fraction(g['IL_dev'])} | {fraction(g['RL_dev'])} | "
                     f"{fraction(g['RL_heldout'])} | {g['RL_heldout']['before_first_action']} |")
    lines += [f"| Chained pick and place | | | {fraction(groups['chained'])} | {groups['chained']['before_first_action']} |", "",
              "The development set and the frozen test have different seeds. Paired development runs use the same scene "
              "and jitter seeds. Physical grip resets can still produce different initial contacts. "
              "The simulator checks the nominated vial, physical lift, jaw feedback, seating and neighboring vials.", "",
              "## Weights and evidence", ""]
    for skill in ("pick","place"):
        notes=training[skill]
        lines.append(f"- {skill.capitalize()} used {notes[0]['trials']} successful demonstrations "
                     f"({notes[0]['decisions']} executed waypoints, {notes[0]['training_rows']} supervised rows), followed by "
                     f"{sum(n['decisions'] for n in notes[1:])} fresh on-policy decisions across {len(notes)-1} rounds. "
                     f"[Imitation weights]({notes[0]['checkpoint']}) · [Frozen ReinFlow weights](policies/{skill}.pt) · "
                     f"[Final training receipt]({notes[-1]['training_report']})")
    lines.append("- [All matched development and held-out outcomes with reasons](results.csv) · [Machine-readable summary](results.json) · [Frozen configuration and weight hashes](freeze.json)")
    lines.append("- [Policy camera, telemetry and action units](policies/io.json)")
    if examples:
        lines.append("- [Actual held-out network inputs with LK markers](policy_input.png)")
    for choices in ((("Real captures and original scene","source_review.jpg"),
                     ("Registered native before/after images","appearance/registered.jpg"),
                     ("Reusable derivative scene","appearance/scene/automatic_sorting_station.usda")),
                    (("Run contract","contract.json"),("Development hypotheses","development/refinement.json"),
                     ("Regression tests","final_unit_tests.log"))):
        links = [f"[{name}]({path})" for name,path in choices if (root / path).exists()]
        if links:
            lines.append("- " + " · ".join(links))
    lines += ["", "## Frozen cases", "", "| Skill | Source → destination | Seed | Passed | Observation or stop |",
              "|---|---|---:|---|---|"]
    for row in held:
        reason = (row["reason"] or "Registered native checks passed").replace("|","/")
        lines.append(f"| {row['skill']} | {row['source']} → {row['destination']} | {row['seed']} | "
                     f"{'Yes' if row['task_pass'] else 'No'} | [{reason}]({row['report']}) |")
    if starts:
        lines += ["", "## Placement starts during online training", "",
                  "The mixed training batches expose differences between grasp initializations. The independent frozen "
                  "placement cases above all use the staged initializer.", "",
                  "| Initialization | Passed / attempted | Failed before the first place action |", "|---|---:|---:|"]
        for start, values in sorted(starts.items()):
            lines.append(f"| {start} | {fraction(values)} | {values['before_first_action']} |")
    lines += ["", "All motion and contact checks were simulated. CUDA was used for learning and RTX rendered the wrist images. "
              "The hardware data supplied visual references. Physical robot validation is pending.", ""]
    (root / "README.md").write_text("\n".join(lines))
    return groups


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    print(json.dumps(write_summary(p.parse_args().run.resolve()),indent=2))
