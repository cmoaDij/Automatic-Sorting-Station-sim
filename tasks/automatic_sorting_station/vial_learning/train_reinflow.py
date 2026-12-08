"""Pretrain on successful native demonstrations or update a frozen native rollout batch."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation.versions import artifact_path, check_receipt, environment_id, resolve_scene, scene_binding, scene_options
from vial_learning.reinflow import FlowPolicy, file_hash, read_policy


def gae(rewards, values, terminal, gamma=.97, lam=.95):
    adv = np.zeros_like(values)
    carry = next_value = 0.
    for i in reversed(range(len(rewards))):
        continuation = 1. - float(terminal[i])
        delta = rewards[i] + gamma * continuation * next_value - values[i]
        carry = delta + gamma * lam * continuation * carry
        adv[i], next_value = carry, values[i]
    return adv, adv + values


def recorded_opening_origins(report, item, views):
    """Recover the coordinate transform from logged RGB pixels and measured FK."""
    from scipy.spatial.transform import Rotation
    from vial_learning.goal_image import opening_frame_xy_mm

    info = report["skills"]["place"]
    measured = [p.get("goal_origin_mm") for p in info["phases"] if p["name"] == "align"]
    if measured and all(p is not None for p in measured) and (views is None or "goal_origin_mm" in views):
        return measured + ([] if views is None else list(views["goal_origin_mm"]))
    first = info["phases"][0]
    evidence = json.loads(Path(report["scene"]).with_name("v4_scene_evidence.json").read_text())
    base = np.asarray(evidence["world_from_base"])
    K = np.asarray(evidence["geometry"]["d435"]["intrinsics_px"])
    hand_eye = np.asarray(report["wrist_camera"]["sdk_flange_from_color_optical"])
    plane = float(evidence["world_from_rack"][2][3])
    release = info["contact_interlock"]["release_height_m"]
    backend_pose = np.eye(4)
    backend_pose[:3, :3] = base[:3,:3] @ Rotation.from_euler("xyz", [np.pi, 0., -np.pi/2]).as_matrix()
    start = np.array(first["reached_base_xyz_mm"]) / 1000.
    start[:2] -= np.array(first["requested_mm"][:2]) / 1000.
    start[2] = first["requested_mm"][2] / 1000.
    backend_pose[:3, 3] = (base @ np.r_[start, 1.])[:3]
    main = opening_frame_xy_mm(first["target_px"], K, hand_eye, backend_pose, base, plane, release)
    origins = [first.get("goal_origin_mm", main)]
    if views is not None and "goal_origin_mm" in views:
        return origins + list(views["goal_origin_mm"])
    if views is None:
        return origins
    # Older native demonstrations saved the predicted RGB marker, its measured
    # displacement and the FK displacement for each extra view.
    cam = backend_pose @ hand_eye
    ray = cam[:3, :3] @ np.linalg.solve(K, [*first["projected_px"], 1.])
    nominal = cam[:3,3] + ray * ((plane - cam[2,3]) / ray[2])
    initial = item["state"][0]
    for state in views["state"]:
        pos = start.copy()
        pos[:2] -= (state[6:8] - initial[6:8]) / 250.
        pos[2] = .210 + state[8] * .045
        backend_pose[:3, 3] = (base @ np.r_[pos, 1.])[:3]
        cam = backend_pose @ hand_eye
        point = K @ (cam[:3,:3].T @ (nominal - cam[:3,3]))
        pixel = point[:2] / point[2] + state[4:6] * 36.
        origins.append(opening_frame_xy_mm(pixel, K, hand_eye, backend_pose, base, plane, release))
    return origins


def load_trials(roots, skill, mode, previous, action_frame="flange", *, environment="legacy-v1", binding=None):
    rows, trials = [], []
    if mode == "ppo":
        completed, software_failures = set(), {}
        for root in roots:
            for receipt in root.glob("*/report.json"):
                report = json.loads(receipt.read_text())
                if report["skill"] not in (skill, "both"):
                    continue
                key = (report["seed"], report["source"], report["destination"], skill)
                error = report.get("error", "")
                invalid_camera = "RTX camera returned an invalid frame" in error
                if invalid_camera or (error and not error.startswith(("MotionError:", "StationError:", "PredictedContact:", "Obstructed:"))):
                    software_failures[key] = str(receipt)
                else:
                    completed.add(key)
        missed = set(software_failures) - completed
        if missed:
            raise RuntimeError(f"Recover these simulator jobs before using the batch: {[software_failures[k] for k in missed]}")
    files = sorted({f.resolve() for root in roots for f in root.glob(f"*/{skill}/transitions.npz")})
    for f in files:
        report = json.loads((f.parents[1] / "report.json").read_text())
        check_receipt(report, environment, binding)
        if mode == "bc" and (report["mode"] != "expert" or not report["skills"][skill]["success"]):
            continue
        with np.load(f, allow_pickle=False) as data:
            item = {k: data[k] for k in data.files}
        native_count = len(item["phase"])
        if mode == "bc":
            item = {k: item[k] for k in ("image", "state", "action", "phase")}
            if report.get("atomic_servo"):
                from vial_learning.goal_image import atomic_setup_features
                if not np.array_equal(item["phase"], [0, 0, 1, 2, 3]) or f.with_name("alignment_views.npz").exists():
                    raise ValueError(f"Atomic demonstration contains a missing or unexecuted waypoint: {f}")
                setup = np.broadcast_to(atomic_setup_features(report, skill), (native_count, 4))
                item["state"] = np.concatenate((item["state"], setup), axis=1)
            views = f.with_name("alignment_views.npz")
            extra = None
            if views.exists():
                with np.load(views, allow_pickle=False) as saved:
                    extra = {k: saved[k] for k in saved.files}
                item = {k: np.concatenate((item[k], extra[k])) for k in item}
            if skill == "place":
                # Use the same operator-registered insertion plane as the V4
                # controller. Absolute SDK commands stay in the episode trace.
                fallback = .188 if report["destination"] == "H2" else .193
                release = report["skills"][skill].get("contact_interlock", {}).get("release_height_m", fallback)
                item["action"][:, 2] -= 1000. * release
                if action_frame == "opening":
                    origins = recorded_opening_origins(report, item, extra)
                    item["action"][item["phase"] == 0, :2] -= np.asarray(origins)
        if mode == "ppo":
            if report["mode"] != "sample" or not np.all(item.pop("actor_sha256") == previous):
                raise ValueError(f"Off-policy or mixed-checkpoint batch: {f}")
            if not item["terminal"][-1]:
                raise ValueError(f"Unfinished episode: {f}")
            item["adv"], item["returns"] = gae(item["reward"], item["value"], item["terminal"])
        rows.append(item)
        trials.append({"trial": str(f.parents[1]), "seed": report["seed"], "steps": native_count, "training_rows": len(item["phase"]),
                       "success": report["skills"][skill]["success"]})
    if not rows:
        raise ValueError(f"No usable {skill} episodes under {roots}")
    arrays = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
    return arrays, trials


def train(args):
    torch.set_num_threads(2)
    # Native policy inference uses CPU FP32. TF32 convolution can shift a
    # four-step joint log likelihood enough to bias a narrow PPO clip.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    env_id = environment_id(args)
    binding = scene_binding(args)
    for path in [args.output, *args.data, args.checkpoint]:
        if path:
            artifact_path(path, env_id)
    prev = file_hash(args.checkpoint) if args.checkpoint else None
    arrays, trials = load_trials(args.data, args.skill, args.mode, prev, args.action_frame,
                                environment=env_id, binding=binding)
    data = {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}
    image, state, action, phase = (data[k] for k in ("image", "state", "action", "phase"))
    model = read_policy(args.checkpoint, args.skill, device, env_id, binding) if prev else FlowPolicy(state.shape[1]).to(device)
    history = []
    if args.mode == "bc":
        for p in range(4):
            subset = action[phase == p]
            if not len(subset):
                raise ValueError("Successful demonstrations must cover all four skill phases.")
            model.center[p] = subset.mean(0)
            model.scale[p] = subset.std(0, unbiased=False).clamp_min(action.new_tensor([.35, .35, .35, .12]))
        optim = torch.optim.AdamW(list(model.encoder.parameters()) + list(model.endpoint.parameters()), lr=.0008)
        for i in range(args.steps):
            idx = torch.randint(len(action), (min(64, len(action) * 2),), device=device)
            loss = model.bc_loss(image[idx], state[idx], action[idx], phase[idx])
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
            if not i % 50 or i + 1 == args.steps:
                history.append({"update": i + 1, "flow_loss": loss.item()})
    else:
        old = data["old_logp"].float()
        with torch.no_grad():
            error = (model.path_logp(image, state, data["path"]) - old).abs().max().item()
        if error > .002:
            raise ValueError(f"Stored rollout likelihood mismatch: {error}")
        history.append({"initial_max_absolute_joint_logp_discrepancy": error})
        returns = data["returns"].float()
        adv = data["adv"].float()
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        value_opt = torch.optim.Adam(list(model.critic.parameters()) + list(model.value_head.parameters()), lr=.001)
        policy_params = list(model.encoder.parameters()) + list(model.endpoint.parameters()) + list(model.noise.parameters())
        policy_opt = torch.optim.Adam(policy_params, lr=.00006)
        for i in range(12 + args.steps):
            value_loss = .5 * (model.value(image, state) - returns).square().mean()
            value_opt.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.critic.parameters()) + list(model.value_head.parameters()), 1.)
            value_opt.step()
            if i < 12:
                continue
            log_ratio = model.path_logp(image, state, data["path"]) - old
            ratio = log_ratio.exp()
            objective = torch.minimum(ratio * adv, ratio.clamp(.95, 1.05) * adv)
            loss = -objective.mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite joint-path PPO loss.")
            policy_opt.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(policy_params, 1.)
            policy_opt.step()
            history.append({"update": i-11, "policy_loss": loss.item(), "value_loss": value_loss.item(),
                            "grad_norm": norm.item(), "mean_ratio": ratio.mean().item(),
                            "clip_fraction": ((ratio - 1.).abs() > .05).float().mean().item()})
    args.output.mkdir(parents=True, exist_ok=False)
    weights = args.output / "policy.pt"
    frame = model.action_frame if prev else args.action_frame
    next_entry_std = getattr(args, "next_pick_entry_std_mm", None)
    if next_entry_std is None:
        next_entry_std = model.pick_entry_std_mm
    torch.save({"station_environment": env_id, "scene_binding": binding, "format":"v4-lk-reinflow-1", "skill":args.skill, "action_frame":frame,
                "state_size":state.shape[1], "model":model.state_dict(), "pick_entry_std_mm":next_entry_std}, weights)
    summary = {"station_environment": env_id, "scene_binding": binding, "skill": args.skill, "mode": args.mode, "device": str(device), "previous_sha256": prev,
               "checkpoint_sha256": file_hash(weights), "seed":args.seed, "updates":args.steps, "trials":trials,
               "training_rows":len(action), "transitions":sum(t["steps"] for t in trials), "action_frame":frame,
               "history":history, "behavior_pick_entry_std_mm": model.pick_entry_std_mm,
               "next_pick_entry_std_mm": next_entry_std}
    (args.output / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{args.skill} {args.mode}: {len(trials)} trials, {summary['transitions']} native decisions, "
          f"{len(action)} training rows, {weights}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skill", choices=["pick","place"], required=True)
    p.add_argument("--mode", choices=["bc","ppo"], required=True)
    p.add_argument("--data", nargs="+", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--action-frame", choices=("flange", "opening"), default="flange")
    p.add_argument("--next-pick-entry-std-mm", type=float,
                   help="Extra aperture exploration per flow step on the next pickup rollout (mm).")
    p.add_argument("--steps", type=int, required=True)
    scene_options(p)
    args = p.parse_args()
    if args.station_version or args.scene or args.layout:
        from simulation.config import SCENE
        resolve_scene(args, SCENE)
    if (args.mode == "ppo") != bool(args.checkpoint) or args.steps < 1:
        p.error("PPO requires the behavior checkpoint. Updates must be positive.")
    if args.action_frame == "opening" and args.skill != "place":
        p.error("Only placement has a registered opening frame.")
    if args.next_pick_entry_std_mm is not None and (
            args.skill != "pick" or not np.isfinite(args.next_pick_entry_std_mm) or args.next_pick_entry_std_mm < 0.):
        p.error("Next-rollout aperture exploration requires pickup and a finite nonnegative value.")
    train(args)


if __name__ == "__main__":
    main()
