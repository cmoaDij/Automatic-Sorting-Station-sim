"""Train and evaluate a marked-vial pickup policy on its own native rollouts."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

import networkx as nx
import numpy as np
import torch

from campaign import HERE, ROOT, digest, dump_new
from goal_pick_policy import ColorGraspPolicy, FreeColorGraspPolicy, FreeGraspPolicy, GraspPolicy, load_policy


SCENE = ROOT / "outputs/automatic_sorting_station/bench_v2_development/white_table_vial_station/automatic_sorting_station.usda"
ROWS = "ABCDEFGHJK"


def freeze_sources():
    station = HERE.parent
    sources = list(station.glob("*.py")) + list(HERE.glob("*.py"))
    sources += list((station / "simulation").glob("*.py")) + list((station / "perception").glob("*.py"))
    return {str(path.relative_to(station)): digest(path) for path in sorted(sources)}


def freeze(run, checkpoint, *, paired_seed=None):
    frozen, public = run / "frozen.json", run / "weights" / "actor.ts"
    with (run / ".freeze.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if frozen.exists():
            raise FileExistsError(frozen)
        model = load_policy(checkpoint).eval()
        image = torch.zeros(1, 60, 160 if model.image_only else 80, 3, dtype=torch.uint8)
        state = torch.zeros(1, model.public_dim)
        inputs = (image,) if model.image_only else (image, state)
        exported = torch.jit.freeze(torch.jit.trace(model, inputs))
        with tempfile.TemporaryDirectory(dir=run) as staging:
            stage = Path(staging)
            contract = json.loads((run / "contract.json").read_text())
            torch.jit.save(exported, str(stage / "actor.ts"), _extra_files={
                "observation.txt": contract.get("observation", "projected"), "attitude.txt": contract.get("attitude", "upright"),
                "actor_inputs.txt": contract.get("actor_inputs", "image-and-robot")})
            with torch.no_grad():
                delivered = torch.jit.load(str(stage / "actor.ts"))
                torch.testing.assert_close(delivered(*inputs), model.action(image, state, True)[0])
            dump_new(stage / "frozen.json", dict(path=str(checkpoint.resolve()), sha256=digest(checkpoint),
                actor_sha256=digest(stage / "actor.ts"), code=freeze_sources(),
                evaluation_seed=paired_seed if paired_seed is not None else 70000000 + secrets.randbelow(10000000),
                contract=digest(run / "contract.json")))
            if public.exists():
                # A previous interrupted export has no freeze record. Preserve it.
                archived = public.with_name(f"unsealed-{digest(public)}.ts")
                if not archived.exists():
                    os.link(public, archived)
            os.replace(stage / "actor.ts", public)
            os.link(stage / "frozen.json", frozen)


def pairs(scene):
    evidence = json.loads(scene.with_name("v4_scene_evidence.json").read_text())
    grid = evidence["observation"]["occupancy"]["Rack_A"]
    points = [(i, j) for i, row in enumerate(grid) for j, value in enumerate(row) if value == "1"]
    graph = nx.Graph()
    for n, p in enumerate(points):
        for q in points[n+1:]:
            graph.add_edge(p, q, weight=sum((a - b) ** 2 for a, b in zip(p, q)))
    matching = nx.min_weight_matching(graph)
    if len(matching) * 2 != len(points):
        raise ValueError("Every occupied cell must have a paired instruction.")
    return sorted(sorted(ROWS[i] + str(j + 1) for i, j in edge) for edge in matching)


def exploration_settings(run, round_number):
    registration = run / "comparison.json"
    if registration.is_file():
        path = Path(json.loads(registration.read_text())["study"]) / "exploration.json"
        if path.is_file():
            settings = json.loads(path.read_text())
            if round_number >= settings["first_round"]:
                scale = float(settings["fine_noise_scale"])
                if not 0. < scale <= 1.:
                    raise ValueError("The precision exploration scale must be positive and at most one.")
                return scale, digest(path)
    return 1., None


def write_schedule(args, contract):
    pool = contract["pairs"]
    color = contract.get("observation") == "lk-circle-rgb"
    if args.mode == "eval":
        order = list(range(len(pool))) * 2
        offset = json.loads((args.run / "frozen.json").read_text())["evaluation_seed"]
    elif args.mode == "dev":
        if args.full_rack:
            order = list(range(len(pool)))
            offset = 63000000 if color else 61000000
        else:
            order = np.random.default_rng(28714 if color else 19182).permutation(len(pool))[:args.count].tolist()
            offset = 62000000 if color else 60000000
    else:
        order = []
        rng = np.random.default_rng((23791 if color else 9127) + args.round)
        while len(order) < args.count:
            order.extend(rng.permutation(len(pool)).tolist())
        order = order[:args.count]
        if args.curriculum and not (args.run / "comparison.json").is_file():
            previous = [f for f in sorted(args.run.glob("train_*/summary.json"))
                        if int(f.parent.name.split("_")[1]) < args.round]
            successful = {tuple(c["pair"]) for f in previous
                          for c in json.loads(f.read_text())["cases"] if c["success"]}
            indices = [i for i, pair in enumerate(pool) if tuple(pair) in successful]
            if indices:
                # Practice the physical lift while retaining full-rack training starts.
                size = len(order) // 2
                order[:size] = rng.choice(indices, size=size, replace=True).tolist()
        offset = (8000000 if color else 1000000) + args.round * 10000
    cases = []
    fine_scale, setting = exploration_settings(args.run, args.round) if args.mode == "sample" else (1., None)
    for i, index in enumerate(order):
        pair = pool[index]
        for j, slot in enumerate(pair):
            cases.append(dict(skill="pick", pair=pair, source=slot, destination="H2",
                              seed=offset + 2*i+j, scene_seed=offset + 2*i))
            if setting:
                # Pair order was shuffled independently of the outcome. Repeat
                # the same scale for both target swaps and both policy variants.
                cases[-1]["noise_scale"] = fine_scale if i % 2 == 0 else 1.
    return cases


def summarize(group, cases):
    outcomes = []
    starts = {}
    for c in cases:
        data = json.loads((group / f"pick_{c['seed']}" / "report.json").read_text())
        pick = data.get("pick", {})
        if "shared_start" in data:
            starts.setdefault(c["scene_seed"], []).append(np.asarray(data["shared_start"]["flange"]))
        outcomes.append(dict(source=c["source"], pair=c["pair"], seed=c["seed"], scene_seed=c["scene_seed"],
                             started=bool(pick.get("decisions")), lift_mm=pick.get("lift_mm"),
                             other_drift_mm=pick.get("other_drift_mm"),
                             success=data.get("task_success", False), wrong=bool(pick.get("wrong_tube")),
                             reason=pick.get("error", data.get("error")), decisions=len(pick.get("decisions", []))))
        if data.get("observation") in ("lk-circle", "lk-circle-rgb"):
            outcomes[-1].update(failure_kind=pick.get("failure_kind"), camera_frames=pick.get("camera_frames", 0),
                                prompt_count=pick.get("prompt_count", 0), flow_updates=pick.get("lk_updates", 0),
                                reacquisitions=pick.get("reacquisitions", 0), tracking_stops=pick.get("tracking_stops", 0))
    paired_delta = [np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000.
                    for positions in starts.values() if len(positions) == 2 for a, b in [positions]]
    return dict(scheduled=len(cases), started=sum(x["started"] for x in outcomes),
                success=sum(x["success"] for x in outcomes), wrong=sum(x["wrong"] for x in outcomes),
                decisions=sum(x["decisions"] for x in outcomes), paired_starts_measured=len(paired_delta),
                largest_paired_start_difference_mm=max(paired_delta, default=None), cases=outcomes)


def collect(args, contract, checkpoint):
    name = {"sample": "train", "dev": "dev", "eval": "sealed"}[args.mode]
    if name == "dev" and args.full_rack:
        name = "verification" if args.verify_open else "coverage"
    group = args.run / (f"{name}_{args.round:03d}" if name != "sealed" else name)
    cases = write_schedule(args, contract)
    jobs = group.with_suffix(".json")
    if jobs.exists():
        if json.loads(jobs.read_text()) != cases:
            raise ValueError(f"Case schedule differs at {jobs}")
    else:
        dump_new(jobs, cases)
    command = [sys.executable, str(HERE / "atomic_cases.py"), "--run", str(args.run), "--group", group.name,
               "--schedule", str(jobs), "--mode", "sample" if name == "train" else "eval",
               "--goal-pick", "--horizon", str(contract["horizon"]), "--single-cuda", "--cases-per-process", "4",
               "--workers-per-gpu", str(args.workers_per_gpu), "--scene", contract["scene"],
               "--pick-checkpoint", str(checkpoint), "--gpus", *map(str, args.gpus)]
    if contract.get("observation") in ("lk-circle", "lk-circle-rgb"):
        command.append("--lk-circle")
    if contract.get("observation") == "lk-circle-rgb":
        command.append("--rgb-only")
    if contract.get("actor_inputs") == "image":
        command.append("--image-actor")
    if contract.get("attitude") == "free":
        command.append("--free-attitude")
    study_record = args.run / "comparison.json"
    if study_record.exists() and args.mode != "eval" and not (group / "schedule.json").exists():
        study = Path(json.loads(study_record.read_text())["study"])
        arms = json.loads((study / "design.json").read_text())["arms"]
        peer = arms["upright" if contract.get("attitude", "upright") == "free" else "free"]
        peer_group = study.parent / peer / group.name
        snapshot = peer_group / "source/tasks" / HERE.parent.name
        if snapshot.is_dir():
            if json.loads((peer_group / "schedule.json").read_text())["cases"] != cases:
                raise ValueError("The other arm has different starts for this group.")
            command.extend(("--station-source", str(snapshot)))
    subprocess.run(command, check=True)
    result = summarize(group, cases)
    if not (group / "summary.json").exists():
        dump_new(group / "summary.json", result)
    print({k: v for k, v in result.items() if k != "cases"}, flush=True)


def fit_local_logits(model, data, advantage, settings):
    """Update one set of local categorical coefficients using sampled on-policy advantages."""
    state = data["state"]
    gap = .013 * state[:, 3]
    selected = (state[:, 4] >= .12) & (gap >= .004) & (gap <= .009)
    columns = [(-1, 1.)]
    coefficient = torch.ones_like(gap)
    if model.image_only:
        with torch.no_grad():
            visual = model.color_features(data["image"])[1]
        if settings.get("visible_approach"):
            # History times visible rim, minus history times near-tip rim.
            # This isolates a visible goal still away from the contact region.
            columns = [(1, 1.), (3, -1.)]
            coefficient = visual[:, 1] - visual[:, 3]
            selected = coefficient >= .5
        elif settings.get("visible_engagement"):
            # The mouth may remain visible even when both jaws are in contact.
            # Use the optical near-tip feature and its occluded counterpart.
            columns = [(2, 1.), (4, 1.)]
            coefficient = visual[:, 2] + visual[:, 4]
            selected = coefficient >= .5
        else:
            coefficient = visual[:, -1]
            selected &= coefficient >= .999
    count = int(selected.sum())
    result = dict(observations=count, steps=0, incremental_categorical_kl=0.)
    if count < 2:
        return result
    state, image, act = state[selected], data["image"][selected], data["action"][selected]
    coefficient = coefficient[selected, None]
    adv = advantage[selected]
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    Categorical = torch.distributions.Categorical
    with torch.no_grad():
        _, height, width = model.outputs(image, state)
        hz, gw = Categorical(logits=height), Categorical(logits=width)
        z, w = act[:, 2].long(), act[:, 3].long()
        noise = data["noise_scale"][selected, None] if "noise_scale" in data else 1.
        current, _ = model.replay(image, state, act, noise)
        other = current - hz.log_prob(z) - gw.log_prob(w)
    old = data["logp"][selected].float()
    offset = torch.nn.Parameter(torch.zeros(height.shape[1] + width.shape[1], device=state.device))
    opt = torch.optim.Adam([offset], lr=settings["lr"])

    def distributions():
        dz, dw = offset.split([height.shape[1], width.shape[1]])
        return Categorical(logits=height + coefficient * dz), Categorical(logits=width + coefficient * dw)

    for _ in range(settings["epochs"]):
        new_z, new_w = distributions()
        ratio = (other + new_z.log_prob(z) + new_w.log_prob(w) - old).exp()
        loss = -torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
        opt.zero_grad()
        loss.backward()
        previous = offset.detach().clone()
        opt.step()
        with torch.no_grad():
            nz, nw = distributions()
            kl = (torch.distributions.kl_divergence(hz, nz) + torch.distributions.kl_divergence(gw, nw)).mean()
            if kl.item() > settings["kl"]:
                offset.copy_(previous)
                break
            result.update(steps=result["steps"] + 1, incremental_categorical_kl=kl.item())
    with torch.no_grad():
        for column, sign in columns:
            model.local_logits.weight[:, column].add_(offset, alpha=sign)
    return result


def fit(args, checkpoint):
    group = args.run / f"train_{args.round:03d}"
    schedule = json.loads((group / "schedule.json").read_text())
    if schedule["mode"] != "sample" or schedule["weights"]["pick"]["sha256"] != digest(checkpoint):
        raise ValueError("Rollouts must come from the current actor.")
    summary = summarize(group, schedule["cases"])
    _, exploration_sha = exploration_settings(args.run, args.round)
    scheduled_scales = {case["seed"]: case.get("noise_scale", 1.) for case in schedule["cases"]}
    buffers = []
    revision = None
    study = args.run / "comparison.json"
    if study.exists():
        update = Path(json.loads(study.read_text())["study"]) / "grip_reward.json"
        if update.is_file():
            settings = json.loads(update.read_text())
            if args.round >= settings["first_round"]:
                revision = settings
    events = dict(first_grip=0, release=0, new_loaded_lift=0)
    for case in summary["cases"]:
        if not case["started"]:
            continue
        directory = group / f"pick_{case['seed']}"
        with np.load(directory / "rollout.npz") as archive:
            row = dict(archive)
        if exploration_sha and ("noise_scale" not in row or
                not np.allclose(row["noise_scale"], scheduled_scales[case["seed"]], rtol=1e-6, atol=0.)):
            raise ValueError(f"Recorded sampling noise differs from the scheduled scale at {directory}.")
        if row["terminal"][:-1].any() or not row["terminal"][-1]:
            raise ValueError("Incomplete native trajectory.")
        r, v = row["reward"], row["value"]
        if revision:
            # Every event is measured after the sampled action by the native judge.
            # Award progress once and charge a loaded release even on a motion stop.
            decisions = json.loads((directory / "report.json").read_text())["pick"]["decisions"]
            gripped, best = False, 0.
            for t, step in enumerate(decisions):
                held = step.get("held", False)
                if held and not gripped:
                    r[t] += revision["first_grip"]
                    events["first_grip"] += 1
                    gripped = True
                if row["judge"][t, 4] and not held:
                    r[t] -= revision["release"]
                    events["release"] += 1
                height = np.clip(step.get("lift_mm", 0.) / 47., 0., 1.) if held else 0.
                if height > best:
                    r[t] += revision["new_loaded_lift"] * (height - best)
                    events["new_loaded_lift"] += 1
                    best = height
        advantage = np.empty_like(r)
        tail = 0.
        for t in reversed(range(len(r))):
            nv = v[t+1] if t+1 < len(v) else 0.
            tail = r[t] + .98 * nv - v[t] + .98 * .95 * tail
            advantage[t] = tail
        row.update(advantage=advantage, returns=advantage + v)
        buffers.append(row)
    if not buffers:
        raise ValueError("No policy decisions were collected.")
    device = args.device
    data = {k: torch.as_tensor(np.concatenate([b[k] for b in buffers]), device=device) for k in buffers[0]}
    model = load_policy(checkpoint, device)
    state, judge, image = data["state"], data["judge"], data["image"]
    old = data["logp"].float()
    adv = data["advantage"].float()
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
    targets = data["returns"].float()
    noise = data["noise_scale"][:, None] if "noise_scale" in data else 1.
    with torch.no_grad():
        initial, _ = model.replay(image, state, data["action"], noise)
        if not torch.allclose(initial, old, atol=3e-4, rtol=1e-5):
            raise ValueError("Behavior log probabilities do not replay.")
    rates = [(model.actor, .0025), (model.vision, .0003), (model.height, .012),
             (model.gap, .012), (model.local_logits, .075), (model.xy, .00012), (model.critic, .006)]
    if isinstance(model, FreeGraspPolicy):
        rates.extend([(model.rotation, .00065), (model.rotation_value, .006)])
        if hasattr(model, "orientation_input"):
            rates.append((model.orientation_input, .0025))
    scalars = [model.log_std]
    if isinstance(model, FreeGraspPolicy):
        scalars.append(model.log_angular_std)
    opt = torch.optim.Adam([{"params": layer.parameters(), "lr": lr} for layer, lr in rates]
                           + [{"params": scalars, "lr": .0005}])
    for epoch in range(12):
        logp, entropy = model.replay(image, state, data["action"], noise)
        delta = logp - old
        ratio = delta.exp()
        kl = (ratio - 1. - delta).mean()
        if kl.item() > .036:
            break
        surrogate = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv)
        value_loss = (model.value(state, judge) - targets).square().mean()
        loss = -surrogate.mean() - .012 * entropy.mean() + .5 * value_loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    contact = approach = None
    if study.exists():
        study_dir = Path(json.loads(study.read_text())["study"])
        path = study_dir / "contact_update.json"
        optical = study_dir / "optical_contact_update.json"
        if model.image_only and optical.is_file() and args.round >= json.loads(optical.read_text())["first_round"]:
            path = optical
        if path.is_file():
            settings = json.loads(path.read_text())
            if args.round >= settings["first_round"]:
                contact = fit_local_logits(model, data, adv, settings)
                contact["sha256"] = digest(path)
        approach_path = study_dir / "optical_approach_update.json"
        if model.image_only and approach_path.is_file():
            settings = json.loads(approach_path.read_text())
            if args.round >= settings["first_round"]:
                approach = fit_local_logits(model, data, adv, settings)
                approach["sha256"] = digest(approach_path)
    out = args.run / "weights" / f"ppo_{args.round:03d}.pt"
    with out.open("xb") as stream:
        torch.save({"format": model.checkpoint_format, "model": model.state_dict()}, stream)
    info = dict(parent=digest(checkpoint), checkpoint=digest(out),
        buffer=group.name, episodes=len(buffers),
        decisions=len(old), epochs=epoch+1, approximate_kl=kl.item(),
        mean_return=float(np.mean([b["reward"].sum() for b in buffers])), device=device,
        trainer_sha256=digest(Path(__file__)))
    if revision:
        info.update(grip_reward=revision, grip_events=events, grip_reward_sha256=digest(update))
    if contact:
        info["contact_update"] = contact
    if approach:
        info["approach_update"] = approach
    if exploration_sha:
        info["exploration_sha256"] = exploration_sha
        info["noise_scale_decisions"] = {f"{float(scale):.3g}": int((noise == scale).sum()) for scale in noise.unique()}
    dump_new(out.with_suffix(".json"), info)
    print(out, "episodes", len(buffers), "decisions", len(old), "KL", kl.item(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("init", "sample", "fit", "dev", "freeze", "eval"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--count", type=int, default=16, help="Number of paired starts.")
    parser.add_argument("--curriculum", action="store_true", help="Mix previously successful training pairs with full-rack starts.")
    parser.add_argument("--full-rack", action="store_true", help="Test both instructions in every pair on open development seeds.")
    parser.add_argument("--verify-open", action="store_true", help="Preserve a prior open coverage panel when checking a revised observer.")
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--workers-per-gpu", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--observation", choices=("lk-circle-rgb", "lk-circle", "projected"), default="lk-circle-rgb",
                        help="Observation interface for a new run. Existing runs use their contract.")
    parser.add_argument("--init-seed", type=int, help="Independent random initialization for a new run.")
    parser.add_argument("--actor-inputs", choices=("image", "image-and-robot"),
                        help="New RGB runs default to one marked color-history input for the actor.")
    parser.add_argument("--attitude", choices=("upright", "free"), default="upright",
                        help="For a new circle run, fix the shaft axis or learn all three incremental rotations.")
    args = parser.parse_args()
    if args.round < 1 or args.count < 1:
        parser.error("Use a positive round and number of pairs.")
    if args.full_rack and args.mode != "dev":
        parser.error("The full-rack diagnostic uses open development starts.")
    if args.verify_open and not (args.mode == "dev" and args.full_rack):
        parser.error("A revised observer can be verified on open full-rack development only.")
    args.run = args.run.resolve()
    if args.mode == "init":
        args.run.mkdir(parents=True, exist_ok=False)
        (args.run / "weights").mkdir()
        seed = args.init_seed if args.init_seed is not None else {"lk-circle-rgb":704217, "lk-circle":601217, "projected":39711}[args.observation]
        torch.manual_seed(seed)
        inputs = args.actor_inputs or ("image" if args.observation == "lk-circle-rgb" else "image-and-robot")
        if inputs == "image" and args.observation != "lk-circle-rgb":
            parser.error("The color-history actor requires the RGB-only observer.")
        if inputs == "image":
            model = FreeColorGraspPolicy() if args.attitude == "free" else ColorGraspPolicy()
        else:
            model = FreeGraspPolicy() if args.attitude == "free" else GraspPolicy()
        torch.save({"format": model.checkpoint_format, "model": model.state_dict()}, args.run / "weights/initial.pt")
        dump_new(args.run / "contract.json", dict(observation=args.observation, attitude=args.attitude, actor_inputs=inputs, initialization_seed=seed,
            initialization="random", initial_sha256=digest(args.run / "weights/initial.pt"), scene=str(args.scene.resolve()), scene_sha256=digest(args.scene),
            calibration_sha256=digest(args.scene.with_name("v4_scene_evidence.json")), pairs=pairs(args.scene), horizon=8,
            objective="Near-perfect correct instructed-vial pickup in native simulation across all occupied slots.",
            io=("One optical address prompt, 30 Hz RGB LK, color rim and color shaft silhouette. No depth stream."
                if args.observation == "lk-circle-rgb" else "One optical address prompt, 30 Hz raw wrist LK and inner-rim circle, measured lateral offset, encoders and unfiltered bilateral force."
                if args.observation == "lk-circle" else "Marked wrist RGB, registered rack grid, calibrated tool, encoders and unfiltered bilateral force."),
            learning="Random initialization. On-policy PPO with privileged critic and physical reward. No expert, replay of demonstrations, or teacher interventions.",
            validation="Paired target swaps from identical nominal starts and appearance. Development for selection. Freeze once before two fresh paired sweeps over all occupied cells. Count all initialization errors and motion failures.",
            success=("Native grip, target lift >=47 mm, other vial displacement <=0.6 mm, RGB shaft check, station collision and slip guards."
                     if args.observation == "lk-circle-rgb" else "Native grip, target lift >=47 mm, other vial displacement <=0.6 mm, wrist depth check, station collision and slip guards."),
            real="No physical operations. Real-robot testing pending."))
        return
    contract = json.loads((args.run / "contract.json").read_text())
    if contract.get("observation") in ("lk-circle", "lk-circle-rgb") and digest(args.run / "weights/initial.pt") != contract["initial_sha256"]:
        raise ValueError("The original random checkpoint for this circle run changed.")
    if contract.get("observation") in ("lk-circle", "lk-circle-rgb") and args.checkpoint is not None:
        raise ValueError("Circle training uses only this run's random initialization and its on-policy descendants.")
    if digest(Path(contract["scene"])) != contract["scene_sha256"] or digest(
            Path(contract["scene"]).with_name("v4_scene_evidence.json")) != contract["calibration_sha256"]:
        raise ValueError("Station scene or calibration changed.")
    checkpoint = args.checkpoint
    if checkpoint is None:
        n = args.round - 1 if args.mode in ("sample", "fit") else args.round
        checkpoint = args.run / "weights" / (f"ppo_{n:03d}.pt" if n else "initial.pt")
    frozen = args.run / "frozen.json"
    if args.mode in ("fit", "sample") and frozen.exists():
        raise ValueError("Start a derivative run to train after freezing this policy.")
    if args.mode == "freeze":
        if (args.run / "comparison.json").exists():
            raise ValueError("Freeze the two attitude comparison arms together before final testing.")
        freeze(args.run, checkpoint)
    elif args.mode == "fit":
        fit(args, checkpoint)
    else:
        if args.mode == "eval":
            pin = json.loads(frozen.read_text())
            checkpoint = Path(pin["path"])
            if (digest(checkpoint) != pin["sha256"] or digest(args.run / "contract.json") != pin["contract"]
                    or freeze_sources() != pin["code"] or digest(args.run / "weights/actor.ts") != pin["actor_sha256"]):
                raise ValueError("Frozen policy or contract changed.")
            checkpoint = args.run / "weights/actor.ts"
        collect(args, contract, checkpoint)


if __name__ == "__main__":
    main()
