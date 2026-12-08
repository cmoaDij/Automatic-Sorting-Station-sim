"""Continue a conservative offline Q policy with native green-box Double DQN rollouts."""

import argparse
import fcntl
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from native_residual import NativeCase, native_result, native_run
from simulation.results import simulation_source_hashes
from train_vision_torque_residual import (
    BATCH_SIZE,
    OFFLINE_ALGORITHM,
    TARGET_INTERVAL,
    episode,
    export_policy,
    observed_state,
    optimize_batch,
    q_network,
    q_optimizer,
    read_rows,
    receipt,
    tensors,
)
from training_device import resolve_training_device, training_device_details
from vision_torque_residual import (
    MAX_AGE_S,
    REWARD_SETTINGS,
    TERMINAL_OUTCOMES,
    VisionTorquePolicy,
)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, document):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def episode_stages(receipts):
    stages = set()
    for item in receipts:
        report = Path(item["run"]) / "report.json"
        if report.is_file():
            stage = read_json(report).get("source_sha256")
            if stage:
                stages.add(stage)
    return stages


def load_offline(directory):
    path = directory / "policy.json"
    manifest = read_json(directory / "training.json")
    if (manifest["algorithm"] != OFFLINE_ALGORITHM or manifest["checkpoint_sha256"] != receipt(path)
            or manifest.get("reward_settings", REWARD_SETTINGS) != REWARD_SETTINGS):
        raise ValueError("The offline policy, CQL training manifest and reward must match.")
    policy = VisionTorquePolicy.load(path)
    rows = []
    seen = {item["run"] for item in manifest["validation"]}
    digests = {item["sha256"] for item in manifest["validation"] if item["sha256"]}
    for saved in manifest["training"]:
        run = Path(saved["run"])
        transitions, current = episode(run)
        keys = ("sha256", "executed_actions_sha256", "outcome_sha256", "outcome", "transitions")
        if (any(current[key] != saved.get(key) for key in keys) or current["run"] in seen
                or (current["sha256"] and current["sha256"] in digests)
                or current["visual_pose_source"] != policy.visual_pose_source):
            raise ValueError(f"Offline replay differs from the training partition or receipt for {run}.")
        seen.add(current["run"])
        if current["sha256"]:
            digests.add(current["sha256"])
        rows.extend(transitions)
    if not rows:
        raise ValueError("The offline replay pool is empty.")
    train_scenes = episode_stages(manifest["training"])
    # Some older datasets split independent episodes on a shared stage.
    reserved_scenes = episode_stages(manifest["validation"]) - train_scenes
    return policy, rows, digests, (train_scenes, reserved_scenes)


class OnlineLearner:
    def __init__(self, policy, device, seed):
        self.device = device
        self.net, self.target = q_network(device), q_network(device)
        with torch.no_grad():
            for layer, (weight, bias) in zip(self.net[::2], policy.layers, strict=True):
                layer.weight.copy_(torch.from_numpy(weight.T))
                layer.bias.copy_(torch.from_numpy(bias))
        self.target.load_state_dict(self.net.state_dict())
        self.optimizer = q_optimizer(self.net, device)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.updates = 0

    def update(self, offline, online, steps, offline_count):
        losses = []
        for _ in range(steps):
            old = torch.randint(len(offline[0]), (offline_count,), device=self.device, generator=self.generator)
            new = torch.randint(len(online[0]), (BATCH_SIZE - offline_count,), device=self.device,
                                generator=self.generator)
            batch = (torch.cat((left[old], right[new])) for left, right in zip(offline, online, strict=True))
            losses.append(optimize_batch(self.net, self.target, self.optimizer, batch))
            self.updates += 1
            if self.updates % TARGET_INTERVAL == 0:
                self.target.load_state_dict(self.net.state_dict())
        return float(torch.stack(losses).mean())

    def save(self, path):
        torch.save({"net": self.net.state_dict(), "target": self.target.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "generator": self.generator.get_state(),
                    "updates": self.updates}, path)

    def restore(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state["net"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.generator.set_state(state["generator"])
        self.updates = state["updates"]


def scene_sources(scenes):
    return {str(scene): {"stage": receipt(scene), "calibration": receipt(scene.with_name("model_parameters.json"))}
            for scene in dict.fromkeys(scenes)}


def verify_behavior(run, policy, seed, epsilon, *, continue_on_slip=False):
    folder = run / "vision_torque"
    rng = np.random.default_rng(seed) if seed is not None else None
    previous_box, previous_time = None, None
    requests = {}
    for row in read_rows(folder / "samples.jsonl"):
        stamp = row["t_s"]
        dt = .05 if row["box"] != previous_box else stamp - previous_time
        state = observed_state(row)
        action = 0.
        if continue_on_slip or 0. < dt <= MAX_AGE_S:
            action = policy.action_mm(state, rng=rng, epsilon=epsilon, continue_on_slip=continue_on_slip)
        if action != row["requested_mm"]:
            raise ValueError(f"Recorded decision at {stamp} in {run} differs from the frozen DQN policy.")
        requests[stamp] = action
        previous_box, previous_time = row["box"], stamp
    for command in read_rows(folder / "executed_actions.jsonl"):
        if requests.get(command["observation_t_s"]) != command["requested_mm"]:
            raise ValueError(f"Executed request in {run} differs from its DQN decision.")


def collect(case, sources, record_frames, *, committed=False):
    marker = case.directory.with_suffix(".json")
    if marker.is_file():
        result = read_json(marker)
    elif committed:
        raise ValueError(f"Missing collection receipt for committed case {case.directory}.")
    else:
        directory = case.directory
        attempt = 0
        while directory.exists() or directory.with_suffix(".log").exists():
            # A child can finish writing its episode after the campaign process exits.
            if (directory / "report.json").is_file() and (directory / "vision_torque/outcome.json").is_file():
                try:
                    read_json(directory / "report.json")
                    result = native_result(replace(case, directory=directory), returncode=None)
                    if result["outcome"]["status"] != "runtime_error":
                        break
                except json.JSONDecodeError:
                    pass
            attempt += 1
            directory = case.directory.with_name(f"{case.directory.name}_retry_{attempt:02d}")
        else:
            result = native_run(replace(case, directory=directory), record_frames=record_frames)
    run = Path(result["run"])
    outcome_file = run / "vision_torque" / "outcome.json"
    report_path = run / "report.json"
    report = read_json(report_path) if report_path.is_file() else {}
    if not outcome_file.is_file() or not report:
        reason = report.get("error", "No completed transfer record")
        raise RuntimeError(f"Native rollout stopped: {reason}. Inspect {result['log']}.")
    outcome = read_json(outcome_file)
    if outcome["status"] == "runtime_error":
        raise RuntimeError(f"Native controller error in {run}: {outcome.get('reason')}.")
    if case.placement_plan and report.get("green_placement_plan", {}).get("sha256") != receipt(case.placement_plan):
        raise ValueError(f"The rail calibration used by {run} differs from the collection plan.")
    expected = None if case.policy is None else {
        "policy_sha256": receipt(case.policy), "sampling_seed": case.seed, "epsilon": case.dqn_epsilon or 0.,
    }
    if (outcome["status"] not in TERMINAL_OUTCOMES | {"not_started"} or outcome["box"] != "GreenBox"
            or outcome.get("dqn") != expected or "ppo" in outcome or outcome != result["outcome"]
            or report["source_sha256"] != sources[str(case.scene)]["stage"] or result["mode"] != case.mode
            or (outcome["status"] == "verified" and not report["ok"])):
        raise ValueError(f"Unexpected scene, behavior policy or outcome in {run}.")
    if case.policy is not None:
        policy = VisionTorquePolicy.load(case.policy)
        if policy.visual_pose_source != outcome["visual_pose_source"]:
            raise ValueError(f"The visual estimator in {run} differs from the frozen policy.")
        verify_behavior(run, policy, case.seed, expected["epsilon"], continue_on_slip=outcome.get("continue_on_slip", False))
    if not marker.is_file():
        write_json(marker, result)
    return result


def run_campaign(output, config):
    device = resolve_training_device(config["device"])
    placement_plan = Path(config["placement_plan"]) if config.get("placement_plan") else None
    if placement_plan and receipt(placement_plan) != config["placement_plan_sha256"]:
        raise ValueError("The campaign's supported-placement calibration changed.")
    offline_dir = Path(config["offline"])
    if receipt(offline_dir / "training.json") != config["offline_manifest_sha256"]:
        raise ValueError("The campaign's offline training manifest changed.")
    policy, rows, seen, (offline_stages, held_stages) = load_offline(offline_dir)
    train = [Path(path) for path in config["train_scenes"]]
    validation = [Path(path) for path in config["validation_scenes"]]
    sources = scene_sources(train + validation)
    reserved = {sources[str(scene)]["stage"] for scene in validation}
    train_stages = {sources[str(scene)]["stage"] for scene in train}
    if sources != config["sources"] or reserved & (offline_stages | train_stages) or held_stages & train_stages:
        raise ValueError("Scene inputs changed or a reserved development start occurs in training.")
    if (config["reward"] != REWARD_SETTINGS or config["batch_size"] != BATCH_SIZE
            or config["target_sync_updates"] != TARGET_INTERVAL):
        raise ValueError("The campaign reward, batch size or target update interval changed.")
    all_actions = config.get("all_actions", False)
    offline = tensors(rows, policy.mean, policy.scale, device, all_actions=all_actions)
    online = None
    replay = []
    parent = offline_dir / "policy.json"
    parent_digest = read_json(offline_dir / "training.json")["checkpoint_sha256"]
    learner = OnlineLearner(policy, device, config["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    rounds = []
    gpus = config["gpus"]
    history = config.get("prior_rounds", [])
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for number in range(config["rounds"]):
            if number < len(history):
                training_file = Path(history[number]["training"])
                if receipt(training_file) != history[number]["sha256"]:
                    raise ValueError(f"The parent round changed at {training_file}.")
                root = training_file.parent.parent
            else:
                root = output / f"round_{number:02d}"
                root.mkdir(exist_ok=True)
            snapshot = root / "update"
            committed = snapshot.is_dir()
            cases = [NativeCase(train[(number + i) % len(train)], gpu, root / f"worker_{i:02d}", parent,
                                config["seed"] + number * len(gpus) + i, "epsilon_greedy", config["epsilon"],
                                config.get("placement", "direct"), placement_plan)
                     for i, gpu in enumerate(gpus)]
            collect_training = partial(collect, sources=sources, record_frames=config["record_rgbd"], committed=committed)
            results = list(pool.map(collect_training, cases))
            fresh = []
            for result in results:
                if result["outcome"]["dqn"]["policy_sha256"] != parent_digest:
                    raise ValueError(f"The sampling checkpoint changed during collection in {root}.")
                transitions, item = episode(Path(result["run"]))
                if item["sha256"] and item["sha256"] in seen:
                    raise ValueError(f"Duplicate offline, online or validation episode in {result['run']}.")
                if item["sha256"]:
                    seen.add(item["sha256"])
                item["actions"] = {str(action): count for action, count in item["actions"].items()}
                replay.append(item)
                fresh.extend(transitions)
            if fresh:
                addition = tensors(fresh, policy.mean, policy.scale, device,
                                   all_actions=all_actions or any(result["outcome"].get("continue_on_slip") for result in results))
                online = addition if online is None else tuple(torch.cat(pair) for pair in zip(online, addition, strict=True))
            current = {
                "parent_policy_sha256": parent_digest, "offline_manifest_sha256": config["offline_manifest_sha256"],
                "online_replay": replay.copy(), "collection": results, "offline_transitions": len(offline[0]),
                "online_transitions": len(online[0]) if online is not None else 0, "fresh_transitions": len(fresh),
                "updates_before": learner.updates,
            }
            if committed:
                saved = read_json(snapshot / "training.json")
                if (any(saved[key] != value for key, value in current.items())
                        or saved["policy_sha256"] != receipt(snapshot / "policy.json")
                        or saved["learner_sha256"] != receipt(snapshot / "learner.pt")):
                    raise ValueError(f"The committed learner or replay changed in {snapshot}.")
                learner.restore(snapshot / "learner.pt")
                if learner.updates != saved["updates_after"]:
                    raise ValueError(f"Unexpected update counter in {snapshot}.")
            else:
                steps = config["updates"] if fresh else 0
                count = config["offline_batch_count"]
                loss = learner.update(offline, online, steps, count) if steps else None
                with TemporaryDirectory(dir=root) as temporary:
                    stage = Path(temporary)
                    export_policy(stage / "policy.json", learner.net, policy.mean, policy.scale, policy.visual_pose_source)
                    learner.save(stage / "learner.pt")
                    saved = dict(current, algorithm="Double DQN", cql_weight=0., updates_after=learner.updates,
                                 mean_td_loss=loss, offline_draws=steps * count, online_draws=steps * (BATCH_SIZE - count),
                                 policy_sha256=receipt(stage / "policy.json"), learner_sha256=receipt(stage / "learner.pt"),
                                 **training_device_details(device))
                    if device.type == "cuda":
                        saved["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device)
                    write_json(stage / "training.json", saved)
                    stage.rename(snapshot)
            parent = snapshot / "policy.json"
            parent_digest = saved["policy_sha256"]
            rounds.append({"training": str(snapshot / "training.json"), "policy": str(parent),
                           "fresh_transitions": len(fresh), "updates_after": learner.updates})
            print(f"Round {number + 1}: {len(fresh)} new transitions, {learner.updates} total online updates.", flush=True)
        evaluation = []
        collect_validation = partial(collect, sources=sources, record_frames=config["record_rgbd"],
                                     committed=(output / "campaign.json").is_file())
        modes = [("zero_residual", None), ("offline_greedy", offline_dir / "policy.json"), ("online_greedy", parent)]
        for i, scene in enumerate(validation):
            root = output / f"validation_{i:02d}"
            root.mkdir(exist_ok=True)
            for start in range(0, len(modes), len(gpus)):
                cases = [NativeCase(scene, gpu, root / mode, model, None, mode, placement=config.get("placement", "direct"),
                                    placement_plan=placement_plan)
                         for gpu, (mode, model) in zip(gpus, modes[start:start + len(gpus)])]
                evaluation.extend(pool.map(collect_validation, cases))
    summary = {"algorithm": "offline CQL-Double DQN to online Double DQN", "rounds": rounds,
               "updates": learner.updates, "offline_transitions": len(offline[0]),
               "online_transitions": len(online[0]) if online is not None else 0,
               "final_policy": str(parent), "final_policy_sha256": receipt(parent),
               "development_validation": evaluation, "real_validation": "pending"}
    summary_path = output / "campaign.json"
    if summary_path.exists():
        if read_json(summary_path) != summary:
            raise ValueError("The completed campaign differs from its saved result.")
    else:
        write_json(summary_path, summary)
    if not learner.updates:
        raise RuntimeError("All native outcomes were recorded, but no online transitions reached the learner.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("campaign", help="Start online training from an offline CQL training directory.")
    start.add_argument("--offline", type=Path, required=True, help="Directory with policy.json and training.json.")
    start.add_argument("--train-scene", type=Path, nargs="+", required=True)
    start.add_argument("--validation-scene", type=Path, nargs="+", default=[])
    start.add_argument("--gpus", type=int, nargs="+", required=True, help="One native rollout worker per render GPU.")
    start.add_argument("--device", default="cuda:0", help="PyTorch learner device.")
    start.add_argument("--rounds", type=int, default=3)
    start.add_argument("--updates", type=int, default=128, help="Online gradient updates per nonempty cohort.")
    start.add_argument("--epsilon", type=float, default=.2)
    start.add_argument("--offline-fraction", type=float, default=.5)
    start.add_argument("--seed", type=int, default=5100)
    start.add_argument("--record-rgbd", action="store_true")
    start.add_argument("--green-placement", choices=("staged", "direct"), default="staged",
                       help="Green-box procedure shared by training and development rollouts.")
    start.add_argument("--green-placement-plan", type=Path, help="A fixed rail calibration for all campaign rollouts.")
    resume = commands.add_parser("resume", help="Restore committed rounds and finish the original campaign.")
    extend = commands.add_parser("extend", help="Continue a completed campaign in a new directory.")
    extend.add_argument("--from", type=Path, required=True, dest="original", help="Completed online campaign.")
    extend.add_argument("--rounds", type=int, required=True, help="Number of additional online cohorts.")
    for command in (start, resume, extend):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    torch.set_num_threads(1)
    if args.command == "campaign":
        if args.green_placement_plan and args.green_placement != "staged":
            parser.error("--green-placement-plan requires --green-placement staged.")
        if (min(args.rounds, args.updates) < 1 or args.seed < 0 or not 0. <= args.epsilon <= 1.
                or not 0. < args.offline_fraction < 1. or not 0 < round(BATCH_SIZE * args.offline_fraction) < BATCH_SIZE
                or min(args.gpus) < 0 or len(set(args.gpus)) != len(args.gpus)):
            parser.error("Check round/update counts, seed, distinct GPUs, epsilon and the two replay proportions.")
        device = resolve_training_device(args.device)
        offline = args.offline.resolve(strict=True)
        train = [str(path.resolve(strict=True)) for path in args.train_scene]
        validation = [str(path.resolve(strict=True)) for path in args.validation_scene]
        config = {
            "schema": 1, "offline": str(offline), "offline_manifest_sha256": receipt(offline / "training.json"),
            "train_scenes": train, "validation_scenes": validation, "sources": scene_sources(map(Path, train + validation)),
            "gpus": args.gpus, "device": str(device), "seed": args.seed, "epsilon": args.epsilon, "rounds": args.rounds,
            "updates": args.updates, "batch_size": BATCH_SIZE, "offline_batch_count": round(BATCH_SIZE * args.offline_fraction),
            "target_sync_updates": TARGET_INTERVAL, "reward": REWARD_SETTINGS, "record_rgbd": args.record_rgbd,
            "placement": args.green_placement, "all_actions": True,
        }
        if args.green_placement_plan:
            plan = args.green_placement_plan.resolve(strict=True)
            config.update(placement_plan=str(plan), placement_plan_sha256=receipt(plan))
    elif args.command == "extend":
        if args.rounds < 1:
            parser.error("Supply a positive number of additional rounds.")
        original = args.original.resolve(strict=True)
        config = read_json(original / "protocol.json")
        finished = read_json(original / "campaign.json")
        if len(finished["rounds"]) != config["rounds"]:
            raise ValueError("Extending requires a completed campaign. Resume the pending rounds first.")
        config["prior_rounds"] = [{"training": r["training"], "sha256": receipt(Path(r["training"]))}
                                  for r in finished["rounds"]]
        config["rounds"] += args.rounds
        config["parent_campaign"] = str(original / "campaign.json")
    if args.command != "resume":
        config["code_sha256"] = {name: receipt(Path(__file__).with_name(name)) for name in (
            "train_vision_torque_residual.py", "train_online_dqn.py", "native_residual.py", "training_device.py",
            "isaac_vision_torque.py", "vision_torque_residual.py", "isaac_box_drive.py", "run.py", "v4_skills.py",
            "box_skills.py", "green_box_placement.py", "isaac_staged_green.py", "supported_table_slide.py",
            "green_placement_plan.json", "isaac_lid_drive.py",
        )}
        config["code_sha256"].update(simulation_source_hashes())
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command != "resume":
            write_json(output / "protocol.json", config)
        else:
            config = read_json(output / "protocol.json")
        run_campaign(output, config)


if __name__ == "__main__":
    main()
