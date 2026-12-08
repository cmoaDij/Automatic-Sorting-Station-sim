"""Train a categorical PPO residual on fresh Isaac Sim green-box rollouts."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from native_residual import NativeCase, native_run
from ppo_residual import INPUT_SCALE, SCHEMA, WIDTH, PPOResidualPolicy
from simulation.results import simulation_source_hashes
from torch import nn
from torch.distributions import Categorical
from train_vision_torque_residual import observed_state, read_rows, receipt
from training_device import resolve_training_device, training_device_details
from vision_torque_residual import (
    ACTION_MM,
    INPUTS,
    MAX_AGE_S,
    REWARD_SETTINGS,
    TERMINAL_OUTCOMES,
    intervention_allowed,
    transfer_reward,
)

CLIP_RATIO = .2
GAE_LAMBDA = .95
ENTROPY_WEIGHT = .01
VALUE_WEIGHT = .5
LEARNING_RATE = 3e-4


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.ModuleList([nn.Linear(len(INPUTS), WIDTH), nn.Linear(WIDTH, WIDTH)])
        self.actor = nn.Linear(WIDTH, len(ACTION_MM))
        self.critic = nn.Linear(WIDTH, 1)
        self.register_buffer("scale", torch.tensor(INPUT_SCALE, dtype=torch.float32))

    def forward(self, observations):
        activation = (observations / self.scale).clamp(-6., 6.)
        for layer in self.hidden:
            activation = layer(activation).tanh()
        return self.actor(activation), self.critic(activation).squeeze(-1)

    def load_policy(self, frozen):
        with torch.no_grad():
            for layer, (weight, bias) in zip((*self.hidden, self.actor, self.critic),
                                             (*frozen.hidden, frozen.actor, frozen.critic), strict=True):
                layer.weight.copy_(torch.from_numpy(weight.T.copy()))
                layer.bias.copy_(torch.from_numpy(bias))

    def save_policy(self, path, visual_pose_source):
        def layer_document(layer):
            return {"weights": layer.weight.detach().cpu().T.tolist(), "bias": layer.bias.detach().cpu().tolist()}

        document = {
            "schema": SCHEMA, "algorithm": "PPO", "inputs": INPUTS, "actions_mm": ACTION_MM,
            "visual_pose_source": visual_pose_source, "hidden": [layer_document(layer) for layer in self.hidden],
            "actor": layer_document(self.actor), "critic": layer_document(self.critic),
        }
        with path.open("x") as stream:
            json.dump(document, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")


def initial_policy(path, seed, *, device):
    torch.manual_seed(seed)
    model = ActorCritic().to(device)
    nn.init.orthogonal_(model.actor.weight, gain=.01)
    with torch.no_grad():
        model.actor.bias.zero_()
        model.actor.bias[0] = .45
    model.save_policy(path, "surface geometry")


def offline_policy_targets(policy, states, device, *, initial_exploration=0., all_actions=False):
    """Extract a soft policy from conservative Q values at logged observations."""
    if not 0. <= initial_exploration <= 1.:
        raise ValueError("The initial exploration probability must be between zero and one.")
    observations = torch.as_tensor(np.stack(states), device=device)
    mean = torch.as_tensor(policy.mean, device=device)
    scale = torch.as_tensor(policy.scale, device=device)
    values = ((observations - mean) / scale).clamp(-6., 6.)
    for i, (weight, bias) in enumerate(policy.layers):
        values = values @ torch.as_tensor(weight, device=device) + torch.as_tensor(bias, device=device)
        if i < len(policy.layers) - 1:
            values = values.relu()
    visible = torch.tensor([PPOResidualPolicy.allows_action(s, continue_on_slip=all_actions) for s in states],
                           dtype=torch.bool, device=device)
    allowed = visible if all_actions else visible & torch.tensor([bool(intervention_allowed(s)) for s in states],
                                                                  dtype=torch.bool, device=device)
    probabilities = values.softmax(dim=-1)
    probabilities[~allowed] = 0.
    probabilities[~allowed, 0] = 1.
    if initial_exploration:
        probabilities[visible] = ((1. - initial_exploration) * probabilities[visible]
                                  + initial_exploration / len(ACTION_MM))
    return observations, probabilities, (probabilities * values).sum(dim=-1), allowed


def initialize_from_cql(directory, output, seed, device, *, initial_exploration=0.):
    from train_online_dqn import load_offline

    policy, rows, _, _ = load_offline(directory)
    all_actions = json.loads((directory / "training.json").read_text()).get("all_actions", False)
    if output.exists():
        raise FileExistsError(output)
    torch.manual_seed(seed)
    model = ActorCritic().to(device)
    with torch.no_grad():
        states, choices, values, allowed = offline_policy_targets(policy, [row[0] for row in rows], device,
                                                                 initial_exploration=initial_exploration, all_actions=all_actions)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, capturable=device.type == "cuda")
    for _ in range(48):
        for batch in torch.randperm(len(states), device=device).split(64):
            logits, estimate = model(states[batch])
            actor_loss = -(choices[batch] * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
            loss = actor_loss + .5 * (values[batch] - estimate).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        logits, _ = model(states)
        kl = torch.nn.functional.kl_div(logits.log_softmax(dim=-1), choices, reduction="batchmean")
    output.mkdir(parents=True, exist_ok=False)
    model.save_policy(output / "policy.json", policy.visual_pose_source)
    record = {"algorithm": "soft policy extraction from offline CQL-Double DQN for online PPO",
              "source_policy_sha256": receipt(directory / "policy.json"),
              "source_manifest_sha256": receipt(directory / "training.json"),
              "checkpoint_sha256": receipt(output / "policy.json"), "seed": seed, "epochs": 48,
              "temperature": 1., "initial_exploration": initial_exploration,
              "training_transitions": len(states), "choice_states": int(allowed.sum()),
              "mean_target_kl": float(kl), **training_device_details(device)}
    (output / "training.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


@dataclass(frozen=True)
class Step:
    time_s: float
    next_time_s: float | None
    state: np.ndarray
    action: int
    log_probability: float | None
    value: float
    next_value: float
    reward: float
    discount: float
    lambda_discount: float
    phase: str


def rollout(directory, old_policy):
    folder = directory / "vision_torque"
    outcome_file = folder / "outcome.json"
    outcome = json.loads(outcome_file.read_text())
    if outcome.get("status") not in TERMINAL_OUTCOMES | {"not_started"}:
        raise ValueError(f"The rollout in {directory} has no native task outcome: {outcome.get('status')}.")
    ppo = outcome.get("ppo", {})
    seed = ppo.get("sampling_seed")
    if (outcome.get("schema") != 2 or outcome.get("box") != "GreenBox"
            or ppo.get("policy_sha256") != old_policy.digest or type(seed) is not int or seed < 0
            or outcome.get("visual_pose_source") != old_policy.visual_pose_source):
        raise ValueError(f"{directory} was not sampled by the frozen PPO policy.")
    sample_file, command_file = folder / "samples.jsonl", folder / "executed_actions.jsonl"
    rows, commands = read_rows(sample_file), read_rows(command_file)
    by_time = {row["observation_t_s"]: row for row in commands}
    states = [observed_state(row) for row in rows]
    executed = [i for i, row in enumerate(rows) if states[i] is not None and row["t_s"] in by_time]
    if len(by_time) != len(commands) or len(commands) != outcome["executed_actions"]:
        raise ValueError(f"Invalid PPO action journal in {directory}.")
    steps = []
    for index in executed:
        current = rows[index]
        time_s = current["t_s"]
        state = states[index]
        command = by_time[time_s]
        applied = command["offset_mm"]
        if (current["box"] != "GreenBox" or not 0. <= command["command_t_s"] - time_s <= MAX_AGE_S
                or not 0. <= applied <= ACTION_MM[-1] + 1e-9):
            raise ValueError(f"Invalid executed PPO command in {directory}.")
        action = ACTION_MM.index(command["requested_mm"])
        log_probability = command["ppo_log_probability"]
        logs, value = old_policy.predict(state)
        if log_probability is None:
            if action != 0:
                raise ValueError(f"A forced PPO action in {directory} requested nonzero infeed.")
        elif not (old_policy.allows_action(state, continue_on_slip=outcome.get("continue_on_slip", False))
                  and np.isclose(log_probability, logs[action], atol=2e-6, rtol=0.)):
            raise ValueError(f"Recorded action probability does not match the PPO checkpoint in {directory}.")
        terminal = index == executed[-1] and outcome["status"] in TERMINAL_OUTCOMES
        following = rows[index + 1] if index + 1 < len(rows) else None
        next_state = states[index + 1] if following is not None else None
        dt = 0. if following is None else following["t_s"] - time_s
        next_time = None
        if next_state is not None and following["box"] == current["box"] and .018 <= dt <= MAX_AGE_S:
            next_time = following["t_s"]
        elif terminal:
            dt = float(np.clip(outcome["simulation_s"] - time_s, .018, MAX_AGE_S))
            next_state = state
        else:
            continue
        _, next_value = old_policy.predict(next_state)
        reward = transfer_reward(state, next_state, dt, applied, outcome["status"] if terminal else None)
        exponent = dt / REWARD_SETTINGS["interval_s"]
        discount = REWARD_SETTINGS["discount_per_interval"] ** exponent if not terminal else 0.
        steps.append(Step(time_s, next_time, state, action, log_probability, float(value), float(next_value),
                          reward, discount, GAE_LAMBDA ** exponent, current["phase"]))
    summary = {
        "run": str(directory.resolve()), "seed": seed, "status": outcome["status"], "phase": outcome["phase"],
        "reason": outcome["reason"], "recorded_observations": len(rows), "executed_actions": len(commands),
        "transitions": len(steps), "sampled_actions": sum(step.log_probability is not None for step in steps),
        "decision_phases": dict(Counter(step.phase for step in steps if step.log_probability is not None)),
        "reward_sum": sum(step.reward for step in steps), "outcome_sha256": receipt(outcome_file),
        "samples_sha256": receipt(sample_file) if sample_file.is_file() else None,
        "actions_sha256": receipt(command_file) if command_file.is_file() else None,
    }
    return steps, summary


def advantages(steps):
    result = np.empty(len(steps), dtype=np.float32)
    tail = 0.
    next_time = None
    for index in range(len(steps) - 1, -1, -1):
        step = steps[index]
        if step.next_time_s is None or step.next_time_s != next_time:
            tail = 0.
        tail = step.reward + step.discount * (step.next_value + step.lambda_discount * tail) - step.value
        result[index] = tail
        next_time = step.time_s
    return result


def update(old_policy, episodes, seed, *, device, epochs=4, batch_size=64):
    torch.manual_seed(seed)
    model = ActorCritic().to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.load_policy(old_policy)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, eps=1e-5, capturable=device.type == "cuda")
    all_steps = [row for episode in episodes for row in episode]
    eligible = torch.tensor([row.log_probability is not None for row in all_steps], dtype=torch.bool, device=device)
    if eligible.sum() < 2:
        raise ValueError("PPO requires at least two executed actions sampled from its frozen policy.")
    observations = torch.as_tensor(np.stack([row.state for row in all_steps]), device=device)
    actions = torch.tensor([row.action for row in all_steps], device=device)
    old_logp = torch.tensor([0. if row.log_probability is None else row.log_probability for row in all_steps],
                            dtype=torch.float32, device=device)
    gae = torch.as_tensor(np.concatenate([advantages(episode) for episode in episodes]), device=device)
    returns = gae + torch.tensor([row.value for row in all_steps], dtype=torch.float32, device=device)
    chosen = gae[eligible]
    gae[eligible] = (chosen - chosen.mean()) / (chosen.std(unbiased=False) + 1e-8)
    losses = []
    for _ in range(epochs):
        for indices in torch.randperm(len(all_steps), device=device).split(batch_size):
            logits, values = model(observations[indices])
            value_loss = .5 * (values - returns[indices]).square().mean()
            selected = eligible[indices]
            policy_loss = value_loss.new_zeros(())
            entropy = value_loss.new_zeros(())
            if selected.any():
                batch = indices[selected]
                distribution = Categorical(logits=logits[selected])
                ratio = (distribution.log_prob(actions[batch]) - old_logp[batch]).exp()
                clipped = ratio.clamp(1. - CLIP_RATIO, 1. + CLIP_RATIO)
                policy_loss = -torch.minimum(ratio * gae[batch], clipped * gae[batch]).mean()
                entropy = distribution.entropy().mean()
            loss = policy_loss + VALUE_WEIGHT * value_loss - ENTROPY_WEIGHT * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            losses.append({"actor": policy_loss.item(), "critic": value_loss.item(), "entropy": entropy.item()})
    with torch.no_grad():
        logits, _ = model(observations[eligible])
        log_ratio = Categorical(logits=logits).log_prob(actions[eligible]) - old_logp[eligible]
        ratio = log_ratio.exp()
        metrics = {"last_minibatch": losses[-1], "approximate_kl": ((ratio - 1.) - log_ratio).mean().item(),
                   "clip_fraction": ((ratio - 1.).abs() > CLIP_RATIO).float().mean().item()}
    return model, metrics


def save_update(policy_path, rollout_paths, output, seed, *, device):
    old_policy = PPOResidualPolicy.load(policy_path)
    episodes, reports = zip(*(rollout(path, old_policy) for path in rollout_paths), strict=True)
    if len({report["seed"] for report in reports}) != len(reports):
        raise ValueError("Use each rollout seed once in a PPO batch.")
    model, metrics = update(old_policy, episodes, seed, device=device)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "policy.json"
    model.save_policy(checkpoint, old_policy.visual_pose_source)
    training = {"algorithm": "PPO-Clip", "reward": REWARD_SETTINGS, "seed": seed,
                **training_device_details(next(model.parameters()).device),
                "clip_ratio": CLIP_RATIO, "gae_lambda": GAE_LAMBDA, "entropy_weight": ENTROPY_WEIGHT,
                "value_weight": VALUE_WEIGHT, "learning_rate": LEARNING_RATE,
                "old_policy_sha256": old_policy.digest, "checkpoint_sha256": receipt(checkpoint),
                "rollouts": reports, "metrics": metrics}
    if device.type == "cuda":
        training["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    (output / "training.json").write_text(json.dumps(training, indent=2, allow_nan=False) + "\n")
    return checkpoint, training


def campaign(args, device):
    scenes = [path.resolve(strict=True) for path in args.train_scene]
    validation = [path.resolve(strict=True) for path in args.validation_scene]
    if set(scenes) & set(validation):
        raise ValueError("Keep the designated validation scenes outside the training cohorts.")
    if args.rounds < 1 or args.seed < 0 or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        raise ValueError("Supply a positive round count, distinct GPU indices and a nonnegative seed.")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.policy is None:
        checkpoint = output / "initial_policy.json"
        initial_policy(checkpoint, args.seed, device=device)
    else:
        checkpoint = args.policy.resolve(strict=True)
    sources = {str(scene): {"usd_sha256": receipt(scene),
                            "calibration_sha256": receipt(scene.with_name("model_parameters.json"))}
               for scene in dict.fromkeys([*scenes, *validation])}
    code = {name: receipt(Path(__file__).with_name(name)) for name in (
        "run.py", "box_skills.py", "isaac_box_drive.py", "isaac_vision_torque.py", "vision_torque_residual.py",
        "ppo_residual.py", "train_ppo_residual.py", "training_device.py", "v4_skills.py", "native_residual.py",
        "isaac_staged_green.py", "green_box_placement.py", "supported_table_slide.py", "green_placement_plan.json",
        "green_centerline_placement_plan.json", "motion.py", "transfer_monitor.py", "station_skills.py",
    )}
    code.update(simulation_source_hashes())
    record = {"algorithm": "PPO-Clip", "reward": REWARD_SETTINGS, "round_count": args.rounds, "gpus": args.gpus,
              **training_device_details(device),
              "seed": args.seed, "scenes": sources, "code_sha256": code, "initial_policy": str(checkpoint),
              "initial_policy_sha256": receipt(checkpoint), "rounds": []}
    plan = args.green_placement_plan.resolve(strict=True) if args.green_placement_plan else None
    record.update(green_placement=args.green_placement, open_after_transfer=args.open_after_green_transfer,
                  placement_plan=str(plan) if plan else None,
                  placement_plan_sha256=receipt(plan) if plan else None)
    (output / "protocol.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as executor:
        for number in range(args.rounds):
            batch = output / f"round_{number:02d}"
            batch.mkdir()
            cases = [NativeCase(scenes[(number + index) % len(scenes)], gpu, batch / f"worker_{index:02d}",
                                checkpoint, args.seed + number * len(args.gpus) + index, "sampled_training",
                                placement=args.green_placement, placement_plan=plan,
                                open_after_transfer=args.open_after_green_transfer)
                     for index, gpu in enumerate(args.gpus)]
            results = list(executor.map(lambda case: native_run(case, record_frames=args.record_rgbd), cases))
            (batch / "collection.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
            paths = [Path(item["run"]) for item in results if "ppo" in item["outcome"]]
            if not paths:
                raise RuntimeError(f"{batch} produced no complete PPO receipts.")
            checkpoint, trained = save_update(checkpoint, paths, batch / "update", args.seed + number, device=device)
            record["rounds"].append({"collection": results, "training": trained, "checkpoint": str(checkpoint)})
            decisions = sum(item["sampled_actions"] for item in trained["rollouts"])
            print(f"PPO round {number + 1} completed with {decisions} sampled actions, checkpoint {checkpoint}", flush=True)
        evaluation = []
        for number, scene in enumerate(validation):
            root = output / f"validation_{number:02d}"
            root.mkdir()
            modes = (("zero_residual", None, None), ("greedy_ppo", checkpoint, None),
                     ("sampled_ppo", checkpoint, args.seed + 1_000_000 + number))
            for start in range(0, len(modes), len(args.gpus)):
                cases = [NativeCase(scene, gpu, root / mode, policy, seed, mode,
                                    placement=args.green_placement, placement_plan=plan,
                                    open_after_transfer=args.open_after_green_transfer)
                         for gpu, (mode, policy, seed) in zip(args.gpus, modes[start:start + len(args.gpus)])]
                evaluation.extend(executor.map(lambda case: native_run(case, record_frames=args.record_rgbd), cases))
        record["development_validation"] = evaluation
    record.update(final_policy=str(checkpoint), real_validation="pending")
    (output / "campaign.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    init = subparsers.add_parser("init", help="Create a fresh frozen PPO checkpoint.")
    init.add_argument("--output", type=Path, required=True)
    init.add_argument("--seed", type=int, default=41)
    extract = subparsers.add_parser("from-cql", help="Initialize an actor and value baseline from verified offline Q values.")
    extract.add_argument("--offline", type=Path, required=True)
    extract.add_argument("--output", type=Path, required=True)
    extract.add_argument("--seed", type=int, default=41)
    extract.add_argument("--initial-exploration", type=float, default=0.,
                         help="Mix this uniform action probability into visually admissible initialization targets.")
    train = subparsers.add_parser("update", help="Update once using a batch from the current checkpoint.")
    train.add_argument("--policy", type=Path, required=True)
    train.add_argument("--rollouts", type=Path, nargs="+", required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--seed", type=int, default=41)
    online = subparsers.add_parser("campaign", help="Alternate native rollout cohorts and PPO updates.")
    online.add_argument("--train-scene", type=Path, nargs="+", required=True)
    online.add_argument("--validation-scene", type=Path, nargs="+", default=[])
    online.add_argument("--gpus", type=int, nargs="+", required=True)
    online.add_argument("--rounds", type=int, default=3)
    online.add_argument("--green-placement", choices=("staged", "direct"), default=None)
    online.add_argument("--green-placement-plan", type=Path)
    online.add_argument("--open-after-green-transfer", action="store_true")
    online.add_argument("--policy", type=Path, help="Start with this frozen PPO checkpoint.")
    online.add_argument("--output", type=Path, required=True)
    online.add_argument("--seed", type=int, default=41)
    online.add_argument("--record-rgbd", action="store_true")
    for command in (init, extract, train, online):
        command.add_argument("--device", default="cuda:0", help="PyTorch training device, default cuda:0.")
    args = parser.parse_args()
    try:
        device = resolve_training_device(args.device)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    torch.set_num_threads(1)
    if args.command == "from-cql":
        record = initialize_from_cql(args.offline, args.output, args.seed, device,
                                     initial_exploration=args.initial_exploration)
        print(json.dumps(record, indent=2), flush=True)
        return
    if args.command == "init":
        initial_policy(args.output, args.seed, device=device)
        return
    if args.command == "campaign":
        campaign(args, device)
        return
    _, training = save_update(args.policy, args.rollouts, args.output, args.seed, device=device)
    print(json.dumps(training, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
