"""Train a conservative offline DQN from recorded station recovery transitions."""

import argparse
import json
from collections import Counter
from hashlib import file_digest
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from training_device import resolve_training_device, training_device_details
from vision_torque_residual import (
    ACTION_MM,
    INPUTS,
    MAX_AGE_S,
    REWARD_SETTINGS,
    TERMINAL_OUTCOMES,
    VisionTorquePolicy,
    intervention_allowed,
    transfer_reward,
)

OFFLINE_ALGORITHM = "offline double DQN with conservative Q regularization"
CQL_WEIGHT = .20
TARGET_INTERVAL = 80
BATCH_SIZE = 64


def receipt(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def observed_state(row):
    if row is not None and row["active"]:
        state = np.asarray(row["state"], dtype=np.float32)
        if state.shape == (len(INPUTS),) and np.isfinite(state).all():
            return state
    return None


def episode(path):
    directory = path / "vision_torque"
    samples = directory / "samples.jsonl"
    commands = directory / "executed_actions.jsonl"
    rows = read_rows(samples)
    continue_on_slip = False
    outcome_path = directory / "outcome.json"
    if outcome_path.is_file():
        outcome = json.loads(outcome_path.read_text())
        if outcome["schema"] != 2 or outcome["box"] != "GreenBox":
            raise ValueError(f"Unexpected green-box outcome schema in {outcome_path}.")
        journal = read_rows(commands)
        actions = {}
        for command in journal:
            stamp = command["observation_t_s"]
            requested, applied = command["requested_mm"], command["offset_mm"]
            if (stamp in actions or requested not in ACTION_MM or not 0. <= applied <= ACTION_MM[-1] + 1e-9
                    or not 0. <= command.get("command_t_s", stamp) - stamp <= MAX_AGE_S):
                raise ValueError(f"Invalid executed residual command in {commands}.")
            actions[stamp] = (requested, applied)
        if (len(actions) != outcome.get("executed_actions", len(actions))
                or not actions.keys() <= {row["t_s"] for row in rows if row["active"] and row["box"] == "GreenBox"}):
            raise ValueError(f"Incomplete executed residual journal in {directory}.")
        source = outcome.get("visual_pose_source")
        if source is None:
            result = json.loads((path / "report.json").read_text())
            source = result["vision_torque_residual"]["visual_pose_source"]
        status = outcome["status"]
        continue_on_slip = outcome.get("continue_on_slip", False)
        if status == "runtime_error":
            raise ValueError(f"{path} stopped on a software error. Retain the run outside policy replay.")
        outcome_hash = receipt(outcome_path)
    else:
        result = json.loads((path / "report.json").read_text())
        last_skill = result.get("skill_controller", {}).get("last_result") or {}
        error = last_skill.get("details", {}).get("reason", result.get("error")) or ""
        source = result.get("vision_torque_residual", {}).get("visual_pose_source", "printed markers")
        # A legacy controller can interrupt an episode based on its PhysX force witness.
        # Its logged prefix is usable, but that interrupt cannot provide a training reward.
        status = "truncated_legacy" if result.get("truncated") or not result.get("ok") else "verified"
        if error and not result.get("ok") and not result.get("truncated"):
            status = "truncated_legacy" if "force" in error.lower() else "failed"
        actions = {row["t_s"]: (row["requested_mm"], row["applied_mm"]) for row in rows if row["active"]}
        outcome_hash = None
    states = [observed_state(row) for row in rows]
    executed = [i for i, row in enumerate(rows) if states[i] is not None and row["t_s"] in actions]
    transitions = []
    for index in executed:
        left = rows[index]
        start = states[index]
        right = rows[index + 1] if index + 1 < len(rows) else None
        end = states[index + 1] if right is not None else None
        dt = right["t_s"] - left["t_s"] if right is not None else .1
        terminal = index == executed[-1] and status in TERMINAL_OUTCOMES
        if end is None or not .018 <= dt <= MAX_AGE_S or right["box"] != left["box"]:
            if not terminal:
                continue
            end, dt = start, .1
        requested, applied = actions[left["t_s"]]
        action = ACTION_MM.index(requested)
        reward = transfer_reward(start, end, dt, applied, status if terminal else None)
        discount = REWARD_SETTINGS["discount_per_interval"] ** (dt / REWARD_SETTINGS["interval_s"])
        transitions.append((start, action, reward, end, 0. if terminal else discount))
    return transitions, {
        "run": str(path.resolve()), "sha256": receipt(samples) if samples.is_file() else None,
        "executed_actions_sha256": receipt(commands) if commands.is_file() else None,
        "outcome_sha256": outcome_hash, "samples": len(rows), "outcome": status,
        "transitions": len(transitions), "terminal_transitions": sum(row[4] == 0. for row in transitions),
        "possible_interventions": sum(int(continue_on_slip or intervention_allowed(row[0])) for row in transitions),
        "continue_on_slip": continue_on_slip,
        "actions": dict(Counter(row[1] for row in transitions)),
        "visual_pose_source": source,
    }


def tensors(rows, mean, scale, device, *, all_actions=False):
    import torch

    state, actions, rewards, next_state, discount = zip(*rows)
    normalize = lambda value: np.clip((np.stack(value) - mean) / scale, -6., 6.)
    return (
        torch.as_tensor(normalize(state), device=device), torch.tensor(actions, device=device),
        torch.tensor(rewards, dtype=torch.float32, device=device), torch.as_tensor(normalize(next_state), device=device),
        torch.tensor(discount, dtype=torch.float32, device=device),
        torch.tensor([all_actions or intervention_allowed(row) for row in next_state], device=device),
    )


def q_network(device):
    from torch import nn

    return nn.Sequential(nn.Linear(len(INPUTS), 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(),
                         nn.Linear(16, len(ACTION_MM))).to(device)


def q_optimizer(network, device):
    import torch

    return torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.002, capturable=device.type == "cuda")


def double_dqn_targets(net, target, next_state, reward, discount, eligible):
    import torch

    with torch.no_grad():
        choice = torch.where(eligible, net(next_state).argmax(dim=1), 0)
        return reward + discount * target(next_state).gather(1, choice[:, None])[:, 0]


def optimize_batch(net, target, optimizer, batch, *, cql_weight=0.):
    import torch
    from torch.nn import functional as F

    state, action, reward, next_state, discount, eligible = batch
    q_values = net(state)
    executed = q_values.gather(1, action[:, None])[:, 0]
    expected = double_dqn_targets(net, target, next_state, reward, discount, eligible)
    loss = F.smooth_l1_loss(executed, expected)
    if cql_weight:
        loss = loss + cql_weight * (torch.logsumexp(q_values, dim=1) - executed).mean()
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
    optimizer.step()
    return loss.detach()


def export_policy(path, net, mean, scale, visual_pose_source):
    from torch import nn

    model = {
        "schema": 1, "inputs": INPUTS, "actions_mm": ACTION_MM, "mean": mean.tolist(), "scale": scale.tolist(),
        "visual_pose_source": visual_pose_source,
        "layers": [{"weights": layer.weight.detach().cpu().T.tolist(), "bias": layer.bias.detach().cpu().tolist()}
                   for layer in net if isinstance(layer, nn.Linear)],
    }
    path.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")


def benchmark(policy, states):
    eligible = [s for s in states if intervention_allowed(s)]
    timings = []
    for i in range(5000):
        state = states[i % len(states)] if not eligible else eligible[i % len(eligible)]
        start = perf_counter_ns()
        policy.action_mm(state)
        timings.append((perf_counter_ns() - start) / 1000.)
    return dict(zip(("p50", "p95", "p99"), np.percentile(timings, [50, 95, 99]).tolist(), strict=True))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--train", type=Path, nargs="+", required=True)
    cli.add_argument("--validation", type=Path, nargs="+", default=[])
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=2784)
    cli.add_argument("--updates", type=int, default=2400)
    cli.add_argument("--all-actions", action="store_true",
                     help="Fit all five infeed actions even when training entirely on legacy guarded logs.")
    cli.add_argument("--device", default="cuda:0", help="PyTorch training device, default cuda:0.")
    args = cli.parse_args()
    if args.updates < 1:
        cli.error("--updates must be positive")

    import torch

    try:
        device = resolve_training_device(args.device)
    except (ValueError, RuntimeError) as error:
        cli.error(str(error))
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    training, training_receipts = zip(*(episode(path) for path in args.train))
    validation = [episode(path) for path in args.validation]
    validation_receipts = [item[1] for item in validation]
    all_receipts = (*training_receipts, *validation_receipts)
    run_digests = [run["sha256"] for run in all_receipts if run["sha256"] is not None]
    if len(run_digests) != len(set(run_digests)) or len({run["run"] for run in all_receipts}) != len(all_receipts):
        raise ValueError("Each training and validation episode must come from a separate collected run.")
    sources = {run["visual_pose_source"] for run in (*training_receipts, *validation_receipts)}
    if len(sources) != 1:
        raise ValueError("Training and validation runs must use the same vision geometry.")
    visual_pose_source = sources.pop()
    data = [row for run in training for row in run]
    held = [row for run, _ in validation for row in run]
    if len(data) < 30 or len({row[1] for row in data}) < 2:
        raise ValueError("Training requires measured transitions with multiple observed actions.")
    if args.validation and not held:
        raise ValueError("The validation episodes contain no usable transitions.")
    states = np.stack([row[0] for row in data])
    mean = states.mean(axis=0)
    scale = np.maximum(states.std(axis=0), np.asarray([.20, .40, .35] * 3 + [.003] * 12 + [.02],
                                                      dtype=np.float32))
    all_actions = args.all_actions or any(item["continue_on_slip"] for item in training_receipts)
    values = tensors(data, mean, scale, device, all_actions=all_actions)
    net, target = q_network(device), q_network(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    target.load_state_dict(net.state_dict())
    optimizer = q_optimizer(net, device)
    loss_trace = []
    for step in range(args.updates):
        indices = torch.randint(len(data), (BATCH_SIZE,), device=device)
        loss = optimize_batch(net, target, optimizer, (value[indices] for value in values), cql_weight=CQL_WEIGHT)
        if (step + 1) % TARGET_INTERVAL == 0:
            target.load_state_dict(net.state_dict())
        if step % 300 == 299 or step == args.updates - 1:
            loss_trace.append({"update": step + 1, "loss": float(loss.detach())})
    net.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output / "policy.json"
    export_policy(checkpoint, net, mean, scale, visual_pose_source)
    policy = VisionTorquePolicy.load(checkpoint)
    validation_error = None
    selected = []
    if held:
        state, action, reward, next_state, discount, eligible = tensors(held, mean, scale, device, all_actions=all_actions)
        with torch.no_grad():
            next_q = net(next_state)
            next_value = torch.where(eligible, next_q.max(dim=1).values, next_q[:, 0])
            validation_error = (net(state).gather(1, action[:, None])[:, 0] - reward
                                - discount * next_value).abs().mean().item()
        selected = [policy.action_mm(row[0], continue_on_slip=all_actions) for row in held]
    summary = {
        "algorithm": OFFLINE_ALGORITHM, "cql_weight": CQL_WEIGHT, "reward_settings": REWARD_SETTINGS,
        "all_actions": all_actions,
        **training_device_details(next(net.parameters()).device),
        "reward": "RGB-D relative slip, executed closure cost and green-box transfer outcome",
        "seed": args.seed, "updates": args.updates, "parameters": sum(p.numel() for p in net.parameters()),
        "training": training_receipts, "validation": validation_receipts, "loss_trace": loss_trace,
        "held_episode_bellman_mae": validation_error,
        "held_episode_action_counts_mm": dict(Counter(selected)),
        "cpu_guard_and_inference_us": benchmark(policy, [row[0] for row in (held or data)]),
        "checkpoint_sha256": receipt(checkpoint),
    }
    if device.type == "cuda":
        summary["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated(device)
    (args.output / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
