import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import train_online_dqn as campaign
from train_vision_torque_residual import (
    OFFLINE_ALGORITHM,
    TARGET_INTERVAL,
    double_dqn_targets,
    episode,
    export_policy,
    q_network,
    receipt,
    tensors,
)
from vision_torque_residual import (
    ACTION_MM,
    INPUTS,
    REWARD_SETTINGS,
    ClosureCommand,
    VisionTorquePolicy,
)


def observation(down, previous=0.):
    return np.array([down, 1., 1.] * 3 + [.02] * 12 + [previous], dtype=np.float32)


def initial_policy(directory):
    torch.manual_seed(5)
    directory.mkdir()
    mean = np.full(len(INPUTS), .2, dtype=np.float32)
    scale = np.full(len(INPUTS), .5, dtype=np.float32)
    path = directory / "policy.json"
    export_policy(path, q_network(torch.device("cpu")), mean, scale, "surface geometry")
    return VisionTorquePolicy.load(path)


def test_double_dqn_bootstraps_the_selected_legal_action_and_masks_terminal():
    net = torch.nn.Linear(1, len(ACTION_MM), bias=False)
    target = torch.nn.Linear(1, len(ACTION_MM), bias=False)
    with torch.no_grad():
        net.weight[:, 0] = torch.tensor([0., 0., 9., 0., 0.])
        target.weight[:, 0] = torch.tensor([1., 2., 3., 4., 12.])
    result = double_dqn_targets(net, target, torch.ones(3, 1), torch.tensor([1., 1., -3.]),
                                torch.tensor([.5, .5, 0.]), torch.tensor([True, False, True]))
    torch.testing.assert_close(result, torch.tensor([2.5, 1.5, -3.]))
    assert not result.requires_grad


def test_guard_applies_before_seeded_dqn_exploration(tmp_path):
    policy = initial_policy(tmp_path / "offline")
    rng = np.random.default_rng(12)
    reference = np.random.default_rng(12)
    for invalid in (None, np.zeros(len(INPUTS)), observation(.01)):
        assert policy.action_mm(invalid, rng=rng, epsilon=1.) == 0.
    draws = [policy.action_mm(observation(.9), rng=rng, epsilon=1.) for _ in range(50)]
    assert draws == [policy.action_mm(observation(.9), rng=reference, epsilon=1.) for _ in draws]
    assert set(draws) == set(ACTION_MM)


def test_dqn_replays_new_decisions_after_slip_and_a_gap_between_observations(tmp_path):
    policy = initial_policy(tmp_path / "offline")
    run = tmp_path / "rollout"
    folder = run / "vision_torque"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(12)
    rows = []
    for stamp, down in [(1., 6.3), (2., .01), (2.1, .9)]:
        state = observation(down)
        action = policy.action_mm(state, rng=rng, epsilon=1., continue_on_slip=True)
        rows.append({"active": True, "box": "GreenBox", "t_s": stamp, "state": state.tolist(), "requested_mm": action})
    assert rows[0]["requested_mm"] > 0. and rows[1]["requested_mm"] > 0.
    (folder / "samples.jsonl").write_text("\n".join(map(json.dumps, rows)))
    campaign.verify_behavior(run, policy, 12, 1., continue_on_slip=True)
    with pytest.raises(ValueError, match="differs from the frozen DQN policy"):
        campaign.verify_behavior(run, policy, 12, 1.)


def test_warm_start_and_exact_continuation_across_target_sync(tmp_path):
    policy = initial_policy(tmp_path / "offline")
    device = torch.device("cpu")
    learner = campaign.OnlineLearner(policy, device, 17)
    states = [observation(x) for x in (.3, .6, .9)]
    offline = tensors([(s, i, -.1, states[-1], .94) for i, s in enumerate(states)], policy.mean, policy.scale, device)
    online = tensors([(s, i + 1, -3., s, 0.) for i, s in enumerate(states)], policy.mean, policy.scale, device)
    np.testing.assert_allclose(learner.net(offline[0]).detach(), policy.q_values(np.stack(states)), atol=1e-6)
    torch.testing.assert_close(learner.net(offline[0]), learner.target(offline[0]))
    learner.update(offline, online, TARGET_INTERVAL - 1, 32)
    path = tmp_path / "learner.pt"
    learner.save(path)
    resumed = campaign.OnlineLearner(policy, device, 9999)
    resumed.restore(path)
    assert learner.update(offline, online, 3, 32) == resumed.update(offline, online, 3, 32)
    for key in learner.net.state_dict():
        assert torch.equal(learner.net.state_dict()[key], resumed.net.state_dict()[key])
        assert torch.equal(learner.target.state_dict()[key], resumed.target.state_dict()[key])
    assert torch.equal(learner.generator.get_state(), resumed.generator.get_state())
    assert learner.updates == resumed.updates == TARGET_INTERVAL + 2


def record_run(run, scene, checkpoint, seed, epsilon, *, empty=False):
    folder = run / "vision_torque"
    folder.mkdir(parents=True)
    policy = VisionTorquePolicy.load(checkpoint) if checkpoint else None
    rng = np.random.default_rng(seed)
    limit = ClosureCommand()
    records, commands = [], []
    for i, down in enumerate(() if empty else (.1, .6, .9)):
        stamp = (seed or 0) + i * .1
        state = observation(down, limit.mm)
        action = policy.action_mm(state, rng=rng, epsilon=epsilon) if policy else 0.
        limit.step(action, .05 if i == 0 else .1)
        records.append({"active": True, "box": "GreenBox", "t_s": stamp, "state": state.tolist(),
                        "requested_mm": action, "physx_normal_N": 1000.})
        if i < 2:
            commands.append({"observation_t_s": stamp, "command_t_s": stamp, "requested_mm": action, "offset_mm": limit.mm})
    for filename, rows in (("samples.jsonl", records), ("executed_actions.jsonl", commands)):
        if rows:
            (folder / filename).write_text("\n".join(map(json.dumps, rows)))
    outcome = {"schema": 2, "box": "GreenBox", "status": "paused", "phase": "grip_box" if empty else "lift_box",
               "reason": "grip stopped", "visual_pose_source": "surface geometry", "executed_actions": len(commands)}
    if policy:
        outcome["dqn"] = {"sampling_seed": seed, "epsilon": epsilon, "policy_sha256": receipt(checkpoint)}
    (folder / "outcome.json").write_text(json.dumps(outcome))
    (run / "report.json").write_text(json.dumps({"scene": str(scene), "source_sha256": receipt(scene), "ok": False}))
    return outcome


def test_campaign_recovers_a_partial_round_and_keeps_validation_outside_replay(tmp_path, monkeypatch):
    train, reserved = tmp_path / "train.usda", tmp_path / "reserved.usda"
    train.write_text("train")
    reserved.write_text("development")
    (tmp_path / "model_parameters.json").write_text("{}")
    offline = tmp_path / "offline"
    initial_policy(offline)
    model = offline / "policy.json"
    history, held = tmp_path / "history", tmp_path / "held"
    record_run(history, train, model, 6, 1.)
    record_run(held, reserved, model, 7, 1.)
    (offline / "training.json").write_text(json.dumps({
        "algorithm": OFFLINE_ALGORITHM, "checkpoint_sha256": receipt(model), "reward_settings": REWARD_SETTINGS,
        "training": [episode(history)[1]], "validation": [episode(held)[1]],
    }))
    calls = []

    def native(case, *, record_frames):
        calls.append(case)
        log = case.directory.with_suffix(".log")
        log.write_text("test")
        if case.directory.parent.name == "round_01" and case.directory.name == "worker_00":
            raise RuntimeError("interrupted rollout")
        empty = case.directory.parent.name == "round_00" and case.directory.name == "worker_01"
        outcome = record_run(case.directory, case.scene, case.policy, case.seed, case.dqn_epsilon or 0., empty=empty)
        return {"run": str(case.directory), "mode": case.mode, "outcome": outcome, "log": str(log)}

    monkeypatch.setattr(campaign, "native_run", native)
    output = tmp_path / "online"
    monkeypatch.setattr(sys, "argv", ["train_online_dqn.py", "campaign", "--offline", str(offline),
                                      "--train-scene", str(train), "--validation-scene", str(reserved),
                                      "--device", "cpu", "--gpus", "1", "2", "--rounds", "2", "--updates", "3",
                                      "--output", str(output)])
    with pytest.raises(RuntimeError, match="interrupted rollout"):
        campaign.main()
    (output / "round_01/worker_01.json").unlink()
    monkeypatch.setattr(sys, "argv", ["train_online_dqn.py", "resume", "--output", str(output)])
    campaign.main()
    result = campaign.read_json(output / "campaign.json")
    first, second = [campaign.read_json(Path(r["training"])) for r in result["rounds"]]
    assert first["parent_policy_sha256"] == receipt(model)
    assert second["parent_policy_sha256"] == first["policy_sha256"] != result["final_policy_sha256"]
    assert first["fresh_transitions"] == 2 and second["fresh_transitions"] == 4
    assert any(item["transitions"] == 0 for item in second["online_replay"])
    assert second["offline_draws"] == second["online_draws"] == 3 * 32
    assert second["updates_before"] == 3 and second["updates_after"] == 6
    assert result["offline_transitions"] == 2 and result["online_transitions"] == 6
    assert {r["mode"] for r in result["development_validation"]} == {"zero_residual", "offline_greedy", "online_greedy"}
    assert len([c for c in calls if c.directory.parent.name == "round_00"]) == 2
    assert campaign.read_json(output / "round_01/worker_01.json")["returncode"] is None
    count = len(calls)
    campaign.main()
    assert len(calls) == count
    derivative = tmp_path / "extended"
    monkeypatch.setattr(sys, "argv", ["train_online_dqn.py", "extend", "--from", str(output), "--rounds", "1",
                                      "--output", str(derivative)])
    campaign.main()
    extended = campaign.read_json(derivative / "campaign.json")
    third = campaign.read_json(Path(extended["rounds"][-1]["training"]))
    assert third["parent_policy_sha256"] == result["final_policy_sha256"]
    assert (third["updates_before"], extended["updates"], extended["online_transitions"]) == (6, 9, 10)
    assert extended["rounds"][:2] == result["rounds"] and len(calls) == count + 2 + 3
    invalid = campaign.read_json(output / "protocol.json")
    invalid.update(train_scenes=[str(reserved)], validation_scenes=[], sources=campaign.scene_sources([reserved]))
    with pytest.raises(ValueError, match="reserved development start"):
        campaign.run_campaign(tmp_path / "invalid", invalid)
    monkeypatch.setattr(sys, "argv", ["train_online_dqn.py", "resume", "--output", str(output)])
    commands = output / "round_00/worker_00/vision_torque/executed_actions.jsonl"
    saved = [json.loads(line) for line in commands.read_text().splitlines()]
    saved[0]["requested_mm"] = .15
    commands.write_text("\n".join(map(json.dumps, saved)))
    with pytest.raises(ValueError, match="differs from its DQN decision"):
        campaign.main()
