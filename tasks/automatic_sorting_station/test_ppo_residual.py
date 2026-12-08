import json

import numpy as np
import pytest
import torch
from ppo_residual import PPOResidualPolicy
from train_ppo_residual import ActorCritic, advantages, initial_policy, offline_policy_targets, rollout, update
from training_device import resolve_training_device
from vision_torque_residual import ACTION_MM, INPUTS, VisionTorquePolicy, transfer_reward


def observed(down_mm):
    state = np.zeros(len(INPUTS), dtype=np.float32)
    state[6:9] = (down_mm, 1., 1.)
    return state


def test_offline_ppo_targets_come_from_action_values_and_the_observed_slip_guard():
    q_bias = np.array([-2., 0., 1., -.5, -1.], dtype=np.float32)
    q = VisionTorquePolicy(np.zeros(len(INPUTS)), np.ones(len(INPUTS)),
                           [(np.zeros((len(INPUTS), 16)), np.zeros(16)), (np.eye(16), np.zeros(16)),
                            (np.zeros((16, len(ACTION_MM))), q_bias)])
    visible = observed(.9)
    visible[9] = .2
    _, choices, values, allowed = offline_policy_targets(q, [visible, observed(.1)], torch.device("cpu"))
    expected = np.exp(q_bias) / np.exp(q_bias).sum()
    assert allowed.tolist() == [True, False]
    np.testing.assert_allclose(choices[0], expected, atol=1e-6)
    np.testing.assert_array_equal(choices[1], [1., 0., 0., 0., 0.])
    np.testing.assert_allclose(values, [expected @ q_bias, q_bias[0]], atol=1e-6)
    _, explored, _, _ = offline_policy_targets(q, [observed(.1), observed(2.1)], torch.device("cpu"),
                                               initial_exploration=.20)
    np.testing.assert_allclose(explored[0], [.84, .04, .04, .04, .04], atol=1e-6)
    np.testing.assert_array_equal(explored[1], [1., 0., 0., 0., 0.])
    _, unrestricted, _, enabled = offline_policy_targets(q, [observed(6.3)], torch.device("cpu"), all_actions=True)
    assert enabled.tolist() == [True]
    np.testing.assert_allclose(unrestricted[0], expected, atol=1e-6)


def test_frozen_ppo_checkpoint_matches_torch_and_enforces_view_guard(tmp_path):
    path = tmp_path / "policy.json"
    initial_policy(path, 17, device=torch.device("cpu"))
    frozen = PPOResidualPolicy.load(path)
    model = ActorCritic()
    model.load_policy(frozen)
    states = np.stack([observed(.3), observed(1.2)])
    with torch.no_grad():
        logits, values = model(torch.from_numpy(states))
    logs, critic = frozen.predict(states)
    np.testing.assert_allclose(logs, logits.log_softmax(-1).numpy(), atol=2e-6)
    np.testing.assert_allclose(critic, values.numpy(), atol=2e-6)
    rng = np.random.default_rng(5)
    assert frozen.decide(observed(2.1), rng) == (0, None)
    choice, log_probability = frozen.decide(observed(6.3), rng, continue_on_slip=True)
    assert log_probability == pytest.approx(frozen.predict(observed(6.3))[0][choice])
    choice, log_probability = frozen.decide(states[0], rng)
    assert log_probability == pytest.approx(logs[0, choice])


@pytest.mark.parametrize("continue_on_slip", (False, True))
def test_ppo_uses_executed_actions_and_the_terminal_failure(tmp_path, continue_on_slip):
    path = tmp_path / "policy.json"
    device = torch.device("cpu")
    initial_policy(path, 11, device=device)
    frozen = PPOResidualPolicy.load(path)
    data = tmp_path / "vision_torque"
    data.mkdir()
    times = (.1, .2, .3)
    states = [observed(x) for x in ((.2, 6.30, 4.65) if continue_on_slip else (.2, .4, .85))]
    observations = [{"active": True, "t_s": timestamp, "box": "GreenBox", "state": state.tolist(),
                     "phase": "LIFT_BOX", "physx_normal_N": 9000.}
                    for timestamp, state in zip(times, states, strict=True)]
    commands = []
    for timestamp, state, action in zip(times[:2], states[:2], [1, 3], strict=True):
        logs, _ = frozen.predict(state)
        commands.append({"observation_t_s": timestamp, "command_t_s": timestamp, "requested_mm": ACTION_MM[action],
                         "offset_mm": .02, "ppo_log_probability": float(logs[action])})
    (data / "samples.jsonl").write_text("\n".join(map(json.dumps, observations)))
    action_file = data / "executed_actions.jsonl"
    action_file.write_text("\n".join(map(json.dumps, commands)))
    outcome = {"schema": 2, "box": "GreenBox", "status": "paused", "phase": "lift_box",
               "reason": "the grip slipped", "ppo": {"policy_sha256": frozen.digest, "sampling_seed": 12},
               "simulation_s": .3, "executed_actions": 2, "visual_pose_source": "surface geometry"}
    if continue_on_slip:
        outcome["continue_on_slip"] = True
    (data / "outcome.json").write_text(json.dumps(outcome))
    steps, summary = rollout(tmp_path, frozen)
    assert summary["sampled_actions"] == len(steps) == 2
    assert steps[-1].discount == 0. and steps[-1].reward == pytest.approx(transfer_reward(
        states[1], states[2], .1, .02, "paused"))
    assert advantages(steps)[0] < 0.
    model, metrics = update(frozen, [steps], 47, device=device, epochs=2)
    assert metrics["approximate_kl"] >= 0.
    assert not np.array_equal(model.actor.bias.detach(), frozen.actor[1])
    commands[0]["ppo_log_probability"] += .1
    action_file.write_text("\n".join(map(json.dumps, commands)))
    with pytest.raises(ValueError, match="probability"):
        rollout(tmp_path, frozen)
    (data / "outcome.json").write_text(json.dumps(dict(outcome, status="runtime_error")))
    with pytest.raises(ValueError, match="no native task outcome"):
        rollout(tmp_path, frozen)


def test_cuda_training_device_requires_available_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="cannot access a CUDA device"):
        resolve_training_device("cuda:0")
    assert resolve_training_device("cpu") == torch.device("cpu")
