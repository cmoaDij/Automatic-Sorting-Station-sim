import json

import numpy as np
import pytest
from station_geometry import apply
from train_vision_torque_residual import episode
from vision_torque_residual import (
    ACTION_MM,
    INPUTS,
    MAX_CLOSURE_M,
    ClosureCommand,
    FeatureTracker,
    SensorSample,
    VisionTorquePolicy,
    intervention_allowed,
)


def sample(now, descent_mm, views=(True, True, True), *, torque_time=None):
    body = np.eye(4)
    body[2, 3] = -descent_mm / 1000.
    return SensorSample(
        now, tuple(now if valid else None for valid in views), tuple(body if valid else None for valid in views),
        np.array([[0., -.1, .01], [0., .1, .01]]), np.full((2, 6), .03 * descent_mm),
        now if torque_time is None else torque_time,
    )


def test_native_camera_records_large_slip_for_learning():
    tracker = FeatureTracker(continue_on_slip=True)
    tracker.anchor(sample(0., 0.))
    state = tracker.features(sample(.1, 18.), .03)
    np.testing.assert_allclose(state[:9].reshape(3, 3)[:, 0], 18.)
    np.testing.assert_allclose(state[:9].reshape(3, 3)[:, 2], 1.)


def test_features_are_relative_to_both_hands_and_ignore_stale_data():
    tracker = FeatureTracker()
    tracker.anchor(sample(0., 0.))
    result = tracker.features(sample(.1, .7), 0.)
    np.testing.assert_allclose(result[:9].reshape(3, 3), [[.7, 4.2, 1.]] * 3)
    np.testing.assert_allclose(result[9:21], [.021] * 12)
    assert intervention_allowed(result)
    missing = tracker.features(sample(.2, .8, (False, False, True)), 0.)
    assert missing[:9][[2, 5, 8]].tolist() == [0., 0., 1.]
    assert intervention_allowed(missing)
    assert tracker.features(sample(.4, 1., torque_time=.1), 0.) is None


def test_conflicting_views_and_stable_transport_do_not_authorize_squeezing():
    tracker = FeatureTracker()
    tracker.anchor(sample(0., 0.))
    assert not intervention_allowed(tracker.features(sample(.1, .02), 0.))
    disagreement = tracker.features(sample(.2, 1.), 0.)
    disagreement[:9] = [1., 5., 1., -2., -4., 1., 3., 5., 1.]
    assert not intervention_allowed(disagreement)
    assert not intervention_allowed(None)
    disagreement[9] = np.nan
    assert not intervention_allowed(disagreement)


def test_rigid_common_motion_does_not_look_like_downward_slip():
    tracker = FeatureTracker()
    initial = sample(0., 0.)
    tracker.anchor(initial)
    motion = np.array([[0., 0., 1., .3], [0., 1., 0., .1], [-1., 0., 0., .2], [0., 0., 0., 1.]])
    state = tracker.features(
        SensorSample(.1, (.1,) * 3, (motion,) * 3, apply(motion, initial.contact_centers_world_m),
                     np.ones((2, 6)), .1),
        0.,
    )
    np.testing.assert_allclose(state[:9].reshape(3, 3), [[0., 0., 1.]] * 3, atol=1e-11)
    assert not intervention_allowed(state)


def test_policy_returns_small_absolute_squeeze_and_command_limits_its_rate():
    layers = [(np.zeros((len(INPUTS), 16)), np.zeros(16)), (np.zeros((16, 16)), np.zeros(16)),
              (np.zeros((16, len(ACTION_MM))), np.arange(len(ACTION_MM)))]
    policy = VisionTorquePolicy(np.zeros(len(INPUTS)), np.ones(len(INPUTS)), layers)
    tracker = FeatureTracker()
    tracker.anchor(sample(0., 0.))
    state = tracker.features(sample(.10, 1.), 0.)
    assert policy.action_mm(state) == ACTION_MM[-1]
    command = ClosureCommand()
    assert command.step(policy.action_mm(state), .05) == pytest.approx(.00004)
    for _ in range(6):
        command.step(policy.action_mm(state), .05)
    assert command.mm / 1000 == MAX_CLOSURE_M
    assert command.step(policy.action_mm(None), .05) == pytest.approx(.00013)
    assert command.step(ACTION_MM[-1], .5) == 0.


def test_interrupted_episode_credits_last_executed_command_without_force_data(tmp_path):
    directory = tmp_path / "vision_torque"
    directory.mkdir()
    tracker = FeatureTracker()
    tracker.anchor(sample(0., 0.))
    first = tracker.features(sample(.1, .5), 0.)
    last = tracker.features(sample(.2, 1.1), .04)
    records = [{"t_s": stamp, "state": state.tolist(), "active": True, "box": "GreenBox",
                "true_down_mm_reward_only": truth, "normal_force_N": truth}
               for stamp, state, truth in ((.1, first, 90.), (.2, last, 500.))]
    (directory / "samples.jsonl").write_text("\n".join(map(json.dumps, records)))
    (directory / "executed_actions.jsonl").write_text(json.dumps(
        {"observation_t_s": .1, "command_t_s": .1, "requested_mm": .06, "offset_mm": .04}))
    (directory / "outcome.json").write_text(json.dumps(
        {"schema": 2, "box": "GreenBox", "status": "paused", "visual_pose_source": "surface geometry"}))
    transitions, receipt = episode(tmp_path)
    json.dumps(receipt)
    assert receipt["terminal_transitions"] == 1 and receipt["outcome"] == "paused"
    start, action, reward, final, discount = transitions[0]
    assert len(transitions) == 1 and action == ACTION_MM.index(.06) and discount == 0.
    np.testing.assert_array_equal(start, first)
    np.testing.assert_array_equal(final, last)
    assert -4. < reward < -3.
    for row in records:
        row.update(normal_force_N=.1, true_down_mm_reward_only=-100.)
    (directory / "samples.jsonl").write_text("\n".join(map(json.dumps, records)))
    low_force, low_receipt = episode(tmp_path)
    assert low_receipt["outcome"] == "paused" and len(low_force) == 1
    for original, changed in zip(transitions[0], low_force[0], strict=True):
        np.testing.assert_array_equal(original, changed)


def test_legacy_force_only_stop_keeps_the_prefix_and_bootstraps(tmp_path):
    folder = tmp_path / "vision_torque"
    folder.mkdir()
    tracker = FeatureTracker()
    tracker.anchor(sample(0., 0.))
    rows = [{"t_s": stamp, "box": "GreenBox", "active": True, "requested_mm": .03, "applied_mm": .02,
             "state": tracker.features(sample(stamp, drift), .02).tolist()}
            for stamp, drift in ((.1, .4), (.2, .5))]
    (folder / "samples.jsonl").write_text("\n".join(map(json.dumps, rows)))
    (tmp_path / "report.json").write_text(json.dumps({"ok": False, "error": "Clamp force below 7.54 N."}))
    steps, summary = episode(tmp_path)
    assert summary["outcome"] == "truncated_legacy" and summary["terminal_transitions"] == 0
    assert len(steps) == 1 and steps[0][4] == pytest.approx(.94) and steps[0][2] > -1.


def test_grasp_failure_without_actions_keeps_the_episode_receipt(tmp_path):
    directory = tmp_path / "vision_torque"
    directory.mkdir()
    (directory / "outcome.json").write_text(json.dumps({
        "schema": 2, "box": "GreenBox", "status": "paused", "phase": "grip_box",
        "visual_pose_source": "surface geometry",
    }))

    transitions, receipt = episode(tmp_path)

    assert transitions == []
    assert receipt["outcome"] == "paused" and receipt["transitions"] == 0
    assert receipt["outcome_sha256"] is not None


def test_software_interrupt_is_kept_out_of_transport_rewards(tmp_path):
    folder = tmp_path / "vision_torque"
    folder.mkdir()
    (folder / "outcome.json").write_text(json.dumps({
        "schema": 2, "box": "GreenBox", "status": "runtime_error", "visual_pose_source": "surface geometry",
        "reason": "Required controller module was unavailable.",
    }))
    with pytest.raises(ValueError, match="software error"):
        episode(tmp_path)
