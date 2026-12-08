"""Contracts specific to the sensor overlay and ReinFlow likelihood."""

import cv2
import numpy as np
import torch

from real_visual import LKTubeTracker
from vial_learning.goal_image import VIAL_BOTTOM_TCP_M, opening_frame_xy_mm
from vial_learning.grasp_clearance import entry_width_cost
from vial_learning.reinflow import FlowPolicy, STATE_SIZE, STEPS
from vial_learning.train_reinflow import gae


def test_pick_entry_width_cost_depends_on_neighbor_clearance_and_measured_aperture():
    tight = np.array([[12.545, 0.]])
    open_side = np.array([[0., 12.545]])
    def cost(neighbors, gap):
        return entry_width_cost(neighbors, gap, .5)["cost"]

    assert cost(tight, 7.2) == 0.
    assert 0. < cost(tight, 7.5) < cost(tight, 7.8) < .5
    assert cost(open_side, 7.8) == 0.
    assert cost(np.empty((0, 2)), 7.8) == 0.
    assert cost(tight, 6.9) > 0.


def test_atomic_training_reads_only_executed_actions_for_the_named_skill(tmp_path):
    import json
    from vial_learning.train_reinflow import load_trials

    episode = tmp_path / "both_123"
    episode.mkdir()
    phases = np.array([0, 0, 1, 2, 3])
    report = {"mode": "expert", "atomic_servo": True, "seed": 123, "destination": "H2",
              "gripper": {"calibrated_clamp_center_in_flange_m": [0., 0., .113]},
              "skills": {"pick": {"success": True, "grasp_plan": {"yaw_deg": 90.}}, "place": {"success": True}}}
    (episode / "report.json").write_text(json.dumps(report))
    for label, value in [("setup_pick", 9), ("pick", 1), ("place", 2), ("transport", 8)]:
        (episode / label).mkdir()
        np.savez(episode / label / "transitions.npz", phase=phases,
                 image=np.full((5, 3, 4, 3), value, dtype=np.uint8), state=np.zeros((5, STATE_SIZE), np.float32),
                 action=np.full((5, 4), value, np.float32))
    for skill, value in [("pick", 1), ("place", 2)]:
        samples, trials = load_trials([tmp_path], skill, "bc", None)
        assert len(trials) == 1 and trials[0]["steps"] == trials[0]["training_rows"] == 5
        assert samples["state"].shape == (5, STATE_SIZE + 4)
        np.testing.assert_equal(samples["phase"], phases)
        np.testing.assert_equal(samples["image"], value)
        np.testing.assert_equal(samples["action"][:, 0], value)


def test_joint_logp_replays_the_saved_path_and_trains_both_networks():
    torch.manual_seed(31)
    torch.set_num_threads(1)
    model = FlowPolicy()
    image = torch.randint(256, (3, 120, 160, 3), dtype=torch.uint8)
    state = torch.randn(3, STATE_SIZE)
    phase = torch.tensor([0, 1, 3])
    with torch.no_grad():
        _, path, old = model.sample(image, state, phase, torch.Generator().manual_seed(220), True)
    assert path.shape == (3, STEPS + 1, 4)
    new = model.path_logp(image, state, path)
    torch.testing.assert_close(old, new)
    (-new.mean()).backward()
    for module in (model.endpoint, model.noise):
        assert torch.isfinite(module[-1].bias.grad).all()
        assert module[-1].bias.grad.abs().max() > 0


def test_pick_entry_exploration_replays_its_likelihood_and_keeps_evaluation_actions():
    torch.manual_seed(14)
    model = FlowPolicy()
    model.scale[0, 3] = .25
    image = torch.zeros(2, 120, 160, 3, dtype=torch.uint8)
    state = torch.zeros(2, STATE_SIZE)
    phase = torch.tensor([0, 2])
    state[torch.arange(2), phase] = 1.

    def sample(explore):
        return model.sample(image, state, phase, torch.Generator().manual_seed(51), explore)

    with torch.no_grad():
        evaluation, _, _ = sample(False)
        original, _, _ = sample(True)
        cond = model.encoder(image, state)
        x = torch.zeros(2, 4)
        _, normal_std = model.transition(cond, x, 3, state[:, :1])
        model.pick_entry_std_mm = .30
        _, wide_std = model.transition(cond, x, 3, state[:, :1])
        torch.testing.assert_close(wide_std[:, :3], normal_std[:, :3])
        torch.testing.assert_close(wide_std[0, 3].square() - normal_std[0, 3].square(), torch.tensor((.30 / .25) ** 2))
        widened, path, saved = sample(True)
        torch.testing.assert_close(saved, model.path_logp(image, state, path))
        torch.testing.assert_close(original[1], widened[1])
        assert original[0, 3] != widened[0, 3]
        torch.testing.assert_close(evaluation, sample(False)[0], atol=0., rtol=0.)


def test_gae_terminates_at_episode_boundaries():
    adv, returns = gae(np.array([.05, 1., -1.]), np.array([.3, .4, .2]),
                       np.array([False, True, True]))
    np.testing.assert_allclose(adv, [.6909, .6, -1.2])
    np.testing.assert_allclose(returns, [.9909, 1., -1.])


def test_drawn_lk_pairs_are_measured_displacements_and_preserve_the_initial_binding():
    rng = np.random.default_rng(71)
    image = rng.integers(0, 256, (160, 220, 3), dtype=np.uint8)
    original = np.array([102., 73.])
    tracker = LKTubeTracker(image, original, radius=22)
    shifted = cv2.warpAffine(image, np.float32([[1, 0, 3], [0, 1, -2]]), (220, 160))
    center = tracker.track(shifted)
    assert len(tracker.last_flow) >= 4
    np.testing.assert_allclose(np.median(np.diff(tracker.last_flow, axis=1)[:, 0], axis=0), [3., -2.], atol=.15)
    np.testing.assert_allclose(center, [105., 71.], atol=.15)
    np.testing.assert_equal(original, [102., 73.])


def test_rgb_opening_frame_places_the_registered_tcp_over_the_marked_cell():
    from scipy.spatial.transform import Rotation

    base = np.eye(4)
    base[:3,:3] = Rotation.from_euler("x", 1.1, degrees=True).as_matrix()
    flange = base.copy()
    flange[:3,:3] = base[:3,:3] @ np.diag([1., -1., -1.])
    flange[:3,3] = base[:3,:3] @ np.array([.21, -.03, .25])
    hole = np.array([.202, -.039, .045])
    K = np.array([[600., 0., 320.], [0., 600., 240.], [0., 0., 1.]])
    point = K @ (flange[:3,:3].T @ (hole-flange[:3,3]))
    delta = opening_frame_xy_mm(point[:2]/point[2], K, np.eye(4), flange, base, hole[2], .188)
    command = np.r_[np.array([.21, -.03]) + delta/1000., .188]
    tip = base[:3,:3] @ command + flange[:3,:3] @ VIAL_BOTTOM_TCP_M
    np.testing.assert_allclose(tip[:2], hole[:2], atol=1e-9)
