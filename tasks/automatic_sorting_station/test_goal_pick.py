"""Public marker coordinates, PPO replay and phase-free control contracts."""

import unittest
from unittest.mock import Mock
from types import SimpleNamespace

import numpy as np
import torch

from vial_learning.goal_pick_observation import MarkedPick
from vial_learning.goal_pick_deploy import bounded_command
from vial_learning.goal_pick_policy import GAP_M, HEIGHT_M, JUDGE_DIM, PUBLIC_DIM, GraspPolicy, command


class MarkedPickupTests(unittest.TestCase):
    def test_actor_replay_and_privileged_value_are_separate(self):
        torch.manual_seed(51)
        model = GraspPolicy().eval()
        rgb = torch.zeros((6, 60, 80, 3), dtype=torch.uint8)
        state = torch.randn(6, PUBLIC_DIM)
        act, logp = model.action(rgb, state, False)
        replay, _ = model.replay(rgb, state, act)
        torch.testing.assert_close(replay, logp)
        before = model.action(rgb, state, True)[0]
        model.value(state, torch.randn(6, JUDGE_DIM)).sum().backward()
        self.assertTrue(all(p.grad is None for p in model.actor.parameters()))
        torch.testing.assert_close(model.action(rgb, state, True)[0], before)

    def test_all_height_width_combinations_are_available_from_the_same_observation(self):
        for z, height in enumerate(HEIGHT_M):
            for w, gap in enumerate(GAP_M):
                point, width = command([0., 0., z, w], [.4, .5, .7], .6)
                np.testing.assert_allclose(point, [.4, .5, .6 + height])
                self.assertEqual(width, gap)

    def test_obscured_marker_remains_bound_to_its_instructed_cell(self):
        vision = Mock()
        vision.rack = dict(clear_width_m=.012095, pitch_m=.012545, tube_top_m=.015)
        vision.flange_from_camera = np.eye(4)
        vision.K = np.eye(3)
        bgr = np.zeros((60, 80, 3), dtype=np.uint8)
        flange = np.eye(4)
        flange[2, 3] = .3
        vision.project.return_value = np.array([[40., 30.]])
        frame = SimpleNamespace(bgr=bgr, world_from_flange=flange)
        offsets = []
        for slot in ("K8", "K9"):
            marker = MarkedPick(vision, np.eye(4), slot, np.zeros(3))
            _, state, _, _ = marker.observe(frame, .007, .5, .0059)
            self.assertEqual(state[6], 0.)
            offsets.append(state[:2])
        np.testing.assert_allclose(offsets[1] - offsets[0], [0., 1.], atol=1e-6)

    def test_lift_stop_requires_public_grip_and_measured_height(self):
        vision = Mock()
        vision.rack = dict(clear_width_m=.012095, pitch_m=.012545, tube_top_m=.015)
        marker = MarkedPick(vision, np.eye(4), "K8", np.zeros(3))
        flange = np.eye(4)
        flange[2, 3] = .015 - .0035 + .052
        self.assertTrue(marker.at_lift_height(flange, .007, .4))
        self.assertFalse(marker.at_lift_height(flange, .007, 0.))
        flange[2, 3] -= .014
        self.assertFalse(marker.at_lift_height(flange, .007, .4))

    def test_public_height_bound_retains_base_horizontal_coordinates(self):
        base = np.eye(4)
        a = .14
        base[:3, :3] = [[1., 0., 0.], [0., np.cos(a), -np.sin(a)], [0., np.sin(a), np.cos(a)]]
        flange = np.eye(4)
        point, _ = bounded_command([0., 0., 0., 1.], flange, .16, base)
        np.testing.assert_allclose((base[:3, :3] @ point)[:2], (base[:3, :3] @ [0., 0., .16])[:2])
        self.assertAlmostEqual((base[:3, :3] @ point)[2], .177)


if __name__ == "__main__":
    unittest.main()
