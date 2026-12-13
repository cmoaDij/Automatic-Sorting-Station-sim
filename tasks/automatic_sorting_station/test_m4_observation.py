"""Check that actor history resets and optical offsets do not leak across rollout lanes."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from m4_curriculum import digest
from m4_observation import ActorObservation, PolicyInput
from m4_switch import MidpointSwitch, PairObservation, tensor_sha256
from m4_switch_run import case_input


class ActorObservationTest(unittest.TestCase):
    def setUp(self):
        self.kinematics = torch.eye(4).repeat(2, 1, 1)
        self.target = torch.tensor([[0.0, 0.0, 0.1]]).repeat(2, 1)
        self.teach = torch.tensor([[32.0, 32.0]]).repeat(2, 1)
        self.bias = torch.tensor([[0.004, 0.0], [0.0, 0.0]])
        self.ids = torch.arange(2)
        self.rgb = torch.ones((2, 64, 64, 3), dtype=torch.uint8)
        self.actor = ActorObservation(
            [[100, 0, 32], [0, 100, 32], [0, 0, 1]],
            torch.eye(4),
            2,
            "cpu",
            side=32,
        )
        self.actor.set_orders(
            self.ids, self.kinematics, self.target, self.teach, self.bias
        )

    def observe(self, values, ids=None):
        selected = slice(None) if ids is None else ids
        q = torch.tensor(values)[:, None].expand(-1, 6)
        return self.actor.observe(
            self.rgb[selected],
            self.kinematics[selected],
            q,
            q + 1,
            q + 2,
            q[:, :2] + 3,
            q[:, 0] + 4,
            ids=ids,
        )

    def test_projection_and_partial_reset(self):
        first = self.observe([0.0, 1.0])
        torch.testing.assert_close(
            first.pixel_error, torch.tensor([[4.0 / 32, 0], [0, 0]])
        )
        self.assertEqual((2, 8, 32, 32), first.images.shape)
        self.assertTrue(self.actor.visible.all())
        self.assertEqual(1.0, first.images[0, 7, 16, 20])
        torch.testing.assert_close(first.history[:, 0], first.history[:, -1])
        torch.testing.assert_close(
            first.history[0, -1],
            torch.tensor([0.0] * 6 + [1.0] * 6 + [2.0] * 6 + [3.0] * 2 + [4.0]),
        )

        lane = self.ids[:1]
        self.actor.reset_history(lane)
        self.rgb.fill_(255)
        reset = self.observe([2.0], ids=lane)
        torch.testing.assert_close(reset.images[:, :4], reset.images[:, 4:])
        torch.testing.assert_close(reset.history[:, 0], reset.history[:, -1])
        next_step = self.observe([3.0, 4.0])
        torch.testing.assert_close(next_step.images[0, :4], reset.images[0, 4:])
        torch.testing.assert_close(next_step.images[1, :4], first.images[1, 4:])
        torch.testing.assert_close(next_step.history[1, :3], first.history[1, 1:])


class MidpointSwitchTest(unittest.TestCase):
    def test_alternate_midpoint_requires_its_scheduled_development_case(self):
        pair = ["B/G2", "B/G3"]
        plan = {"pair": pair}
        row = {"panel": "switch", "skill": "pick", "split": "development", "target": pair[1],
               "midpoint": pair, "qualification": {"plan_sha256": digest(plan)}}
        options = SimpleNamespace(case_id="right", case_file=None, target=None)
        with patch("m4_switch_run.select_case", return_value=row):
            self.assertEqual(case_input(options, plan), (row, "B/G3"))
            row["split"] = "sealed"
            with self.assertRaisesRegex(ValueError, "does not qualify"):
                case_input(options, plan)
        options.case_id = None
        with self.assertRaisesRegex(ValueError, "scheduled development"):
            case_input(options, plan)

    def test_pickup_switch_common_frame_preserves_both_live_targets_and_feedback(self):
        images = torch.zeros((2, 8, 8, 8))
        images[0, [3, 7], 3, 2] = 1
        images[1, [3, 7], 3, 5] = 1
        history = torch.zeros((2, 4, 21))
        error = torch.zeros((2, 2))
        original = PolicyInput(images, history, error)
        public = tensor_sha256(images[0, [0, 1, 2, 4, 5, 6]], history[0], error[0])
        heatmaps = tuple(tensor_sha256(row[[3, 7]]) for row in images)
        sample = PairObservation(original, torch.eye(4), "physical", "approach", public, heatmaps)
        switch = MidpointSwitch.__new__(MidpointSwitch)
        switch.pending = sample

        common = images.clone()
        common[:, [0, 4], 0, 0] = 0.5
        for mismatch in (PolicyInput(common, history + 1, error), PolicyInput(common * 0.5, history, error)):
            with self.assertRaisesRegex(ValueError, "heatmaps or encoder feedback"):
                switch.use_common_observation(sample, mismatch)

        shared = switch.use_common_observation(sample, PolicyInput(common, history, error))
        assert switch.pending is shared
        assert shared.initial_state_sha256 == sample.initial_state_sha256
        assert shared.approach_sha256 == sample.approach_sha256
        assert shared.initial_heatmap_sha256 == heatmaps
        assert shared.initial_public_without_heatmap_sha256 != public

if __name__ == "__main__":
    unittest.main()
