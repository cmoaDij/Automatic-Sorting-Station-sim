"""Regress optical-frame projection, the six-millimetre bound and independent history resets."""

import unittest

import torch
from m2_observation import TargetObservation


class ObservationTest(unittest.TestCase):
    def setUp(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cam = torch.eye(4, device=self.device).repeat(2, 1, 1)
        self.ids = torch.arange(2, device=self.device)
        self.point = torch.tensor(
            [[0.0, 0.0, 1.0], [0.01, 0.0, 1.0]], device=self.device
        )
        self.teach = torch.tensor([[32.0, 32.0], [32.0, 32.0]], device=self.device)
        self.bias = torch.zeros((2, 2), device=self.device)
        self.rgb = torch.zeros((2, 64, 64, 3), device=self.device, dtype=torch.uint8)
        self.obs = TargetObservation(
            [[100, 0, 32], [0, 100, 32], [0, 0, 1]],
            self.cam[0],
            2,
            self.device,
            side=32,
        )
        self.obs.reset(self.ids, self.cam, self.point, self.teach, self.bias)

    def test_motion_and_lane_reset(self):
        first, uv, visible = self.obs.observe(self.rgb, self.cam)
        torch.testing.assert_close(
            uv, self.teach + torch.tensor([[0.0, 0.0], [1.0, 0.0]], device=self.device)
        )
        self.assertTrue(visible.all())
        torch.testing.assert_close(first[:, :4], first[:, 4:])
        self.rgb.fill_(255)
        self.obs.reset(
            self.ids[:1], self.cam[:1], self.point[:1], self.teach[:1], self.bias[:1]
        )
        self.cam[1, 0, 3] = 0.04
        second, uv, _ = self.obs.observe(self.rgb, self.cam)
        self.assertEqual(29.0, uv[1, 0].item())
        torch.testing.assert_close(second[0, :4], second[0, 4:])
        torch.testing.assert_close(second[1, :4], first[1, 4:])

    def test_hidden_targets_and_radial_bias(self):
        self.obs.observe(self.rgb, self.cam)
        self.obs.invalidate(0)
        self.cam[1, 2, 3] = 2.0
        frames, _, visible = self.obs.observe(self.rgb, self.cam)
        self.assertFalse(visible.any())
        self.assertFalse(frames[:, 7].any())
        self.assertFalse(frames[0, 3].any())
        with self.assertRaises(ValueError):
            self.obs.reset(
                self.ids, self.cam, self.point, self.teach, self.bias + 0.005
            )


if __name__ == "__main__":
    unittest.main()
