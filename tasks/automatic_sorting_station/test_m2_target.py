"""Regress bounded pixel projection and address retention across a blocked view."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
from m2_target_check import constrain_bias
from perception.active_target import ViewBlocked, acquire_target
from station_geometry import MotionError


class TargetTest(unittest.TestCase):
    def test_existing_error_and_shared_multi_view_bound(self):
        k = np.diag([1000.0, 1000.0, 1.0])
        axes = np.eye(3)[None, :, :2]
        center = np.array([[0.0, 0.0, 1.0]])
        views = np.tile(np.eye(4), (2, 1, 1, 1))
        views[1, 0, 2, 3] = -0.5
        estimated = center + [0.003, 0.0, 0.0]

        def limit(request, at=estimated):
            return constrain_bias(
                k, views, center, axes, 0.012, at, axes, np.array([request])
            )

        limited, admitted = limit([0.005, 0])
        self.assertTrue(admitted[0])
        np.testing.assert_allclose(limited[0], [0.003 - 0.000501 * 1.5, 0])
        np.testing.assert_allclose(limit([-0.005, 0])[0], [[-0.005, 0]])
        self.assertFalse(limit([-0.005, 0], center + [0.007, 0, 0])[1][0])

    def test_reobserve_preserves_world_hint(self):
        vision = Mock(rack={"pitch_m": 0.012545})
        vision.project.side_effect = lambda points, f: points[:, :2] - f[:2, 3]
        anchor, hint = np.array([0.02, 0.03, 1.0]), np.array([0.025, 0.03, 1.0])
        axes = np.eye(3)[:, :2]
        flange = np.eye(4)
        capture = lambda: (None, None, flange.copy())

        def move(point):
            flange[:3, 3] = point

        with patch(
            "perception.active_target.fit_target",
            side_effect=[MotionError("occluded"), anchor],
        ) as fit:
            r = acquire_target(vision, anchor, hint, axes, True, capture, move)
        self.assertTrue(r.acquired)
        self.assertEqual(len(r.evidence), 2)
        self.assertGreater(flange[2, 3], 0)
        for call in fit.call_args_list:
            np.testing.assert_array_equal(call.args[5], hint)
        blocked = Mock(side_effect=ViewBlocked("no reachable view"))
        with patch(
            "perception.active_target.fit_target", side_effect=MotionError("occupied")
        ):
            r = acquire_target(vision, anchor, hint, axes, True, capture, blocked)
        self.assertFalse(r.acquired)
        np.testing.assert_array_equal(r.point, hint)
        with (
            patch(
                "perception.active_target.fit_target",
                side_effect=MotionError("occluded"),
            ),
            self.assertRaisesRegex(MotionError, "motor"),
        ):
            acquire_target(
                vision,
                anchor,
                hint,
                axes,
                True,
                capture,
                Mock(side_effect=MotionError("motor")),
            )


if __name__ == "__main__":
    unittest.main()
