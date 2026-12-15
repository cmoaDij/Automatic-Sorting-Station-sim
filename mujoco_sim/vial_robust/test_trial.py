"""Small controls for registration, rigid resets and task-frame separation."""
import argparse
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .trial import World, Aim, fit_grid


def settings(**changes):
    cfg = dict(source="AA1", destination="BF6", tips="slim", hz=720, pick_mm=[0, 0],
               place_mm=[0, 0], axis_deg=0., tilt_deg=0., inset_mm=0., rack=None,
               register=False, fit_mm=None, seed=0)
    return argparse.Namespace(**(cfg | changes))


class Controls(unittest.TestCase):
    def test_planar_fit_and_common_error(self):
        nominal = np.array([[0., 0.], [.1, 0.], [.05, .02], [-.02, .1]])
        query = np.array([.035, .017])
        r = Rotation.from_euler("z", -3., degrees=True).as_matrix()[:2, :2]
        shift = np.array([.001, -.002])
        observed = nominal @ r.T + shift
        xy, angle = fit_grid(nominal, observed, query)
        np.testing.assert_allclose(xy, r @ query + shift)
        self.assertAlmostEqual(angle, -3.)
        common = np.array([-.0002, .00015])
        shifted, _ = fit_grid(nominal, observed + common, query)
        np.testing.assert_allclose(shifted - xy, common)

    def test_noiseless_fit_targets_real_mouth_and_preserves_inventory(self):
        s = World(settings(rack="A", rack_pose=[.1, -.1, .2], fit_mm=0.))
        s.reset("AA1", "BF6")
        self.assertEqual(s.verify_inventory(s.order), 199)
        self.assertEqual(s.registration["count"], 99)
        np.testing.assert_allclose(np.array(s.info["slots"]["AA1"]) + s.slim.offset, s.mouth("AA1")[0])
        np.testing.assert_allclose(s.relative("AA1")[0][:2], 0., atol=1e-15)

    def test_estimated_destination_does_not_move_judge(self):
        s = World(settings(place_mm=[.2, -.1], axis_deg=.25))
        s.reset("AA1", "BF6")
        center, axis = s.mouth("BF6")
        before = axis.copy()
        desired, frame = Aim(s).estimate("BF6")
        np.testing.assert_allclose(desired - center, [.0002, -.0001, 0.])
        self.assertAlmostEqual(frame[0, 2], np.sin(np.deg2rad(.25)))
        np.testing.assert_array_equal(center, s.mouth("BF6")[0])
        np.testing.assert_array_equal(s.mouth("BF6")[1], before)
        np.testing.assert_allclose(axis[:, 2], [0., 0., 1.])

    def test_tilted_foot_starts_loaded(self):
        s = World(settings(tilt_deg=.20))
        s.reset("AA1", "BF6")
        self.assertEqual(s.verify_inventory(s.order), 199)
        self.assertAlmostEqual(s.data.xmat[s.target, 2], np.sin(np.deg2rad(.20)))
        self.assertGreater(s.contacts.floor_n, 0.)


if __name__ == "__main__":
    unittest.main()
