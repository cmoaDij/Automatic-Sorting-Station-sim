"""Moving support geometry and PhysX contact indexing for passive starts."""

import unittest

import numpy as np
from m2_startup import gap_um, reactions
from scipy.spatial.transform import Rotation


class StartupTests(unittest.TestCase):
    def test_tilted_rim_crosses_even_when_center_is_above_the_moving_floor(self):
        rotation = Rotation.from_euler("zy", [70, 50], degrees=True)
        box = np.r_[[0.1, -0.2, 0.83], rotation.as_quat()]
        tilt = Rotation.from_euler("y", 0.01)
        center = box[:3] + rotation.apply([0.03, -0.01, 0.013417])
        vials = np.array(
            [np.r_[center, r.as_quat()] for r in (rotation, rotation * tilt)]
        )
        vertices = np.array([[0.00463, 0, 0], [-0.00463, 0, 0], [0.0059, 0, 0.0061]])
        gaps = gap_um(vials, np.stack([box, box]), vertices, np.full(2, 0.0134))
        np.testing.assert_allclose(gaps, [17, 17 - 4630 * np.sin(0.01)])

    def test_signed_forces_use_pre_step_rack_and_sensor_order(self):
        rot = Rotation.from_euler("x", 90, degrees=True)
        boxes = np.array(
            [np.r_[[0, 0, 0], rot.as_quat()], np.r_[[0, 0, 0], [0, 0, 0, 1]]]
        )
        # The second sensor owns two floor points and a remote wall point.
        raw = (
            np.array([[0.02], [-0.01], [3], [0.04], [0]]),
            np.array(
                [[0, -0.01, 0], [0, -0.01, 0], [0, -0.03, 0], [0, 0, 0.01], [0, 0, 0]]
            ),
            np.array([[0, -1, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, 0]]),
            np.array([[45], [46], [-500], [20], [0]]) * 1e-6,
            np.array([[1], [3]]),
            np.array([[3], [0]]),
        )
        loads, distances = reactions(
            raw, np.array([1, 0]), boxes, np.full(2, 0.01), np.full(2, 0.00018)
        )
        np.testing.assert_allclose(loads, [0.03, 0.04])
        np.testing.assert_allclose(distances, [45, 20])

    def test_no_contact_has_no_reported_separation(self):
        raw = (
            tuple(np.zeros((2, c)) for c in [1, 3, 3, 1]) + (np.zeros((1, 1), int),) * 2
        )
        self.assertEqual(
            reactions(
                raw,
                np.array([0]),
                np.array([[0, 0, 0, 0, 0, 0, 1]]),
                np.array([0.01]),
                np.array([0.00018]),
            ),
            ([0], [None]),
        )
