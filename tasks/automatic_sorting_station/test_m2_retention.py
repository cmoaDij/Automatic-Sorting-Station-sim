import unittest

import numpy as np
from m2_guided_return import projected_margin, relieve_rim
from m2_retention import GripInterval, functional_drift, retained
from m2_slot_faces import immersed_margin


class RetentionTest(unittest.TestCase):
    def test_functional_check_only_separates_guided_rotation(self):
        sample, reference = self.trace()[:2]
        sample["tube_base_in_slot_mm"][2] = -1.0
        angle = 0.03
        sample["tube_quat_in_jaw_xyzw"] = [0, np.sin(angle / 2), 0, np.cos(angle / 2)]
        sample["tube_base_in_jaw_mm"] = [
            -43.6 * np.sin(angle), 0, 180 + 43.6 * (1 - np.cos(angle))
        ]
        self.assertAlmostEqual(functional_drift(sample, reference, 43.6), 0)
        sample["phase"] = "return"
        self.assertGreater(functional_drift(sample, reference, 43.6), 0.85)
        sample["phase"] = "lift"
        sample["tube_base_in_slot_mm"][2] = 0
        self.assertGreater(functional_drift(sample, reference, 43.6), 0.85)
        sample["tube_base_in_slot_mm"][2] = -1
        sample["tube_base_in_jaw_mm"][1] = 1
        self.assertGreater(functional_drift(sample, reference, 43.6), 0.85)

    def test_grip_impulse_with_partial_support_and_loss(self):
        check = GripInterval()
        self.assertTrue(check.supported(1, [0, 0], 0.03))
        self.assertTrue(check.supported(2, [0, 0.05], 0))
        self.assertTrue(check.supported(3, [0.05, 0.05], 0))
        self.assertTrue(check.supported(4, [0.05, 0.05], 0))
        for step in (5, 6, 7):
            self.assertTrue(check.supported(step, [0.04, 0.01], 0))
        self.assertFalse(check.supported(8, [0.04, 0.01], 0))
        self.assertFalse(check.supported(9, [0, 0], 0))

    def trace(self):
        return [
            {"physics_step": i * 4, "phase": phase, "finger_normal_N": [.64, .65],
                 "tube_base_in_flange_mm": [0., 0., 180.], "tube_base_in_jaw_mm": [0., 0., 180.],
                 "tube_quat_in_jaw_xyzw": [0., 0., 0., 1.], "tube_base_in_slot_mm": [0., 0., 6.]}
            for i, phase in enumerate(["lift", "hold", "hold", "return", "return"])
        ]

    def test_one_sided_force_and_temporary_loss(self):
        for i in (3, 4):
            with self.subTest(i=i):
                trace = self.trace()
                trace[i]["finger_normal_N"][1] = 1.04e-30
                result = retained(trace, .85, 43.6)
                self.assertTrue(result["held_at_apex"])
                self.assertFalse(result["held_to_release"])
                self.assertEqual(result["phases"]["return"]["first_weak_step"], i * 4)

    def test_rotation_on_loaded_fingers_and_common_slider_motion(self):
        trace = self.trace()
        trace[-1]["tube_base_in_flange_mm"][0] = 2.
        self.assertTrue(retained(trace, .85, 43.6)["held_to_release"])
        trace[-1]["tube_quat_in_jaw_xyzw"] = [0., np.sin(.02), 0., np.cos(.02)]
        self.assertFalse(retained(trace, .85, 43.6)["held_to_release"])

    def test_only_immersed_bands_contribute_to_wall_clearance(self):
        sections = np.array([[[0., .003], [.0061, .0059]], [[.0061, .0059], [.03045, .0059]]])
        walls = np.array([[-.0060475, -.0060475], [.0060475, .0060475]])
        def margin(z):
            return immersed_margin(np.array([0., 0., z]), np.array([0., 0., 1.]), .0286, walls, sections)
        self.assertIsNone(margin(.002))
        self.assertGreater(margin(-.001), .002)
        self.assertAlmostEqual(margin(-.0266), .0001475)

    def test_drift_on_lift_is_not_erased_by_regripping_at_the_apex(self):
        trace = self.trace()
        trace[0]["tube_base_in_jaw_mm"][0] = 1.12
        self.assertFalse(retained(trace, .85, 43.6)["held_at_apex"])

    def test_rim_relief_only_opposes_the_loaded_component_of_lean(self):
        sample = {
            "wall": [],
            "tube_base_in_slot_mm": [0.09, 0.06, -25],
            "tube_axis_in_slot": [0.001, -0.002, 1],
        }
        np.testing.assert_array_equal(relieve_rim(sample), [0, 0])
        sample["wall"] = [{"force_N": [-0.015, 0, 0.004]}]
        np.testing.assert_allclose(relieve_rim(sample), [-0.025, 0])
        sample["wall"] = [{"force_N": [0.015, 0, 0.004]}]
        np.testing.assert_array_equal(relieve_rim(sample), [0, 0])
        sample["wall"] = [{"force_N": [0, 0.015, 0.004]}]
        np.testing.assert_allclose(relieve_rim(sample), [0, 0.05])

    def test_projection_consumes_the_registered_side_clearance(self):
        bounds = np.array([[-.0060475] * 2, [.0060475] * 2])
        sample = {"tube_base_in_slot_mm": [0, 0, 7.4], "tube_axis_in_slot": [0, 0, 1]}
        self.assertAlmostEqual(projected_margin(sample, bounds, .0286, .0059), .0001475)
        angle = np.deg2rad(.30)
        sample["tube_axis_in_slot"] = [np.sin(angle), 0, np.cos(angle)]
        self.assertLess(projected_margin(sample, bounds, .0286, .0059), 0)
