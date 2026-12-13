"""Rigid frame and symmetry checks for the deterministic K-row maneuver."""

import unittest

import numpy as np
from m2_guide_exit import GuideExit, compensate_lateral_drift
from m2_guided_return import (
    guided_turn,
    level_feed,
    measured_plan,
    projected_margin,
    smooth_alignment,
    tapered_projection,
)
from scipy.spatial.transform import Rotation


class Cartesian:
    """Use six Cartesian coordinates to isolate the requested rigid transforms."""

    @staticmethod
    def flange(q):
        pose = np.eye(4)
        pose[:3, 3] = q[:3]
        pose[:3, :3] = Rotation.from_rotvec(q[3:]).as_matrix()
        return pose

    @staticmethod
    def solve(position, orientation, seed):
        return np.r_[position, Rotation.from_matrix(orientation).as_rotvec()]


class GuideExitTest(unittest.TestCase):
    def setUp(self):
        self.model = Cartesian()
        self.straight = np.zeros((19, 6))
        self.straight[:, 2] = 0.16 + np.arange(19) * 0.002
        self.spec = GuideExit(
            np.array([0.5, 3**0.5 / 2, 0]),
            np.array([0.0, 0.0, -0.118]),
            0.021,
            0.00024,
            0.013,
        )

    def test_vertical_slide_uses_the_full_swept_profile(self):
        from m2_layout import CURRENT_SCENE, shaft_radius
        from m2_slot_faces import first_shaft_height, vial_profile
        from pxr import Usd

        stage = Usd.Stage.Open(str(CURRENT_SCENE))
        shape = vial_profile(stage, stage.GetPrimAtPath("/World/Tubes/Rack_A_R01_C01"))
        self.assertAlmostEqual(first_shaft_height(shape, shaft_radius(stage)), .0061)
        bounds = np.array([[-6.0475, -6.0475], [6.5475, 6.0475]]) * .001
        sample = {
            "tube_base_in_slot_mm": [-.16462253, .08956416, -12.2005],
            "tube_axis_in_slot": [.00383475992, -.00215277707, .999990330037],
        }
        self.assertLess(projected_margin(sample, bounds, .0286, shaft_radius(stage)), 0)
        gap = tapered_projection(sample, bounds, .0286, shape)
        self.assertAlmostEqual(gap * 1e6, 6.313, places=2)
        # A 10-micron additional shift really crosses the guide at this angle.
        sample["tube_base_in_slot_mm"][0] -= .010
        self.assertLess(tapered_projection(sample, bounds, .0286, shape), 0)
        # An outward lean can contact the mouth above the current insertion.
        sample["tube_base_in_slot_mm"] = [0., 0., -12.]
        sample["tube_axis_in_slot"] = Rotation.from_rotvec([.007, 0, 0]).apply([0, 0, 1])
        self.assertLess(tapered_projection(sample, bounds, .0286, shape), 0)

    def test_taper_entry_rotates_only_after_the_widest_ring_arrives(self):
        rack = Rotation.from_euler("zyx", [34, 2, -1], degrees=True).as_matrix()
        center = np.array([.13, .2, .9])
        base = center + rack @ np.array([-.00052, .00043, .00744])
        axis = rack @ Rotation.from_euler("y", 2.37, degrees=True).apply([0, 0, 1])
        wrist = np.r_[base + [.01, -.02, .16], [.1, .2, 0.]]
        initial = self.model.flange(wrist)
        held = initial[:3, :3].T @ (base - initial[:3, 3])
        direction = initial[:3, :3].T @ axis
        section = .0061
        commands = guided_turn(self.model, wrist, rack, base, axis, center, section, 50, 32)
        poses = np.array([self.model.flange(q) for q in commands])
        rings = poses[:, :3, :3] @ (held + section * direction) + poses[:, :3, 3]
        np.testing.assert_allclose(poses[:50, :3, :3] @ direction, np.tile(axis, (50, 1)))
        local = (rings[49:] - center) @ rack
        np.testing.assert_allclose(local[:, :2], 0., atol=1e-14)
        self.assertAlmostEqual(local[0, 2], 0.)
        self.assertTrue(np.all(np.diff(local[:, 2]) < 0))
        self.assertAlmostEqual(local[-1, 2], -section)
        np.testing.assert_allclose(poses[-1, :3, :3] @ direction, rack[:, 2])

    def test_prelevel_preserves_ring_path_and_does_not_add_tilt(self):
        rack = Rotation.from_euler("z", -90, degrees=True).as_matrix()
        center = np.array([.1, .2, .3])
        base = center + np.array([-.00043, .00052, .020])
        axis = rack @ Rotation.from_euler("y", 3.11, degrees=True).apply([0, 0, 1])
        wrist = np.r_[base + [.01, -.02, .16], [0., 0., 0.]]
        args = self.model, wrist, rack, base, axis, center, .0061, 89, 32
        original = guided_turn(*args)
        np.testing.assert_array_equal(original, guided_turn(*args, approach_angle_rad=np.deg2rad(3.2)))
        target = np.deg2rad(2.399)
        adjusted = guided_turn(*args, approach_angle_rad=target)
        ring = np.r_[base - wrist[:3] + .0061 * axis, 1.]
        first, second = [np.array([self.model.flange(q) for q in route]) for route in (original, adjusted)]
        np.testing.assert_allclose(first @ ring, second @ ring, atol=1e-14)
        view = (second[:, :3, :3] @ axis) @ rack
        angles = np.arctan2(np.linalg.norm(view[:, :2], axis=1), view[:, 2])
        self.assertTrue(np.all(np.diff(angles) <= 0))
        self.assertAlmostEqual(angles[88], target)
        self.assertAlmostEqual(angles[-1], 0.)

    def test_feed_levels_about_the_immersed_axis_with_an_offset_wrist(self):
        angle = np.deg2rad(0.55233)
        axis = Rotation.from_rotvec([0, angle, 0]).apply([0, 0, 1])
        held = np.eye(4)
        held[:3, 3] = [0.013, -0.009, -0.158]
        entry = {
            "tube_base_in_slot_mm": [0., 0., -26.56],
            "tube_axis_in_slot": axis,
            "gap_um": 2000.,
        }
        wrist = np.array([.162, -.029, .122, 0, angle, 0])
        original = np.tile(wrist, (26, 1))
        leveled = level_feed(self.model, original, entry, held, np.eye(3), 28.6, 25)
        before = self.model.flange(wrist) @ held
        after = self.model.flange(leveled[-1]) @ held
        np.testing.assert_allclose(after[:3, 2], [0, 0, 1], atol=1e-14)
        middle = np.array([0., 0., .01328, 1.])
        np.testing.assert_allclose((before @ middle)[:2], (after @ middle)[:2])
        self.assertAlmostEqual(before[2, 3] - after[2, 3], 0.00004)
        np.testing.assert_array_equal(leveled[-1], leveled[-2])

    def test_leveling_keeps_the_first_full_ring_in_place_laterally(self):
        from m2_layout import CURRENT_SCENE, shaft_radius
        from m2_slot_faces import first_shaft_height, vial_profile
        from pxr import Usd

        stage = Usd.Stage.Open(str(CURRENT_SCENE))
        shape = vial_profile(stage, stage.GetPrimAtPath("/World/Tubes/Rack_A_R01_C01"))
        h = first_shaft_height(shape, shaft_radius(stage))
        tilt = np.array([.005403, .009638, 0.])
        wrist = np.r_[.162, -.029, .122, tilt]
        held = np.eye(4)
        held[:3, 3] = [.013, -.009, -.158]
        start = self.model.flange(wrist) @ held
        entry = {
            "tube_base_in_slot_mm": [-.20016, .14240, -26.54928],
            "tube_axis_in_slot": start[:3, 2],
            "gap_um": 1999.57,
        }
        goals = np.tile(wrist, (55, 1))
        goals[:, 2] -= np.linspace(0, .002, len(goals))
        adjusted = level_feed(self.model, goals, entry, held, np.eye(3), 28.6, 25, pivot_mm=h * 1000)
        points = np.array([self.model.flange(q) @ held for q in adjusted])
        ring = np.array([0., 0., h, 1.])
        np.testing.assert_allclose((points @ ring)[:, :2], np.tile((start @ ring)[:2], (55, 1)))
        np.testing.assert_allclose(points[24, :3, 2], [0, 0, 1], atol=1e-14)

    def test_transverse_feed_does_not_command_extra_travel_along_the_pinch(self):
        # Use a non-axis-aligned closure and a rotated receiver. This checks
        # only the arm target. A vial in contact need not follow that target.
        frame = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        wrist = np.r_[.15, -.03, .16, 0., 0., np.pi / 6]
        path = np.tile(wrist, (55, 1))
        path[:, 2] -= np.linspace(0, .002, len(path))
        entry = {
            "tube_base_in_slot_mm": [-.141, .086, -26.6],
            "tube_axis_in_slot": [0., 0., 1.],
            "gap_um": 2000.,
        }
        args = self.model, path, entry, np.eye(4), frame, 28.6, 25
        shifted = level_feed(*args, pivot_mm=6.1, center_transverse=True)
        displacement = (shifted[:, :3] - path[:, :3]) @ frame
        pinch = frame.T @ self.model.flange(wrist)[:3, 0]
        np.testing.assert_allclose(displacement @ pinch, 0., atol=1e-14)
        np.testing.assert_allclose(displacement[:, 2], 0., atol=1e-14)
        transverse = np.cross([0., 0., 1.], pinch)
        residual = np.array([-.141, .086, 0.]) + displacement[24:] * 1000
        np.testing.assert_allclose(residual @ transverse, 0., atol=1e-12)

    def test_alignment_retains_motion_time_and_removes_joint_speed_jumps(self):
        # A quadratic inverse-kinematics curve exposes the velocity jumps
        # made by linear interpolation at the interior waypoints.
        u = np.linspace(0, 1, 9)
        curve = np.column_stack((u, u**2))
        path = smooth_alignment(curve, 120)
        self.assertEqual(path.shape, (120, 2))
        np.testing.assert_array_equal(path[-1], curve[-1])
        np.testing.assert_allclose(path[59], curve[4])
        np.testing.assert_allclose(path[:, 0]**2, path[:, 1], atol=1e-14)
        self.assertTrue(np.all(np.diff(path[:, 0]) > 0))
        linear = np.interp(path[:, 0], u, curve[:, 1])
        self.assertLess(
            np.max(abs(np.diff(path[:, 1], n=2))), np.max(abs(np.diff(linear, n=2)))
        )

    def test_return_turn_keeps_foot_on_axis_before_vertical_release(self):
        grasp = np.array([-0.006, 0.032, -0.158])
        base = np.array([0.03, 0.06, 0.020])
        center = np.array([0.16, 0.09, 0.0])
        depth = 0.0286
        bias = np.array([-0.00025, -0.00025])
        q = np.r_[base - grasp, np.zeros(3)]
        row = {"lift_joints": q.tolist(), "pregrasp_joints": q.tolist()}
        sample = {
            "tube_base_in_flange_mm": (1000 * grasp).tolist(),
            "tube_axis_in_slot": [0.0, 0.0, 1.0],
            "tube_base_in_slot_mm": (1000 * base).tolist(),
            "tube_quat_in_flange_xyzw": [0.0, 0.0, 0.0, 1.0],
        }
        for yaw in (-45, 45):
            plan = measured_plan(
                self.model,
                row,
                sample,
                base,
                center,
                np.eye(3),
                bias,
                depth,
                yaw_deg=yaw,
                turn_height=0.0063,
            )
            held = np.array(plan["measured_held_at_commanded_flange"])
            frames = np.array(
                [self.model.flange(a) @ held for a in plan["return_path"]]
            )
            np.testing.assert_allclose(
                frames[-55:-6, :3, 3] - center,
                np.tile(np.r_[bias, 0.0063 - depth], (49, 1)),
                atol=1e-12,
            )
            np.testing.assert_allclose(
                frames[-1, :3, 3] - center, np.r_[bias, 0.002 - depth], atol=1e-12
            )
            np.testing.assert_allclose(
                frames[-1, :3, :3],
                Rotation.from_euler("z", yaw, degrees=True).as_matrix(),
                atol=1e-12,
            )
            np.testing.assert_allclose(
                plan["withdrawal"][:55], plan["return_path"][-1:-56:-1]
            )
            self.assertTrue(np.all(np.diff(np.array(plan["withdrawal"])[:7, 2]) > 0))

    def test_guided_foot_and_released_pinch(self):
        path = self.spec.lift(self.model, self.straight, np.zeros(3), np.eye(3))
        np.testing.assert_array_equal(path[:8], self.straight[:8])
        for i in (8, 9, 13, 15):
            frame = self.model.flange(path[i])
            foot = frame[:3, 3] - frame[:3, 2] * 0.16
            np.testing.assert_allclose(
                foot, [0 if i < 10 else 0.00024, 0, i * 0.002], atol=1e-12
            )
        before, after = map(self.model.flange, path[[15, -1]])
        pivot = np.r_[self.spec.pinch_in_flange_m, 1.0]
        np.testing.assert_allclose(
            after @ pivot - before @ pivot, [0, 0, 0.006, 0], atol=1e-12
        )
        np.testing.assert_allclose(
            path[-1, 3:],
            self.spec.axis_in_rack * (self.spec.lean_rad + self.spec.follow_rad),
            atol=1e-12,
        )

    def test_late_follow_preserves_the_contact_line_and_earlier_lift(self):
        path = self.spec.lift(self.model, self.straight, np.zeros(3), np.eye(3))
        fixed = self.spec.follow_residual(self.model, path, np.eye(3), 0.004)
        np.testing.assert_array_equal(fixed[:17], path[:17])
        pivot = np.r_[self.spec.pinch_in_flange_m, 1.0]
        for j in (17, 18):
            before = self.model.flange(path[j])
            after = self.model.flange(fixed[j])
            np.testing.assert_allclose(before @ pivot, after @ pivot, atol=1e-12)
            relative = Rotation.from_matrix(after[:3, :3] @ before[:3, :3].T)
            np.testing.assert_allclose(
                relative.as_rotvec(),
                self.spec.axis_in_rack * 0.002 * (j - 16),
                atol=1e-12,
            )

    def test_lateral_correction_tracks_the_rack_and_leaves_the_exit_unchanged(self):
        frame = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        path = compensate_lateral_drift(self.model, self.straight, frame, [0.0001, 0.0])
        np.testing.assert_array_equal(path[0], self.straight[0])
        np.testing.assert_array_equal(path[12:], self.straight[12:])
        np.testing.assert_array_equal(path[:, 2:], self.straight[:, 2:])
        np.testing.assert_allclose(path[[3, 6, 9], 1], [0.00005, 0.0001, 0.00005])

    def test_reflection_preserves_rack_outward_motion(self):
        # For the opposite side the local tool X points along rack Y.
        self.straight[:, 5] = np.pi / 2
        self.spec.pinch_in_flange_m[0] = 0.0065
        left = self.spec.lift(self.model, self.straight, np.zeros(3), np.eye(3))
        right = self.spec.mirrored().lift(
            self.model, self.straight, np.zeros(3), np.eye(3)
        )
        for a, b in zip(left, right, strict=True):
            expected = (
                np.diag([1, -1, 1, 1]) @ self.model.flange(a) @ np.diag([-1, 1, 1, 1])
            )
            np.testing.assert_allclose(self.model.flange(b), expected, atol=1e-12)

    def test_wrong_lift_geometry(self):
        with self.assertRaises(ValueError):
            self.spec.lift(self.model, self.straight[:-1], np.zeros(3), np.eye(3))
