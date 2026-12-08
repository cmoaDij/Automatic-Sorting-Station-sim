"""Public image association, contour rendering and loss behavior for circle PPO."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from station_geometry import apply
from station_vision import Keyframe
from vial_learning.goal_pick_deploy import bounded_command, free_command, relative_attitude
from vial_learning.goal_pick_policy import ColorGraspPolicy, FreeColorGraspPolicy, FreeGraspPolicy, GraspPolicy
from vial_learning.lk_circle import CirclePick, GripReleased, TrackingLost
from vial_learning.rgb_circle import RgbCirclePick, rgb_history
from vision import WristVision


class TubeFixture:
    patch = WristVision.patch
    tube_center = WristVision.tube_center

    def __init__(self):
        self.resolution = (280, 200)
        self.K = np.array([[400., 0., 140.], [0., 400., 100.], [0., 0., 1.]])
        self.flange_from_camera = np.eye(4)
        self.rack = dict(clear_width_m=.012095, pitch_m=.012545, tube_top_m=.015)
        self.flange = np.diag([1., -1., -1., 1.])
        self.flange[2, 3] = .095

    def project(self, points, flange):
        p = apply(np.linalg.inv(flange), points) @ self.K.T
        return p[:, :2] / p[:, 2:]

    def frame(self, x, stamp, hidden=False):
        bgr = np.full((200, 280, 3), 22, np.uint8)
        for center in [(x + 62, 100)] + ([] if hidden else [(x, 100)]):
            cv2.circle(bgr, center, 26, (30, 35, 205), -1, cv2.LINE_AA)
            cv2.circle(bgr, center, 18, (20, 20, 55), -1, cv2.LINE_AA)
            cv2.circle(bgr, (center[0]+1, center[1]-19), 2, (80, 87, 235), -1)
            for dx, dy in [(-8, -7), (5, -9), (7, 6), (-7, 8)]:
                x0, y0 = center[0] + dx, center[1] + dy
                cv2.rectangle(bgr, (x0, y0), (x0 + 2, y0 + 2), (75, 81, 135), -1)
        return Keyframe(bgr, np.full(bgr.shape[:2], .080, np.float32), self.flange.copy(), stamp)


class CircleSensorTests(unittest.TestCase):
    def setUp(self):
        self.vision = TubeFixture()
        self.marker = CirclePick(self.vision, np.eye(4), 'K8', [0., 0., .04], initial_circle=(138., 100., 25.))

    def test_first_prompt_only_and_current_rim_controls_both_channels(self):
        for stamp, x in enumerate([138, 141, 144, 147, 150]):
            frame = self.vision.frame(x, stamp)
            rgb, state, _, track = self.marker.observe(frame, .013, 0., .013)
            self.assertEqual(track['binding'], 'lk_circle')
            self.assertLess(np.linalg.norm(np.asarray(track['target_px']) - [x, 100]), 1.6)
            self.assertAlmostEqual(state[0] * .012545, (x - 140) * .08 / 400, delta=.00035)
            self.assertEqual(rgb.shape, (60, 80, 3))
            self.assertEqual(len(track['circle_px']), 48)
            # An address change after initialization must have no effect on either channel.
            self.marker.rim[:2] = [2., -1.]
        self.assertEqual(self.marker.seeds, 1)
        self.assertEqual(self.marker.flow_updates, 4)
        self.assertIsNone(self.marker.prompt)
        self.marker.push(frame, .013, 0.)
        self.assertEqual(self.marker.frames, 5)
        with self.assertRaises(TrackingLost):
            self.marker.push(self.vision.frame(150, 2), .013, 0.)

    def test_disappearing_cap_does_not_rebind_to_visible_neighbor(self):
        self.marker.push(self.vision.frame(138, 0), .013, 0.)
        with self.assertRaises(TrackingLost):
            self.marker.push(self.vision.frame(138, 1, hidden=True), .013, 0.)
        self.assertIsNone(self.marker.circle)
        with self.assertRaises(TrackingLost):
            self.marker.push(self.vision.frame(138, 1, hidden=True), .013, 0.)
        with self.assertRaises(TrackingLost):
            self.marker.push(self.vision.frame(138, 2), .013, 0.)
        moved = self.vision.frame(138, 3)
        moved.world_from_flange[:3, :3] = moved.world_from_flange[:3, :3] @ Rotation.from_rotvec([0., 0., .1]).as_matrix()
        with self.assertRaises(TrackingLost):
            self.marker.reacquire(moved, .013, 0.)
        self.marker.reacquire(self.vision.frame(138, 3), .013, 0.)
        self.assertEqual(self.marker.reacquisitions, 1)
        self.assertEqual(self.marker.seeds, 1)

    def test_hidden_aligned_command_holds_horizontal_position(self):
        flange = self.vision.flange.copy()
        flange[2, 3] = .21
        point, _ = bounded_command([1., -1., 2, 0], flange, .175, np.eye(4), lateral=False)
        np.testing.assert_allclose(point[:2], flange[:2, 3])

    def test_a_dropped_tube_never_reuses_pregrasp_flow_features(self):
        self.marker.push(self.vision.frame(138, 0), .013, 0.)
        self.marker.circle, self.marker.binding = None, 'held'
        self.marker.push(self.vision.frame(138, 1), .006, 0.)
        self.marker.push(self.vision.frame(138, 2), .006, .4)
        self.marker.push(self.vision.frame(138, 3), .008, 0.)
        with self.assertRaises(GripReleased):
            self.marker.push(self.vision.frame(138, 4), .008, 0.)
        with self.assertRaises(GripReleased):
            self.marker.reacquire(self.vision.frame(138, 5), .013, 0.)
        self.assertIsNone(self.marker.circle)


class AttitudeComparisonTests(unittest.TestCase):
    def test_image_actor_has_no_robot_state_input_even_through_training_api(self):
        frame = np.zeros((60, 80, 3), dtype=np.uint8)
        frame[40:43, 42:45, 1] = 230
        images = torch.from_numpy(np.stack((rgb_history(None, frame), rgb_history(frame, frame))))
        for cls, action_width in ((ColorGraspPolicy, 4), (FreeColorGraspPolicy, 7)):
            actor = cls().eval()
            measurements = torch.randn(2, actor.public_dim)
            expected, _ = actor.action(images, measurements, True)
            torch.testing.assert_close(actor(images), expected)
            torch.testing.assert_close(actor.action(images, measurements * 20., True)[0], expected)
            frozen = torch.jit.freeze(torch.jit.trace(actor, (images[:1],)))
            self.assertEqual([p.name for p in frozen.forward.schema.arguments[1:]], ['rgb'])
            self.assertEqual(tuple(frozen(images).shape), (2, action_width))

    def test_color_tracker_never_reads_the_depth_field(self):
        class ColorFrame:
            @property
            def depth_m(self):
                raise AssertionError("A color-only observer accessed depth.")

        vision = TubeFixture()
        markers = [RgbCirclePick(vision, np.eye(4), 'K8', [0., 0., .04], initial_circle=(138., 100., 25.))
                   for _ in range(2)]
        for stamp, x in enumerate((138, 141, 144)):
            raw = vision.frame(x, stamp)
            frame = ColorFrame()
            frame.bgr, frame.world_from_flange, frame.captured_at = raw.bgr, raw.world_from_flange, stamp
            outputs = [m.observe(frame, gap, force, gap)[0] for m, (gap, force) in zip(markers, ((.013, 0.), (.007, .2)))]
            np.testing.assert_array_equal(outputs[0], outputs[1])
            self.assertLess(np.linalg.norm(markers[0].last_visible_pixel - [x, 100]), 2.)

    def test_green_scene_objects_do_not_create_a_prompt(self):
        vision = TubeFixture()
        marker = RgbCirclePick(vision, np.eye(4), 'K8', [0., 0., .04], initial_circle=(138., 100., 25.))
        frame = vision.frame(138, 0)
        frame.bgr[5:45, 210:265] = (54, 170, 76)
        rgb, _, _, _ = marker.observe(frame, .013, 0., .013)
        model = ColorGraspPolicy()
        def green_feature(rgb):
            return model.color_features(torch.from_numpy(rgb_history(None, rgb)[None]))[0][0]
        self.assertEqual(float(green_feature(rgb)[3]), 1.)
        self.assertLess(abs(float(green_feature(rgb)[0])), .06)
        marker.circle, marker.binding = None, 'visually_occluded'
        rgb, _, _, _ = marker.observe(frame, .013, 0., .013)
        self.assertEqual(float(green_feature(rgb)[3]), 0.)
        np.testing.assert_array_equal(frame.bgr[8, 220], [54, 170, 76])

    def test_optional_corner_refresh_preserves_current_rim_tracks(self):
        vision = TubeFixture()
        marker = RgbCirclePick(vision, np.eye(4), 'K8', [0., 0., .04], initial_circle=(138., 100., 25.))
        for t in range(7):
            marker.push(vision.frame(138 + t, t), .013, 0.)
        with patch('cv2.goodFeaturesToTrack', return_value=None):
            marker.push(vision.frame(145, 7), .013, 0.)
            self.assertEqual(marker.binding, 'lk_circle')
            self.assertGreaterEqual(len(marker.tracker.points), 4)
            self.assertEqual(marker.seeds, 1)
            fresh = RgbCirclePick(vision, np.eye(4), 'K8', [0., 0., .04], initial_circle=(138., 100., 25.))
            with self.assertRaises(TrackingLost):
                fresh.push(vision.frame(138, 0), .013, 0.)

    def test_shared_initialization_and_joint_ppo_likelihood(self):
        torch.manual_seed(601217)
        upright = GraspPolicy()
        torch.manual_seed(601217)
        free = FreeGraspPolicy()
        for key, tensor in upright.state_dict().items():
            self.assertTrue(torch.equal(tensor, free.state_dict()[key]))
        image = torch.zeros(4, 60, 80, 3, dtype=torch.uint8)
        state = torch.zeros(4, 12)
        action, logp = free.action(image, state, False)
        self.assertEqual(action.shape, (4, 7))
        self.assertTrue((action[:, 4:].abs().sum(0) > 0.).all())
        replayed, _ = free.replay(image, state, action)
        torch.testing.assert_close(replayed, logp)
        basic, _ = upright.replay(image, state[:, :9], action[:, :4])
        torch.testing.assert_close(logp - basic, free.angular(image, state).log_prob(action[:, 4:]).sum(1))
        torch.testing.assert_close(free(image, state), free.action(image, state, True)[0])
        torch.testing.assert_close(free(image, state)[:, :4], upright(image, state[:, :9]))

    def test_precision_exploration_replays_the_sampled_density(self):
        images = torch.randint(255, (4, 60, 160, 3), dtype=torch.uint8)
        scales = torch.tensor([[.2], [1.], [.2], [1.]])
        for actor in (ColorGraspPolicy(), FreeColorGraspPolicy()):
            state = torch.zeros(4, actor.public_dim)
            action, logp = actor.action(images, state, False, scales)
            restored, _ = actor.replay(images, state, action, scales)
            torch.testing.assert_close(restored, logp)
            for i in range(len(action)):
                replay, _ = actor.replay(images[i:i+1], state[i:i+1], action[i:i+1], float(scales[i, 0]))
                torch.testing.assert_close(replay, logp[i:i+1], atol=5e-5, rtol=1e-5)
            torch.testing.assert_close(actor.action(images, state, True, scales)[0], actor(images))

    def test_rotation_about_fingertip_preserves_the_requested_pickup(self):
        flange = np.eye(4)
        flange[:3, :3] = Rotation.from_euler('x', np.pi).as_matrix()
        flange[2, 3] = .205
        pivot = np.array([.007, -.002, .06])
        action = [.2, -.25, 0, 2, .45, -.2, .32]
        point, rotation, width = free_command(action, flange, .204, np.eye(4), pivot)
        fixed_point, fixed_width = bounded_command(action[:4], flange, .204, np.eye(4))
        self.assertEqual(width, fixed_width)
        np.testing.assert_allclose(point + rotation @ pivot, fixed_point + flange[:3, :3] @ pivot)
        pose = flange.copy()
        pose[:3, :3] = rotation
        np.testing.assert_allclose(relative_attitude(np.zeros(9), flange[:3, :3], pose)[-3:], action[-3:], atol=1e-7)


if __name__ == '__main__':
    unittest.main()
