"""The insertion camera fit must follow the carried cylinder at an oblique wrist pose."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from m2_insertion_feedback import obstruction, visible_tube
from m2_insertion_plan import (
    choose_insertion,
    exposed_floor,
    fit_carried_tube,
    observed_wall_face,
    rate_limited_waypoints,
)
from m2_jaw import travel_samples
from m2_layout import CURRENT_SCENE, ROOT, SLOTS, positions, vision_geometry
from m2_slot_faces import box_local_bounds, lateral_separation, slot_faces
from motion import MotionError, transform
from pxr import Usd
from scipy.spatial.transform import Rotation
from simulation.config import ARM_SPEED_SCALE, INSERT_FEED_M_S


class InsertionObservationTest(unittest.TestCase):
    def test_scanner_dip_requires_the_entire_vial_to_clear_both_racks(self):
        angle = Rotation.from_euler("z", 90, degrees=True).as_quat()
        boxes = np.array([[0, 0, 0, 0, 0, 0, 1], [0.2, 0, 0, *angle]])
        rack = [[-0.06, -0.06], [0.06, 0.06]]
        bounds = np.array([rack, rack])
        profile = np.array([[[0.0, 0.0059], [0.047, 0.00605]]])
        base = np.array([0.1, 0.0, -0.04])
        for direction, near in ((1, 1), (-1, 0)):
            overlap = lateral_separation(base, [direction, 0, 0], profile, boxes, bounds)
            self.assertLess(overlap[near], 0)
            self.assertGreater(overlap[1 - near], 0)
        away = lateral_separation(base, [0, 0, 1], profile, boxes, bounds)
        np.testing.assert_allclose(away, [0.03395, 0.03395])

    def test_central_floor_patch_survives_partial_occlusion_but_not_an_occupied_cell(self):
        vision = SimpleNamespace(
            rack={"shaft_radius_m": .0059, "clear_width_m": .012095},
            K=np.array([[500., 0., 15.], [0., 500., 15.], [0., 0., 1.]]),
            flange_from_camera=np.eye(4),
        )
        flange = np.diag([1., -1., -1., 1.])
        flange[2, 3] = .1
        mouth, axes = np.zeros(3), np.eye(3)[:, :2]
        depth = np.full((31, 31), .08)
        self.assertEqual(exposed_floor(vision, depth, flange, mouth, axes, .0286), 0)
        depth[15, 15] = .1286
        self.assertEqual(exposed_floor(vision, depth, flange, mouth, axes, .0286), 0)
        depth[14:17, 14:17] = .1286
        self.assertGreater(exposed_floor(vision, depth, flange, mouth, axes, .0286), 0)

    def test_outer_row_seating_uses_the_shell_inner_face(self):
        stage = Usd.Stage.Open(str(CURRENT_SCENE))
        cells = positions(stage)
        rack = vision_geometry(stage)["rack"]
        for box, _, _, slot in (row for row in SLOTS if row[3] in {"F5", "K7"}):
            index = next(
                i for i, row in enumerate(SLOTS) if (row[0], row[3]) == (box, slot)
            )
            lo, hi = box_local_bounds(
                stage,
                ROOT + "/Box_" + box,
                cells[index],
                rack["clear_width_m"],
                rack["pitch_m"],
            )
            with self.subTest(box=box, slot=slot):
                np.testing.assert_allclose(1000 * lo, [-6.0475, -6.0475], atol=0.0001)
                np.testing.assert_allclose(
                    1000 * hi, [6.5475 if slot == "K7" else 6.0475, 6.0475], atol=0.0001
                )

    def test_contact_feed_distinguishes_sliding_from_stall_or_increasing_tilt(self):
        clearance = (0.012095 - 0.0118) / 2

        def observations(gaps, slopes):
            return [
                {
                    "optical": True,
                    "floor_gap_m": z,
                    "engagement_m": 0.0286 - z,
                    "tilt_tangent": t,
                }
                for z, t in zip(gaps, slopes, strict=True)
            ]

        self.assertIsNone(
            obstruction(observations([0.016, 0.014, 0.012], [0.011] * 3), clearance)
        )
        self.assertIsNone(
            obstruction(observations([0.0001] * 3, [0.01] * 3), clearance)
        )
        self.assertIn(
            "stopped", obstruction(observations([0.016] * 3, [0.01] * 3), clearance)
        )
        self.assertIn(
            "tilted",
            obstruction(
                observations([0.016, 0.014, 0.012], [0.01, 0.03, 0.05]), clearance
            ),
        )

    def test_occluded_corner_with_obstructed_loaded_start_does_not_move(self):
        collision = Mock(seated_depth_m=0.0286)
        collision.require_clear.side_effect = MotionError("tube against outer rim")
        q = np.zeros(6)
        plan = {"grasp_joints": q, "lift_joints": q, "closed_gap_m": 0.007}
        move = Mock()
        with TemporaryDirectory() as folder:
            agent = SimpleNamespace(
                model=SimpleNamespace(flange=lambda q: np.eye(4), opening=float),
                collision=collision,
                cell=np.zeros(3),
                anchor=np.zeros(3),
                axes=np.eye(3)[:, :2],
                registered_axes=np.eye(3)[:, :2],
                bias_m=np.zeros(2),
                vision=SimpleNamespace(rack={"pitch_m": 0.012545}),
                output=Path(folder),
            )
            with (
                patch("m2_insertion_plan.wrist_frame", return_value=(None, None)),
                patch(
                    "m2_insertion_plan.bounded_close_hint",
                    side_effect=MotionError("occluded"),
                ),
            ):
                route, decision = choose_insertion(agent, plan, q, move)
        self.assertIsNone(route)
        self.assertIn(
            "tube against outer rim", decision["views"][-1]["loaded_start_rejection"]
        )
        move.assert_not_called()

    def test_turn_keeps_original_joint_path_within_simulated_drive_speed(self):
        # Red F5's 90 degree turn originally saturated J6 before reaching the pocket.
        path = np.zeros((18, 6))
        path[:6, 5] = np.linspace(0, np.pi / 2, 6)
        path[6:, 5] = np.pi / 2
        path[6:, 1] = np.linspace(0.01, 0.12, 12)
        limits = np.full(6, 5.0)

        def peak(points):
            commands = np.vstack((points[0], list(travel_samples(points, 8, True))))
            return 240 * np.max(np.abs(np.diff(commands, axis=0)), axis=0)

        self.assertGreater(peak(path)[5], limits[5])
        timed = rate_limited_waypoints(path, limits)
        self.assertTrue(np.all(peak(timed) <= limits))
        for waypoint in path:
            self.assertTrue(np.any(np.all(timed == waypoint, axis=1)))

    def test_small_joint_changes_still_obey_insertion_feed(self):
        path = np.zeros((13, 6))
        path[:, 0] = np.linspace(0, 0.034, 13)
        tips = np.column_stack((path[:, 1], path[:, 2], -path[:, 0]))
        timed = rate_limited_waypoints(path, np.full(6, 5.0), tips)
        samples = np.vstack((timed[0], list(travel_samples(timed, 8, True))))
        self.assertLessEqual(
            240 * np.abs(np.diff(samples[:, 0])).max(),
            ARM_SPEED_SCALE * INSERT_FEED_M_S,
        )

    def test_visible_cad_wall_changes_with_camera_side_and_box_edge(self):
        stage = Usd.Stage.Open(str(CURRENT_SCENE))
        cells = positions(stage)
        axes = np.column_stack((cells[10] - cells[0], cells[1] - cells[0]))
        axes /= np.linalg.norm(axes, axis=0)
        rack = vision_geometry(stage)["rack"]
        for address, dim, side, local_mm in (
            ("F5", 1, 1, [6.0475, 6.4975]),
            ("K1", 1, 0, [-8.0475, -6.5475]),
        ):
            with self.subTest(address=address):
                i = next(
                    i
                    for i, row in enumerate(SLOTS)
                    if (row[0], row[3]) == ("A", address)
                )
                faces = slot_faces(
                    stage,
                    ROOT + "/Box_A",
                    cells[i],
                    axes,
                    rack["clear_width_m"],
                    rack["pitch_m"],
                )[dim][side]
                np.testing.assert_allclose(faces * 1000, local_mm)
                for camera, face in zip((-0.04, 0.04), faces, strict=True):
                    observed = cells[i] @ axes[:, dim] + face + 0.00002
                    match = observed_wall_face(
                        observed, cells[i] @ axes[:, dim] + camera, faces
                    )
                    self.assertAlmostEqual(
                        match["observed_world_coordinate_m"]
                        - match["matched_local_face_m"],
                        cells[i] @ axes[:, dim] + 0.00002,
                    )

    def test_fit_tilted_shaft_from_depth_and_cap(self):
        k = np.array([[450.0, 0.0, 160.0], [0.0, 450.0, 120.0], [0.0, 0.0, 1.0]])
        vision = SimpleNamespace(
            K=k, flange_from_camera=np.eye(4), rack={"shaft_radius_m": 0.0059}
        )
        flange = transform(
            Rotation.from_euler("xyz", [24, -35, 15], degrees=True).as_matrix(),
            [0.18, 0.0, 0.94],
        )
        tube_in_camera = transform(
            Rotation.from_euler("x", 139, degrees=True).as_matrix(), [0.0, 0.012, 0.146]
        )
        camera_from_tube = tube_in_camera[:3, :3]
        v, u = np.indices((240, 320))
        rays = (
            np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(k).T
        ) @ camera_from_tube
        origin = -tube_in_camera[:3, 3] @ camera_from_tube
        # Analytic camera intersections with the cylindrical body, cap and its flat annular top.
        img = np.zeros((240, 320, 3), np.uint8)
        depth = np.full(v.shape, np.inf)
        for radius, bottom, top, color in [
            (0.0059, 0.0061, 0.03045, (70, 70, 70)),
            (0.0045, 0.0305, 0.0436, (20, 20, 180)),
        ]:
            a = np.square(rays[..., :2]).sum(2)
            b = rays[..., :2] @ origin[:2]
            det = b * b - a * (origin[:2] @ origin[:2] - radius**2)
            t = (-b - np.sqrt(np.maximum(0, det))) / a
            z = origin[2] + t * rays[..., 2]
            active = (det > 0) & (t > 0) & (z >= bottom) & (z <= top) & (t < depth)
            depth[active] = t[active]
            img[active] = color
        t = (0.0436 - origin[2]) / rays[..., 2]
        radial = np.linalg.norm(origin[:2] + rays[..., :2] * t[..., None], axis=2)
        annulus = (radial < 0.0045) & (radial > 0.0032) & (t > 0) & (t < depth)
        depth[annulus] = t[annulus]
        img[annulus] = [20, 20, 180]
        target = flange @ tube_in_camera
        # A seated tube can expose only its red top. Its progress must remain
        # observable when the grey shaft disappears behind the surrounding stock.
        cap_depth = np.where(annulus, depth, np.inf)
        vision.rack["pitch_m"] = 0.012545
        cap_seed = target @ transform(np.eye(3), [0, 0, -0.001])
        cap_fit, source = visible_tube(vision, img, cap_depth, flange, cap_seed)
        self.assertEqual(source, "visible cap")
        np.testing.assert_allclose(cap_fit[:3, 3], target[:3, 3], atol=0.00013)
        seed = target @ transform(
            Rotation.from_euler("y", 3, degrees=True).as_matrix(),
            [0.0008, -0.0007, 0.0011],
        )
        fitted, _ = fit_carried_tube(vision, img, depth, flange, seed)
        np.testing.assert_allclose(fitted[:3, 3], target[:3, 3], atol=0.00013)
        np.testing.assert_allclose(fitted[:3, 2], target[:3, 2], atol=0.005)
        # The red box can tint every visible shaft pixel while its depth stays usable.
        img[(img == [70, 70, 70]).all(axis=2)] = [20, 20, 180]
        reflected, _ = fit_carried_tube(vision, img, depth, flange, seed)
        np.testing.assert_allclose(reflected[:3, 3], target[:3, 3], atol=0.00013)
        with self.assertRaises(MotionError):
            fit_carried_tube(vision, img, np.zeros_like(depth), flange, seed)
