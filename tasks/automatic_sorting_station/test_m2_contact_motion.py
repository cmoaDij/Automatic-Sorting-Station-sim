"""Controls for the single-station force schedule and supported release."""

import unittest
from types import SimpleNamespace

import numpy as np
from m2_contact_motion import (
    RISE_COMMANDS,
    SliderProgram,
    centered_efforts,
    departure_effort,
    loaded_foot_support,
    pickup_commands,
    pitch_departure,
    projected_foot_drop,
    release_in_guide,
    released_support,
    releasing_on_floor,
    safe_increment,
    source_rail_contact,
    stationary_foot_clearance,
    supported,
    terminal_result,
    unloaded_outline_event,
)
from m2_jaw import PaddedJaw
from m2_retention import MIN_FINGER_NORMAL_N


class ContactMotionTest(unittest.TestCase):
    def setUp(self):
        self.jaw = PaddedJaw(0.007, 1.5, 0.00085, None, 30, True, 6)
        self.route = {
            "entry_gap_m": 0.011,
            "closed_gap_m": 0.007,
            "pickup_effort_limit_n": 0.06,
            "hold_N": 0.085,
            "air_N": 0.067,
            "lift_during_close": [0.2, 0.5],
            "descent": [[0.0] * 6] * 13,
            "lift": [[0.002 * i] * 6 for i in range(19)],
        }

    def test_rail_touch_is_local_to_loaded_vertical_departure(self):
        # The A/A10 direct order's first step after the hold.
        contact = {"point_mm": [-6.541, 0.010, 13.607], "separation_um": 6.639}
        observed = {
            "phase": "transport",
            "tube_base_in_slot_mm": [-0.695, 0.007, 7.456],
            "source_side_only": True,
            "finger_normal_N": [0.15078, 0.15804],
            "wall": [contact],
        }
        self.assertTrue(source_rail_contact(observed, 1))
        self.assertTrue(source_rail_contact(observed, RISE_COMMANDS))
        self.assertFalse(source_rail_contact(observed, 0))
        self.assertFalse(source_rail_contact(observed, RISE_COMMANDS + 1))
        for change in (
            {"phase": "return"},
            {"source_side_only": False},
            {"finger_normal_N": [0.15, 0.0]},
            {"tube_base_in_slot_mm": [0, 0, -1]},
            {"wall": []},
            {"wall": [contact | {"point_mm": [1, 1, -1]}]},
            {"wall": [contact, contact | {"separation_um": -0.01}]},
        ):
            self.assertFalse(source_rail_contact(observed | change, 1))

    def test_release_outer_frame_then_restore_lateral_grip(self):
        segment = {"depart_N": 0.105, "restore_after": 28, "commands": range(140)}
        loads = [departure_effort(self.jaw, segment, 0.125, t) for t in range(1, 141)]
        np.testing.assert_allclose(loads[11:28], 0.105)
        self.assertTrue(np.all(np.diff(loads[:12]) < 0))
        self.assertTrue(np.all(np.diff(loads[27:40]) > 0))
        np.testing.assert_allclose(loads[39:], 0.125)
        with self.assertRaises(ValueError):
            departure_effort(self.jaw, segment | {"restore_after": 130}, 0.125, 1)

    def test_airborne_effort_change_tracks_the_turn(self):
        segment = {"depart_N": 0.067, "change_after": 52, "commands": range(82)}
        loads = [departure_effort(self.jaw, segment, 0.085, t) for t in range(1, 83)]
        np.testing.assert_array_equal(loads[:52], 0.085)
        self.assertTrue(np.all(np.diff(loads[51:64]) < 0))
        np.testing.assert_allclose(loads[63:], 0.067)
        for change in ({"change_after": 71}, {"restore_after": 63}):
            with self.assertRaises(ValueError):
                departure_effort(self.jaw, segment | change, 0.085, 1)

    def test_staged_closure_and_carry(self):
        model = SimpleNamespace(padded_jaw=self.jaw, opening=lambda gap: gap)
        commands = list(pickup_commands(model, self.route, "cpu"))
        self.assertEqual(sum(c[-1] for c in commands), 1140)
        close = [c for c in commands if c[0] == "closure" and c[-1] == 4]
        self.assertEqual(len(close), 60)
        self.assertTrue(all(c[3] == 0.06 for c in close[:17]))
        self.assertTrue(all(c[3] == 0.085 for c in close[29:]))
        self.assertTrue(np.all(np.diff([c[2].item() for c in close]) <= 0))
        self.assertAlmostEqual(close[11][1][0].item(), 0.0)
        self.assertAlmostEqual(close[-1][1][0].item(), 0.001)
        self.assertAlmostEqual(close[-1][2].item(), 0.007)
        lift = [c for c in commands if c[0] == "lift"]
        self.assertEqual(lift[35][3], 0.085)
        self.assertEqual(lift[47][3], 0.067)
        self.assertEqual(sum(c[-1] for c in commands if c[0] == "hold"), 240)

    def test_increase_effort_only_at_corner_turn(self):
        model = SimpleNamespace(padded_jaw=self.jaw, opening=lambda gap: gap)
        row = self.route | {"air_after": 51, "air_N": 0.15}
        commands = list(pickup_commands(model, row, "cpu"))
        effort = [c[3] for c in commands if c[0] == "lift"]
        np.testing.assert_allclose(effort[:51], 0.085)
        self.assertTrue(np.all(np.diff(effort[50:63]) > 0))
        np.testing.assert_allclose(effort[62:], 0.15)
        with self.assertRaises(ValueError):
            list(pickup_commands(model, row | {"air_after": 61}, "cpu"))

    def test_late_reload_does_not_change_pinch_or_guide_exit(self):
        model = SimpleNamespace(padded_jaw=self.jaw, opening=lambda gap: gap)
        original = list(pickup_commands(model, self.route, "cpu"))
        staged = list(pickup_commands(model, self.route | {"reload_N": 0.65}, "cpu"))
        for before, after in zip(original, staged, strict=True):
            np.testing.assert_array_equal(before[1], after[1])
            self.assertEqual(before[2], after[2])
            if after[0] in ("closure", "settle", "descent"):
                self.assertEqual(before[3], after[3])
        forces = [c[3] for c in staged if c[0] == "lift"]
        self.assertEqual(forces[:48], [c[3] for c in original if c[0] == "lift"][:48])
        self.assertTrue(np.all(np.diff(forces[47:60]) > 0))
        np.testing.assert_allclose(forces[59:], 0.65)
        self.assertTrue(all(c[3] == 0.65 for c in staged if c[0] == "hold"))
        with self.assertRaises(ValueError):
            list(pickup_commands(model, self.route | {"reload_N": 6.1}, "cpu"))

    def test_loaded_overlap_retains_every_width_and_lift_target(self):
        model = SimpleNamespace(padded_jaw=self.jaw, opening=lambda gap: gap)
        route = self.route.copy()
        del route["lift_during_close"]
        before = list(pickup_commands(model, route, "cpu"))
        after = list(pickup_commands(model, route | {"lift_at_load": True}, "cpu"))
        self.assertEqual(sum(c[-1] for c in after), 960)
        self.assertEqual(
            [c[2].item() for c in after[:110]], [c[2].item() for c in before[:110]]
        )
        for phase in ("lift", "hold"):
            changed = [c for c in after if c[0] == phase]
            original = [c for c in before if c[0] == phase]
            for a, b in zip(changed, original, strict=True):
                np.testing.assert_array_equal(a[1].numpy(), b[1].numpy())
                self.assertEqual(a[3:], b[3:])
        with self.assertRaises(ValueError):
            list(pickup_commands(model, self.route | {"lift_at_load": True}, "cpu"))

    def test_clear_caps_before_traversing_one_pitch(self):
        def flange(q):
            frame = np.eye(4)
            frame[:3, 3] = q[:3]
            return frame

        model = SimpleNamespace(
            flange=flange,
            solve=lambda pos, rotation, q: np.r_[pos, q[3:]],
        )
        pitch = 0.012545
        start = np.array([0.15, -0.1, 0.9, 1, 2, 3])
        travel = pitch_departure(model, start, pitch, [3, -4]) - start
        self.assertEqual(travel.shape, (140, 6))
        np.testing.assert_allclose(travel[:28, :2], 0)
        np.testing.assert_allclose(travel[27:, 2], pitch)
        np.testing.assert_allclose(travel[-1, :2], pitch * np.array([0.6, -0.8]))
        np.testing.assert_allclose(travel[:, 3:], 0)

    def test_overlap_departs_from_the_loaded_offset(self):
        model = SimpleNamespace(padded_jaw=self.jaw, opening=lambda gap: gap)
        correction = np.zeros((60, 6))
        correction[13:, 0] = 0.0001
        route = self.route | {"correction_rad": correction, "lift_at_load": True}
        del route["lift_during_close"]
        route["lift"] = np.array(route["lift"])
        route["lift"][1:, 0] += 0.0001
        commands = list(pickup_commands(model, route, "cpu"))
        first = next(i for i, c in enumerate(commands) if c[0] == "lift")
        for _, q, *_ in commands[first - 1 : first + 2]:
            self.assertAlmostEqual(float(q[0] - q[1]), 0.0001)
        correction[-1, 0] = 0
        with self.assertRaises(ValueError):
            list(pickup_commands(model, route, "cpu"))

    def test_corrected_targets_rejoin_the_lead(self):
        model = SimpleNamespace(padded_jaw=self.jaw, opening=lambda gap: gap)
        correction = np.zeros((60, 6))
        correction[20, 2] = 0.0001
        original = list(pickup_commands(model, self.route, "cpu"))
        corrected = list(
            pickup_commands(model, self.route | {"correction_rad": correction}, "cpu")
        )
        changed = [
            i
            for i, (a, b) in enumerate(zip(original, corrected, strict=True))
            if not np.array_equal(a[1], b[1])
        ]
        self.assertEqual(len(changed), 1)
        self.assertEqual(corrected[changed[0]][0], "closure")
        correction[-1, 2] = 0.0001
        with self.assertRaises(ValueError):
            list(
                pickup_commands(
                    model, self.route | {"correction_rad": correction}, "cpu"
                )
            )

    def test_force_bounds_and_midpoint_sign(self):
        for change in (
            {"hold_N": 10},
            {"air_N": -1},
            {"ramp_ticks": [12, 12]},
            {"air_N": float("nan")},
            {"center_after": 903},
            {"center_after": 904, "air_N": 0.02},
        ):
            with self.assertRaises(ValueError):
                SliderProgram.for_route(self.jaw, self.route | change)
        a, b = centered_efforts(0.067, [0.003, -0.002], [0.0, 0.0], 0.025)
        self.assertGreater(a, b)
        self.assertAlmostEqual(a + b, 0.134)
        self.assertGreaterEqual(b, MIN_FINGER_NORMAL_N)

    def test_metered_width_anchors(self):
        model = SimpleNamespace(padded_jaw=self.jaw, opening=lambda gap: gap)
        route = self.route | {"contact_widths_m": [0.0102975, 0.010183]}
        widths = [
            cmd[2].item()
            for cmd in pickup_commands(model, route, "cpu")
            if cmd[0] == "closure" and cmd[-1] == 4
        ]
        np.testing.assert_allclose(
            np.array(widths)[[15, 29, 59]], [0.0102975, 0.010183, 0.007]
        )
        self.assertTrue(np.all(np.diff(widths) <= 0))

    def test_predicted_drop_preserves_rest_offset(self):
        def flange(q):
            frame = np.eye(4)
            frame[2, 3] = q[0]
            return frame

        model = SimpleNamespace(flange=flange)
        sample = {
            "actual_q": [0.0],
            "tube_base_in_flange_mm": [0.0, 0.0, 160.0],
            "gap_um": 26.0,
        }
        self.assertTrue(safe_increment(model, sample, [-6.0e-6], 0.0059))
        self.assertFalse(safe_increment(model, sample, [-10.0e-6], 0.0059))

    def test_stationary_goal_respects_both_shapes(self):
        from scipy.spatial.transform import Rotation

        def flange(q):
            tf = np.eye(4)
            tf[2, 3] = q[0]
            return tf

        quat = Rotation.from_rotvec([0, 0.01, 0]).as_quat()
        sample = {"actual_q": [0.0], "tube_base_in_flange_mm": [0, 0, 0],
                  "gap_um": 19.4, "tube_quat_in_flange_xyzw": quat,
                  "tube_quat_in_slot_xyzw": quat}
        foot = np.array([[0.004, 0., 0.], [-0.004, 0., 0.]])
        hull = np.array([[0.0016, 0., 0.]])
        up = np.array([0., 0., 1.])
        arm = SimpleNamespace(flange=flange)
        self.assertTrue(stationary_foot_clearance(arm, sample, [-9e-6], foot, hull, up)["clear"])
        self.assertFalse(stationary_foot_clearance(arm, sample, [-20e-6], foot, hull, up)["clear"])
        self.assertFalse(stationary_foot_clearance(arm, sample, [-9e-6], foot, foot, up)["clear"])

    def test_drop_uses_the_live_plane_and_every_foot_vertex(self):
        from scipy.spatial.transform import Rotation

        def flange(q):
            tf = np.eye(4)
            tf[:3, :3] = Rotation.from_rotvec(q[3:]).as_matrix()
            tf[:3, 3] = q[:3]
            return tf

        model = SimpleNamespace(flange=flange)
        sample = {"actual_q": np.zeros(6), "tube_base_in_flange_mm": [0, 0, 0],
                  "tube_quat_in_flange_xyzw": [0, 0, 0, 1]}
        foot = np.array([[0.005, 0, 0], [-0.005, 0, 0]])
        up = np.array([0., 0., 1.])
        goal = np.array([0.0001, 0., -6e-6, 0., 0., 0.])
        self.assertAlmostEqual(projected_foot_drop(model, sample, goal, foot, up), 6e-6, places=11)
        goal[4] = .001
        self.assertAlmostEqual(projected_foot_drop(model, sample, goal, foot, up),
                               6e-6 + .005 * np.sin(.001), places=11)
        goal[4] *= -1
        self.assertAlmostEqual(projected_foot_drop(model, sample, goal, foot, up),
                               6e-6 + .005 * np.sin(.001), places=11)
        tilted = np.array([1., 0., 1.]) / np.sqrt(2)
        self.assertEqual(projected_foot_drop(model, sample, goal, foot, tilted), 0.)

    def test_release_transient_requires_prior_support_and_seated_position(self):
        seated = {
            "floor_normal_N": 0.061781,
            "gap_um": 30.096,
            "tube_base_in_slot_mm": [-0.02949, -0.00032, -28.56525],
            "immersed_wall_clearance_mm": 0.1195,
            "tube_axis_in_slot": [0, 0, 1],
        }
        opening = seated | {
            "phase": "opening",
            "floor_normal_N": 0,
            "gap_um": 21.787,
            "tube_base_in_slot_mm": [0.01604, -0.02791, -28.57161],
        }
        self.assertTrue(releasing_on_floor(opening, seated, 28.6))
        self.assertFalse(releasing_on_floor(opening, opening, 28.6))
        for change in (
            {"phase": "lift"},
            {"phase": "return"},
            {"phase": "open_hold"},
            {"phase": "terminal"},
            {"gap_um": -0.001},
            {"gap_um": 48.0},
            {"tube_base_in_slot_mm": [0, 0, -28.54]},
            {"immersed_wall_clearance_mm": -0.0001},
        ):
            self.assertFalse(releasing_on_floor(opening | change, seated, 28.6))

    def test_rebound_can_be_observed_but_is_not_support(self):
        seated = {
            "floor_normal_N": 0.05455,
            "gap_um": 23.59,
            "tube_base_in_slot_mm": [0.0, 0.0, -28.57],
            "tube_axis_in_slot": [0.0, 0.0, 1.0],
            "immersed_wall_clearance_mm": 0.12,
        }
        event = seated | {
            "phase": "opening",
            "floor_normal_N": 0.0,
            "gap_um": 56.27,
            "tube_base_in_slot_mm": [0.0, 0.0, -28.54157],
        }
        self.assertFalse(supported(event, 28.6))
        self.assertFalse(releasing_on_floor(event, seated, 28.6))
        self.assertTrue(release_in_guide(event, seated, 28.6, 44.0, 0.85))
        self.assertFalse(release_in_guide(event, event, 28.6, 44.0, 0.85))
        for change in (
            {"phase": "feed"},
            {"phase": "withdraw"},
            {"phase": "lift"},
            {"gap_um": -0.001},
            {"immersed_wall_clearance_mm": -0.001},
            {"tube_base_in_slot_mm": [0.0, 0.0, -27.0]},
            {"tube_axis_in_slot": [0.03, 0.0, 0.99955]},
        ):
            self.assertFalse(release_in_guide(event | change, seated, 28.6, 44.0, 0.85))

    def test_unloaded_roll_requires_a_clear_native_foot_and_a_strict_recovery(self):
        seat = {
            "floor_normal_N": 0.0213,
            "gap_um": 26.903,
            "tube_base_in_slot_mm": [-0.047, -0.084, -28.5644],
            "tube_axis_in_slot": [-0.0016, -0.00094, 0.999998],
            "immersed_wall_clearance_mm": 0.036,
        }
        event = seat | {
            "phase": "open_hold",
            "gap_um": -0.237,
            "floor_separation_um": 17.005,
            "tube_base_in_slot_mm": [-0.044, -0.079, -28.5821],
            "floor_normal_N": 0.03431,
            "finger_normal_N": [0., 0.],
        }
        self.assertTrue(unloaded_outline_event(event, seat, 28.6, 17.079))
        self.assertFalse(supported(event, 28.6))
        self.assertFalse(unloaded_outline_event(event, event, 28.6, 17.079))
        for gap in (-0.01, 0., 48.):
            self.assertFalse(unloaded_outline_event(event, seat, 28.6, gap))
        for change in (
            {"finger_normal_N": [0., 0.00001]}, {"floor_normal_N": 0},
            {"floor_separation_um": -0.001}, {"immersed_wall_clearance_mm": -0.001},
            {"phase": "lift"}, {"phase": "closure"}, {"phase": "feed"},
            {"phase": "withdraw"}, {"phase": "terminal"},
        ):
            self.assertFalse(unloaded_outline_event(event | change, seat, 28.6, 17.079))

    def test_loaded_edge_can_start_unloading_but_cannot_qualify_a_seat(self):
        sample = {
            "phase": "loaded",
            "floor_normal_N": 0.01343,
            "finger_normal_N": [0.0958, 0.1101],
            "gap_um": 21.47,
            "tube_base_in_slot_mm": [-0.511, 0.548, -28.533902],
            "tube_axis_in_slot": [0.006559, -0.007065, 0.99995354],
            "immersed_wall_clearance_mm": 0.143,
        }
        full = [sample] * 60
        self.assertTrue(loaded_foot_support(full, 28.6, 0.0059))
        self.assertFalse(supported(sample, 28.6))
        self.assertFalse(loaded_foot_support(full[:-1], 28.6, 0.0059))
        for change in (
            {"phase": "feed"},
            {"floor_normal_N": 0},
            {"finger_normal_N": [0.0, 0.11]},
            {"gap_um": -0.001},
            {"gap_um": 48},
            {"tube_axis_in_slot": [0.0, 0.0, 1.0]},
            {"immersed_wall_clearance_mm": -0.001},
        ):
            changed = full[:20] + [sample | change] + full[21:]
            self.assertFalse(loaded_foot_support(changed, 28.6, 0.0059))
        observed = sample | {"confirmed_foot_dwell": True}
        self.assertFalse(supported(observed, 28.6))
        clear = sample | {
            "phase": "opening",
            "finger_normal_N": [0., 0.],
            "tube_base_in_slot_mm": [-0.022, 0.123, -28.58205],
            "gap_um": 1.07,
        }
        roll = clear | {"gap_um": -0.819, "floor_separation_um": 16.800}
        self.assertIsNone(released_support(None, roll, 28.6))
        recovered = released_support(None, clear, 28.6)
        self.assertIs(recovered, clear)
        self.assertIs(released_support(recovered, roll, 28.6), clear)
        self.assertFalse(unloaded_outline_event(roll, observed, 28.6, 16.85))
        self.assertFalse(unloaded_outline_event(roll, sample, 28.6, 16.85, released=recovered))
        self.assertTrue(unloaded_outline_event(roll, observed, 28.6, 16.85, released=recovered))
        self.assertFalse(unloaded_outline_event(roll, observed, 28.6, -0.01, released=recovered))
        for change in (
            {"phase": "withdraw"}, {"floor_normal_N": 0.},
            {"finger_normal_N": [0., 0.002]}, {"gap_um": 58.},
        ):
            self.assertIsNone(released_support(recovered, clear | change, 28.6))
        bounds = np.array([[-0.0065475, -0.0060475], [0.0060475, 0.0065475]])
        self.assertFalse(
            terminal_result([observed] * 20, 43.6, 0.0059, bounds, 28.6)["passed"]
        )

    def test_support_and_motion(self):
        sample = {
            "floor_normal_N": 0.034,
            "gap_um": 17,
            "tube_base_in_slot_mm": [0, 0, -28.583],
            "immersed_wall_clearance_mm": 0.1475,
            "tube_axis_in_slot": [0, 0, 1],
        }
        self.assertTrue(supported(sample, 28.6))
        for key, value in (
            ("gap_um", -0.001),
            ("floor_normal_N", 0),
            ("immersed_wall_clearance_mm", -0.0001),
        ):
            self.assertFalse(supported(sample | {key: value}, 28.6))
        bounds = np.array([[-0.0060475] * 2, [0.0060475] * 2])
        for last, ok in (
            (sample, True),
            (sample | {"floor_normal_N": 0}, False),
            (sample | {"tube_base_in_slot_mm": [0.05, 0, -28.583]}, False),
        ):
            result = terminal_result([sample] * 19 + [last], 43.6, 0.0059, bounds, 28.6)
            self.assertEqual(ok, result["passed"])


class GuideClearanceTest(unittest.TestCase):
    def test_only_immersed_part_of_tilted_rim_can_hit_divider(self):
        from m2_shaft_clearance import clipped_profile_margin
        from m2_slot_faces import immersed_margin
        from scipy.spatial.transform import Rotation

        bands = np.array([[[2.2, 5.29], [6.1, 5.9]], [[6.1, 5.9], [30.45, 5.9]]]) * 0.001
        bounds = np.array([[-6.0475, -6.0475], [6.5475, 6.0475]]) * 0.001
        base = np.array([-0.327283, 0.207011, -6.094146]) * 0.001
        axis = np.array([0.028858768, -0.016420533, 0.999448617])
        rot = Rotation.align_vectors(axis[None], [[0, 0, 1]])[0].as_matrix()
        self.assertLess(immersed_margin(base, axis, 0.0286, bounds, bands), 0)
        self.assertGreater(clipped_profile_margin(base, rot, 0.0286, bounds, bands), 0)
        # Lowering the same ring below the mouth exposes its leftmost edge.
        base[2] -= 0.001
        self.assertLess(clipped_profile_margin(base, rot, 0.0286, bounds, bands), 0)
        base[2] = 0.001
        self.assertIsNone(clipped_profile_margin(base, rot, 0.0286, bounds, bands))

    def test_cooked_rings_can_be_unordered_and_have_an_extra_long_corner(self):
        from m2_shaft_clearance import ShaftPrism

        ring = [[0, -1], [1.2, 0], [0, 1], [-1, 0]]
        vertices = [[x, y, z] for x, y in ring for z in (1, -1)]
        local = np.diag([0.001, 0.001, 0.001, 1.0])
        local[2, 3] = 0.004
        shape = {"vertices": vertices, "local": local}
        hull = ShaftPrism.from_cooked(shape)
        walls = np.array([[-0.0011] * 2, [0.0011] * 2])
        self.assertIsNone(hull.margin([0, 0, -0.002], np.eye(3), 0.004, walls))
        self.assertAlmostEqual(
            hull.margin([0, 0, -0.004], np.eye(3), 0.004, walls), -0.0001
        )
        vertices[0][0] += 1
        with self.assertRaisesRegex(ValueError, "not a prism"):
            ShaftPrism.from_cooked(shape)

    def test_clipped_prism_and_complete_exit(self):
        from m2_shaft_clearance import ShaftPrism

        ring = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        points = np.column_stack([np.tile(ring, (2, 1)), np.repeat([0.0, 3.0], 4)])
        shaft = ShaftPrism(points)
        bounds = (np.array([-2.0, -2.0]), np.array([2.0, 2.0]))
        self.assertAlmostEqual(shaft.margin([0.75, 0, -2], np.eye(3), 1, bounds), 0.25)
        self.assertAlmostEqual(shaft.margin([-1.1, 0, -2], np.eye(3), 1, bounds), -0.1)
        self.assertIsNone(shaft.margin([0, 0, 0.1], np.eye(3), 1, bounds))
        self.assertIsNone(shaft.margin([0, 0, -5], np.eye(3), 1, bounds))
        # The 45 degree yaw exposes a corner beyond the nominal flat-face radius.
        angle = np.pi / 4
        yaw = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0.0, 0.0, 1.0],
            ]
        )
        self.assertAlmostEqual(
            shaft.margin([0.6, 0, -2], yaw, 1, bounds), 1.4 - np.sqrt(2)
        )
