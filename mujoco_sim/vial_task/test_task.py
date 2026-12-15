"""Development controls against the actual exported model. No sealed cases."""

import unittest

import numpy as np

from mj_station.station import Stop
from .checks import Checks
from .environment import VialEnv
from .transfer import Transfer


class TaskControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = VialEnv("sparse")

    def test_reset_and_control(self):
        s = self.env
        obs = s.reset()
        start = s.data.qpos.copy()
        u = np.r_[obs["q_rad"], obs["width_m"]]
        s.step(u)
        self.assertAlmostEqual(s.data.time, 1/120)
        self.assertEqual(s.contacts.floor, "A")
        with self.assertRaises(ValueError):
            s.step(np.r_[u[:6], np.nan])
        with self.assertRaises(ValueError):
            s.reset("A/F5", "A/F5")
        s.reset("B/F6", "A/F5")
        self.assertEqual(s.contacts.floor, "B")
        s.reset()
        np.testing.assert_array_equal(start, s.data.qpos)
        self.assertEqual(s.data.time, 0)

    def test_source_support_cannot_score_target(self):
        s = self.env
        s.reset()
        with self.assertRaisesRegex(Stop, "target_not_supported"):
            Checks(s).require_support()
        s.reset("A/F5", "A/G5")
        with self.assertRaisesRegex(Stop, "target_not_supported"):
            Checks(s).require_support()

    def test_open_gripper_cannot_carry(self):
        class Miss(Transfer):
            def grip(self, phase, end, commands):
                self.wait(phase, commands)

        r = Miss(self.env).run("A/F5", "B/F6")
        self.assertEqual(r["failure"], "no_bilateral_grip")
        self.assertFalse(r["stages"]["pickup"])
        self.assertIsNone(r["stages"]["carry"])
        self.assertIsNone(r["stages"]["place"])


class SlotFloorControls(unittest.TestCase):
    def test_edge_reset_and_loaded_closure(self):
        # The old A1 reset crossed on tick 3. B1 first crossed during clamping.
        env = VialEnv()
        for source in ("A/A1", "A/B1"):
            with self.subTest(source=source):
                report = Transfer(env).run(source, "B/F6", until="pickup")
                self.assertEqual(report["initial_supported"], 199)
                self.assertIn("close", report["events"], report.get("failure"))
                close = report["events"]["close"]
                self.assertEqual(close["support_rack"], "A")
                self.assertGreater(close["floor_n"], 0)
                self.assertTrue(close["finger_touch"])

    def test_dense_batch_support_and_penetration(self):
        from .vector import FAILURES, VialBatch

        v = VialBatch(2, workers=2)
        obs, _ = v.reset([("A/A1", "B/F6"), ("B/A1", "A/F5")])
        hold = np.column_stack((obs["q_rad"], obs["width_m"]))
        for _ in range(15):
            _, info = v.step(hold)
            np.testing.assert_array_equal(info["failure"], [0, 0])
        _, info = v.solve_awake()
        np.testing.assert_array_equal(info["floor_id"], [1, 2])
        self.assertTrue((info["floor_n"] > 0).all())
        for d in v.data:
            on_floor = np.isin(d.contact.geom, list(v.scene.contacts.floors)).any(axis=1)
            self.assertGreater(d.contact.dist[on_floor].min(), 0)

        # Deliberately push one foot through the floor. Both readers must reject it.
        v.data[0].qpos[v.scene.zero + 2] -= 2 * v.scene.reset_gap
        _, info = v.solve_awake()
        self.assertEqual(FAILURES[info["failure"][0]], "negative_separation")
        self.assertEqual(info["failure"][1], 0)
        with self.assertRaisesRegex(Stop, "negative_separation:Box_A_SlotFloor"):
            v.scene.contacts.read(v.data[0])


class VectorControls(unittest.TestCase):
    def test_control_parity_and_independent_reset(self):
        from .vector import VialBatch

        v = VialBatch(2, workers=2, stock="sparse")
        single = VialEnv("sparse")
        a, b = ("A/F5", "B/F6"), ("B/F6", "A/F5")
        obs, info = v.reset([a, b])
        single.reset(*a)
        np.testing.assert_array_equal(info["floor_id"], [1, 2])
        targets = np.column_stack((obs["q_rad"], obs["width_m"]))
        targets[0, :6] = single.orders["AF5"]["descent"][1]
        for _ in range(15):
            single.step(targets[0])
            _, current = v.step(targets)
            np.testing.assert_array_equal(v.data[0].qpos, single.data.qpos)
            np.testing.assert_allclose(current["destination_m"][0],
                                       single.relative("BF6")[0], rtol=0, atol=1e-15)
        np.testing.assert_array_equal(info["time_s"], [0, 0])
        np.testing.assert_array_equal(current["failure"], [0, 0])
        before = v.data[0].qpos.copy()
        _, fresh = v.reset([a], ids=[1])
        self.assertEqual(fresh["time_s"][0], 0)
        np.testing.assert_array_equal(before, v.data[0].qpos)
        self.assertAlmostEqual(v.data[0].time, .125)
        with self.assertRaises(ValueError):
            v.reset([a, b], ids=[0, 0])
        with self.assertRaises(ValueError):
            v.step(targets[:, :6])


if __name__ == "__main__":
    unittest.main()
