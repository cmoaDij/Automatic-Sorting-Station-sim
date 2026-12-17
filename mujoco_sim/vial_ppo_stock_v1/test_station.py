"""Negative controls using the stock V4 reset and actual dense station."""
import unittest

import cv2
import numpy as np

from mj_station.station import Stop
from vial_stock_center_v4.station import Center
from vial_task.checks import Checks

from .episode import Episode
from .scan_evaluate import verify_code
from .scan_pixels import profile,read_rgb
from .sensor import Cameras,locate


class StockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = Center()

    def test_01_reset_and_control(self):
        s = self.world
        obs = s.reset("AF5","BF6")
        start = s.data.qpos.copy()
        np.testing.assert_allclose(start[:6],s.survey)
        np.testing.assert_allclose(125.-np.rad2deg(start[s.lid_idx]),145.)
        self.assertEqual(s.verify_inventory(s.order),199)
        action = np.r_[obs["q_rad"],obs["width_m"]]
        s.step(action)
        self.assertAlmostEqual(s.data.time,1/120)
        self.assertEqual(s.contacts.floor,"A")
        with self.assertRaises(ValueError):
            s.step(np.r_[action[:6],np.nan])
        with self.assertRaises(ValueError):
            s.reset("AF5","AF5")
        s.reset("BF6","AF5")
        self.assertEqual(s.contacts.floor,"B")
        s.reset("AF5","BF6")
        np.testing.assert_array_equal(start,s.data.qpos)
        self.assertEqual(s.data.time,0.)

    def test_02_source_support_is_not_destination_support(self):
        for pair in (("AF5","BF6"),("AF5","AG5")):
            self.world.reset(*pair)
            with self.assertRaisesRegex(Stop,"target_not_supported"):
                Checks(self.world).require_support()

    def test_03_open_jaws_cannot_start_lift(self):
        e = Episode(self.world)
        e.begin(("AF5","BF6"))
        cameras = Cameras()
        try:
            e.approach(cameras.frames(e.s.data.qpos)[0])
        finally:
            cameras.close()
        hold_open = np.array([0.,0.,0.,0.,0.,1.])
        for _ in range(42):
            e.pick_step(hold_open)
        with self.assertRaisesRegex(Stop,"no_bilateral_grip"):
            e.pick_step(hold_open)
        self.assertFalse(e.result.get("carry"))
        self.assertFalse(e.result["success"])

    def test_04_missing_images_and_wrong_identity(self):
        black = np.zeros((480,640,3),np.uint8)
        with self.assertRaisesRegex(Stop,"rgb_order_unverified"):
            locate(black,"AF5","BF6")
        self.assertIsNone(read_rgb(black,cv2.QRCodeDetector())["decoded"])
        with self.assertRaisesRegex(Stop,"reader_shaft_not_visible"):
            profile(black)
        with self.assertRaisesRegex(Stop,"wrong_payload"):
            verify_code("B0202","A0605")
