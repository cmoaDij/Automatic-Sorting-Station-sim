"""Distinguish the central ID 4 from the larger left ID 4 without an outer-tag dependency."""

import json
import unittest
from unittest.mock import Mock

import numpy as np
from m2_layout import GEOMETRY
from perception.center_marker import CENTER_IN_RACK, CORNERS_XY, register_center
from perception.vision import WristVision
from scipy.spatial.transform import Rotation
from station_geometry import MotionError


class CenterTest(unittest.TestCase):
    def test_single_tag_with_shared_id_and_fixture_yaw(self):
        v = WristVision(json.loads(GEOMETRY.read_text())["geometry"])
        rack = np.eye(4)
        rack[:3, :3] = Rotation.from_euler("z", -88, degrees=True).as_matrix()
        rack[:3, 3] = [0.0775, 0.0125, 0.875]
        camera = np.diag([1.0, -1.0, -1.0, 1.0])
        camera[:3, 3] = [0.23, -0.052, 1.35]
        flange = camera @ np.linalg.inv(v.flange_from_camera)

        def quad(center, side):
            local = center + np.column_stack((CORNERS_XY * side / 2, np.zeros(4)))
            world = local @ rack[:3, :3].T + rack[:3, 3]
            return v.project(world, flange)[None]

        center = quad(CENTER_IN_RACK, v.rack["center_marker_side_m"])
        left = quad(
            np.r_[v.rack["markers"]["4"], v.rack["marker_z_m"]], v.rack["marker_side_m"]
        )
        v.markers = Mock()
        for quads in ([center], [left, center]):
            v.markers.detectMarkers.return_value = (
                quads,
                np.full((len(quads), 1), 4),
                [],
            )
            actual, rms = register_center(v, None, flange)
            np.testing.assert_allclose(actual, rack, atol=1.0e-10)
            self.assertLess(rms, 1.0e-8)
        v.markers.detectMarkers.return_value = [left], np.array([[4]]), []
        with self.assertRaises(MotionError):
            register_center(v, None, flange)


if __name__ == "__main__":
    unittest.main()
