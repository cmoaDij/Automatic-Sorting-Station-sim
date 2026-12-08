"""Verify registration coordinates and the physical membership of the five M2 installations."""

import json
import unittest

import numpy as np
from m2_layout import GEOMETRY, INSTALLATIONS, PROJECT, ROOT
from perception.center_marker import CENTER_IN_RACK
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation


class LayoutTest(unittest.TestCase):
    def test_fixture_and_optical_frame(self):
        folder = PROJECT / "MyResults/M2"
        base = Usd.Stage.Open(str(folder / "station.usda"))

        def transform(stage, path):
            return np.array(
                UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
            ).T

        flange = ROOT + "/Robot/flange_link/SDKFlange"
        measured = (
            np.linalg.inv(transform(base, flange))
            @ transform(base, flange + "/WristCamera/OpticalView")
            @ np.diag([1, -1, -1, 1])
        )
        hardware = np.array(
            json.loads(GEOMETRY.read_text())["geometry"]["d435"][
                "sdk_flange_from_color_optical"
            ]
        )
        hardware[:3, :3] = Rotation.from_matrix(hardware[:3, :3]).as_matrix()
        np.testing.assert_allclose(measured, hardware, atol=1e-8)
        ink = transform(base, ROOT + "/Rack_A/Dock/CenterTag") @ [0., .0002, 0., 1.]
        local = np.linalg.solve(transform(base, ROOT + "/RackFrame"), ink)
        np.testing.assert_allclose(local[:3], CENTER_IN_RACK, atol=1.e-8)
        for name, xy in INSTALLATIONS.items():
            if name == "observed":
                continue
            s = Usd.Stage.Open(str(folder / (name + ".usda")))
            parts = [
                "/World/Tubes/Rack_A_R01_C01",
                *(
                    ROOT + "/" + k
                    for k in (
                        "Box_A",
                        "Box_ALid",
                        "Box_B",
                        "Box_BLid",
                        "Rack_A",
                        "Rack_B",
                        "PerforatedPlate",
                        "Markers/Marker_04",
                        "Rack_A/Dock/CenterTag",
                    )
                ),
            ]
            for p in parts:
                np.testing.assert_allclose(
                    transform(s, p)[:3, 3] - transform(base, p)[:3, 3],
                    [*xy, 0],
                    atol=1e-9,
                )
            for p in ("Robot", "RobotOpposite", "BarcodeScanner", "SpareBox"):
                np.testing.assert_allclose(
                    transform(s, ROOT + "/" + p),
                    transform(base, ROOT + "/" + p),
                    atol=1e-9,
                )


if __name__ == "__main__":
    unittest.main()
