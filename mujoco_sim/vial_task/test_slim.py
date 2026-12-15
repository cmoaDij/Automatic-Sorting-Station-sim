"""Integration controls for the selectable M2 finger derivative."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .environment import VialEnv
from .model import SLIM_BEND_DEG
from .transfer import Transfer


class SlimControls(unittest.TestCase):
    def test_original_actuation_and_pad_contact(self):
        old = VialEnv("sparse")
        new = VialEnv("sparse", tips="slim")
        self.assertNotEqual(old.model_key, new.model_key)
        self.assertEqual(old.tips, "stock")
        self.assertEqual(old.floor_contact, new.floor_contact)
        for field in ("actuator_gainprm", "actuator_biasprm", "actuator_ctrlrange",
                      "actuator_forcerange", "body_mass", "body_inertia", "jnt_range"):
            np.testing.assert_array_equal(getattr(old.model, field), getattr(new.model, field))
        self.assertEqual(np.count_nonzero(new.contacts.pad), 8)
        for i in np.flatnonzero(new.contacts.pad):
            pad = new.model.geom(i)
            stock = old.model.geom(pad.name)
            for field in ("friction", "solref", "solimp", "margin", "contype", "conaffinity"):
                np.testing.assert_array_equal(getattr(stock, field), getattr(pad, field))

    def test_open_lid_and_repeatable_reset(self):
        env = VialEnv(tips="slim")
        env.reset("A/F5", "B/C1")
        self.assertFalse(env.slim.quarter_reachable("BC1"))
        first = env.data.qpos.copy()
        env.reset("A/A1", "B/F6")
        plan = env.plan_for("AA1", "BF6")
        wrist = env.slim.arm.fk(plan["lift"][0])[:3, :3]
        tip = wrist @ Rotation.from_euler("x", SLIM_BEND_DEG, degrees=True).as_matrix()
        # The same tolerance as the arm solver.
        np.testing.assert_allclose(tip[:, 2], [0, 0, -1], atol=1e-7)
        env.reset("A/F5", "B/C1")
        np.testing.assert_array_equal(first, env.data.qpos)

    def test_corner_to_corner(self):
        result = Transfer(VialEnv(tips="slim")).run("A/A1", "B/A1")
        self.assertTrue(result["success"], result.get("failure"))
        self.assertEqual(result["initial_supported"], 199)
        self.assertTrue(result["source_empty"])
        self.assertEqual(result["final_supported"], 199)
        self.assertEqual(result["terminal"]["floor"], 20)
        self.assertFalse(result["warnings"].any())


if __name__ == "__main__":
    unittest.main()
