"""Check the complete PhysX effort vector through jaw closure, lift and release."""

import unittest

import numpy as np
from m2_cycle import SCANNER_TRANSFER_PHASES, cycle


class GripCommandTest(unittest.TestCase):
    def test_revised_shaft_on_full_stock_and_shifted_fixtures(self):
        from m2_layout import CURRENT_SCENE, INSTALLATIONS, SLOTS, vision_geometry
        from pxr import Usd, UsdGeom, UsdPhysics

        for layout in INSTALLATIONS:
            name = "station" if layout == "observed" else layout
            stage = Usd.Stage.Open(str(CURRENT_SCENE.with_name(name + ".usda")))
            stage.SetEditTarget(stage.GetSessionLayer())
            rack = vision_geometry(stage)["rack"]
            self.assertAlmostEqual(
                rack["clear_width_m"] / 2 - rack["shaft_radius_m"], 0.0001475
            )
            for box, row, col, _ in SLOTS:
                path = f"/World/Tubes/Rack_{box}_R{row + 1:02d}_C{col + 1:02d}"
                tube = stage.GetPrimAtPath(path)
                if not tube:
                    tube = stage.OverridePrim(path)
                    tube.GetReferences().AddInternalReference(
                        "/World/Tubes/Rack_A_R01_C01"
                    )
                body = UsdGeom.Cylinder(tube.GetChild("Body"))
                self.assertTrue(body.GetPrim().HasAPI(UsdPhysics.CollisionAPI))
                self.assertAlmostEqual(body.GetRadiusAttr().Get(), 0.0059)
                self.assertAlmostEqual(body.GetExtentAttr().Get()[1][0], 0.0059)
                self.assertAlmostEqual(
                    tube.GetAttribute("vial:bodyRadiusM").Get(), 0.0059
                )
                for part, radius in (
                    ("Foot", 0.0059),
                    ("Neck", 0.0059),
                    ("QRCode", 0.005935),
                ):
                    points = np.array(
                        UsdGeom.Mesh(tube.GetChild(part)).GetPointsAttr().Get()
                    )
                    self.assertAlmostEqual(
                        np.linalg.norm(points[:, :2], axis=1).max(), radius
                    )
                self.assertAlmostEqual(
                    tube.GetAttribute("vial:maxDiameterM").Get(), 0.0121
                )
                self.assertAlmostEqual(tube.GetAttribute("vial:heightM").Get(), 0.0436)

    def test_photographed_seat_and_finger_mount(self):
        import json

        from m2_layout import (
            CURRENT_SCENE,
            GEOMETRY,
            ROOT,
            support_depths,
            vision_geometry,
        )
        from m2_seated_height import top
        from motion import Piper
        from pxr import Usd, UsdGeom

        design = Usd.Stage.Open(
            str(GEOMETRY.with_name("automatic_sorting_station.usda"))
        )
        stage = Usd.Stage.Open(str(CURRENT_SCENE))
        offset = json.loads(GEOMETRY.read_text())["geometry"]["robot"]["tcp_offset_m"]
        self.assertAlmostEqual(offset, 0.113)
        self.assertAlmostEqual(Piper(stage).grasp_in_flange[2], 0.12518, places=5)
        for n in (1, 2):
            path = f"{ROOT}/Robot/gripper_link{n}/FingerCAD"
            np.testing.assert_allclose(
                UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetLocalTransformation(),
                UsdGeom.Xformable(design.GetPrimAtPath(path)).GetLocalTransformation(),
            )
        for name in ("station", "x_plus_5mm"):
            with self.subTest(installation=name):
                scene = Usd.Stage.Open(str(CURRENT_SCENE.with_name(name + ".usda")))
                self.assertAlmostEqual(
                    vision_geometry(scene)["rack"]["tube_top_m"], 0.015
                )
                for rack, depth in support_depths(scene).items():
                    self.assertAlmostEqual(depth, 0.0286)
                    rim = top(scene, f"{ROOT}/Box_{rack}/Shell/Surface")
                    cap = top(scene, f"/World/Tubes/Rack_{rack}_R01_C01/Cap")
                    # Stock is spawned 90 microns above the support before gravity settles it.
                    self.assertAlmostEqual(rim - cap, 0.003 - 0.00009, places=7)

    def test_padded_scene_geometry_and_width(self):
        from m2_jaw import PaddedJaw
        from m2_layout import PROJECT, ROOT
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.Open(str(PROJECT / "MyResults/M2/inner_grip/station.usda"))
        gripper = ROOT + "/Robot"
        master = stage.GetPrimAtPath(gripper + "/joints/gripper")
        jaw = PaddedJaw.read(master)
        self.assertEqual(
            (jaw.width_m, jaw.torque_nm, jaw.thickness_m), (0.007, 1.5, 0.00085)
        )
        self.assertAlmostEqual(
            master.GetAttribute("state:linear:physics:position").Get(), jaw.width_m
        )
        with self.assertRaises(ValueError):
            jaw.check_route({"closed_gap_m": 0.003, "entry_gap_m": 0.009})
        route = {
            "closed_gap_m": 0.007,
            "entry_gap_m": 0.009,
            "descent": [[0], [1], [2]],
            "descent_widths_m": [0.009, 0.008, 0.007],
        }
        jaw.check_route(route)
        with self.assertRaises(ValueError):
            jaw.check_route(dict(route, descent_widths_m=[0.009, 0.007]))
        with self.assertRaises(ValueError):
            jaw.check_route(dict(route, descent_widths_m=[0.009, 0.010, 0.007]))
        for number in (1, 2):
            cad = stage.GetPrimAtPath(f"{gripper}/gripper_link{number}/FingerCAD")
            outer = cad.GetChild("Surface")
            material, _ = UsdShade.MaterialBindingAPI(outer).ComputeBoundMaterial(
                "physics"
            )
            self.assertNotEqual(material.GetPath().name, "InnerNonSlip")
            self.assertTrue(jaw.direct_finger_drives)
            drive = UsdPhysics.DriveAPI(
                stage.GetPrimAtPath(f"{gripper}/joints/gripper_joint{number}"), "linear"
            )
            self.assertAlmostEqual(
                drive.GetTargetPositionAttr().Get(), jaw.width_m * (1.5 - number)
            )
            mesh = [p for p in cad.GetChildren() if p.GetName().startswith("InnerPad_")]
            self.assertEqual(len(mesh), 8)
            for pad in mesh:
                self.assertTrue(pad.HasAPI(UsdPhysics.CollisionAPI))
                material, _ = UsdShade.MaterialBindingAPI(pad).ComputeBoundMaterial(
                    "physics"
                )
                self.assertEqual(material.GetPath().name, "InnerNonSlip")
                sections = np.asarray(UsdGeom.Mesh(pad).GetPointsAttr().Get()).reshape(
                    4, 2, 2, 3
                )
                thickness = np.linalg.norm(sections[:, 1] - sections[:, 0], axis=-1)
                np.testing.assert_allclose(thickness, jaw.thickness_m, atol=8e-9)

    def test_registered_contact_geometry_matches_tool_and_original_envelope(self):
        import json

        from m2_contact_geometry import convex_sectors
        from m2_layout import GEOMETRY, PROJECT, ROOT
        from motion import Piper
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
        from scipy.spatial import ConvexHull

        folder = PROJECT / "MyResults/M2/inner_grip"
        base = Usd.Stage.Open(str(folder / "station.usda"))
        stage = Usd.Stage.Open(str(folder / "calibrated/station.usda"))
        model = Piper(stage)
        equipment = json.loads(GEOMETRY.read_text())["geometry"]["robot"]
        self.assertAlmostEqual(
            model.grasp_in_flange[2], equipment["tcp_offset_m"], places=6
        )
        self.assertEqual(model.padded_jaw.slider_effort_limit_n, 6.0)
        for n in (1, 2):
            backing = f"{ROOT}/Robot/gripper_link{n}/FingerCAD"
            for child in base.GetPrimAtPath(backing).GetChildren():
                path = child.GetPath()
                original, _ = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial(
                    "physics"
                )
                current, _ = UsdShade.MaterialBindingAPI(
                    stage.GetPrimAtPath(path)
                ).ComputeBoundMaterial("physics")
                self.assertEqual(current.GetPath(), original.GetPath())
                if child.GetName().startswith("InnerPad_"):
                    patch = stage.GetPrimAtPath(path)
                    self.assertEqual(current.GetPath().name, "InnerNonSlip")
                    scale = np.array(UsdGeom.Xformable(patch).GetLocalTransformation())[
                        0, 0
                    ]
                    np.testing.assert_allclose(
                        np.array(UsdGeom.Mesh(patch).GetPointsAttr().Get()) * scale,
                        np.array(UsdGeom.Mesh(child).GetPointsAttr().Get()),
                        atol=1e-8,
                    )
        cap = stage.GetPrimAtPath("/World/Tubes/Rack_A_R01_C01/Cap")
        self.assertFalse(UsdPhysics.CollisionAPI(cap).GetCollisionEnabledAttr().Get())
        vertices = np.array(UsdGeom.Mesh(cap).GetPointsAttr().Get()) * 1000
        sectors = list(convex_sectors(vertices.astype(float), 12))
        colliders = [
            child
            for child in cap.GetChildren()
            if child.HasAPI(UsdPhysics.CollisionAPI)
        ]
        self.assertEqual(len(colliders), len(sectors))
        volume = sum(
            ConvexHull(np.array(UsdGeom.Mesh(sh).GetPointsAttr().Get())).volume
            for sh in colliders
        )
        self.assertAlmostEqual(volume / ConvexHull(vertices).volume, 1.0, places=5)

    def test_ribbed_cap_keeps_the_narrow_stem_and_open_socket(self):
        from m2_cap_profile import surface_pieces
        from m2_layout import PROJECT
        from pxr import Usd, UsdGeom
        from scipy.spatial import ConvexHull

        stage = Usd.Stage.Open(
            str(PROJECT / "MyResults/M2/inner_grip/calibrated/station.usda")
        )
        source = stage.GetPrimAtPath("/World/Tubes/Rack_A_R01_C01/Cap")
        points = 1000 * np.asarray(
            UsdGeom.Mesh(source).GetPointsAttr().Get(), dtype=float
        )
        hulls = [ConvexHull(p).equations for _, p in surface_pieces(points)]

        def inside(xyz):
            return any((h[:, :3] @ xyz + h[:, 3] <= 1e-6).all() for h in hulls)

        self.assertFalse(inside([5.45, 0, 39.2]))
        self.assertTrue(inside([4.9, 0, 39.2]))
        self.assertFalse(inside([0, 0, 43.4]))
        self.assertTrue(inside([0, 0, 42.64]))
        self.assertTrue(inside([4.2, 0, 43.4]))

    def test_width_command_moves_opposed_sliders_only_in_direct_drive_scenes(self):
        from m2_jaw import PaddedJaw, set_width_target

        class Arm:
            def set_joint_position_targets(self, values, joint_indices):
                self.targets = values
                self.indices = joint_indices

        arm = Arm()
        widths = np.array([[0.007], [0.009]])
        settings = PaddedJaw(0.007, 1.5, 0.00085, None, 30, True)
        set_width_target(arm, [7, 8, 9], widths, settings)
        self.assertEqual(arm.indices, [7, 8, 9])
        np.testing.assert_allclose(
            arm.targets, [[0.007, 0.0035, -0.0035], [0.009, 0.0045, -0.0045]]
        )
        set_width_target(arm, [7, 8, 9], widths, None)
        self.assertEqual(arm.indices, [7])
        np.testing.assert_array_equal(arm.targets, widths)

    def test_clamp_survives_gravity_updates(self):
        class Arm:
            dof_names = (
                "gripper",
                "gripper_joint1",
                "gripper_joint2",
                *map(str, range(6)),
            )
            q = np.zeros((1, 9))
            effort = np.zeros(9)

            def get_max_efforts(self, joint_indices):
                return np.full((1, len(joint_indices)), 30.0)

            def set_max_efforts(self, values, joint_indices):
                self.effort_limits = (values, joint_indices)

            def get_generalized_gravity_forces(self, joint_indices):
                return np.full((1, len(joint_indices)), -9.81)

            def set_joint_efforts(self, values, joint_indices):
                self.effort.fill(0)
                self.effort[joint_indices] = values[0]

            def set_joint_positions(self, values, joint_indices):
                self.q[:, joint_indices] = values

            set_joint_position_targets = set_joint_positions

            def set_joint_velocities(self, values, joint_indices):
                pass

            def get_joint_positions(self, joint_indices):
                return self.q[:, joint_indices]

        class Robot:
            padded_jaw = None
            arm_names = tuple(map(str, range(6)))
            opening = staticmethod(float)
            flange = staticmethod(lambda q: np.eye(4))

        arm = Arm()
        observed = []

        class World:
            current_time_step_index = 0

            def step(self, render):
                observed.append(arm.effort.copy())
                self.current_time_step_index += 1

        def sample():
            return {"tube_z_m": 0.0, "bottom_over_mouth_m": 0.0, "contact_fingers": []}

        a, b, c = [np.full(6, j).tolist() for j in (0, 1, 2)]
        plan = {
            "pregrasp_joints": a,
            "grasp_joints": b,
            "lift_joints": c,
            "descent": [a, b],
            "lift": [b, c],
        }
        cycle(World(), arm, Robot(), plan, 30, sample)
        forces = np.asarray(observed)
        np.testing.assert_allclose(forces[:, 0], -9.81)
        np.testing.assert_allclose(forces[1:24, 1:3], np.tile([-0.5, 0.5], (23, 1)))
        self.assertTrue((forces[-1, 1:] == 0).all())

        from m2_jaw import PaddedJaw

        robot = Robot()
        robot.padded_jaw = PaddedJaw(0.007, 1.5, 0.00085, None, 30.0)
        observed.clear()
        result = cycle(
            World(),
            arm,
            robot,
            dict(plan, entry_gap_m=0.009, closed_gap_m=0.007),
            30,
            sample,
        )
        self.assertEqual(result["padded_jaw"]["motor_torque_limit_nm"], 1.5)
        np.testing.assert_allclose(np.asarray(observed)[:, 1:3], 0)
        self.assertAlmostEqual(result["at_close"]["jaw_positions_m"][0], 0.007)

        def opposed_contact_sample():
            return dict(
                sample(),
                contact_fingers=["gripper_link1", "gripper_link2"],
            )

        # A tube can touch both fingers again after a slip. The first loss
        # still invalidates the return, even with opposed contact before opening.
        world = World()
        checks = []

        def check_target():
            checks.append(world.current_time_step_index)
            return len(checks) != 1

        result = cycle(
            world, arm, Robot(), plan, 30, opposed_contact_sample,
            target_contact=check_target,
        )
        self.assertEqual(result["first_target_contact_loss_step"], checks[0])
        self.assertFalse(result["grip_retained_until_release"])
        self.assertTrue(cycle(
            World(), arm, Robot(), plan, 30, opposed_contact_sample,
            target_contact=lambda: True,
        )["grip_retained_until_release"])

        from m2_report import accepted_scanner_cycle

        robot.padded_jaw = PaddedJaw(0.007, 1.5, 0.00085, None, 30.0, True, 2.0)
        scanner_plan = dict(
            plan, entry_gap_m=0.009, closed_gap_m=0.007,
            return_path=[c, *([c] * len(SCANNER_TRANSFER_PHASES)), b],
            observation_moves=[
                {"phase": phase, "stop": i}
                for i, phase in enumerate(SCANNER_TRANSFER_PHASES, 1)
            ],
        )

        def carried_sample():
            return dict(opposed_contact_sample(), bottom_over_mouth_m=0.007,
                        contact_pad_fingers=["gripper_link1", "gripper_link2"],
                        pad_normal_load_N={"gripper_link1": 1.0, "gripper_link2": 1.0})

        with self.subTest(scanner_contact="retained"):
            result = cycle(World(), arm, robot, scanner_plan, 120, carried_sample,
                           target_contact=lambda: True)
            record = {"cycle_pass": True, "jaw_cycle": dict(result, rack_inventory="200 tubes")}
            self.assertTrue(accepted_scanner_cycle(record))
            self.assertFalse(accepted_scanner_cycle(dict(record, cycle_pass=False)))
            record["jaw_cycle"]["observation_replay"].pop()
            self.assertFalse(accepted_scanner_cycle(record))

        with self.subTest(scanner_contact="lost"):
            stopped = cycle(World(), arm, robot, scanner_plan, 120, carried_sample,
                            target_contact=lambda: False)
            self.assertEqual(stopped["scanner_transfer"]["phase"], "scanner_entry")
            self.assertNotIn("before_release", stopped)
            self.assertFalse(accepted_scanner_cycle({"cycle_pass": False, "jaw_cycle": stopped}))
            self.assertIsNone(accepted_scanner_cycle({"cycle_pass": True, "jaw_cycle": {}}))


if __name__ == "__main__":
    unittest.main()
