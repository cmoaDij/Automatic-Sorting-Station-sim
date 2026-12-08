"""Single-station M1 PhysX runtime with an RGB/proprioception-only actor boundary."""

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
from m2_layout import CURRENT_SCENE as DEFAULT_SCENE
from m2_layout import shaft_radius
from simulation.lighting import apply_light_scale

ROOT = "/World/Workstation"


class SortingStation:
    """Start Isaac's SimulationApp before constructing the environment."""

    def __init__(self, scene=DEFAULT_SCENE):
        import carb.settings
        from isaacsim.core.api import World
        from isaacsim.core.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.utils.stage import open_stage
        from motion import FLANGE, WRIST, Piper, pose
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysxSchema, UsdGeom
        from simulation.cameras import Camera

        # The headless experience disables both USD and Fabric transform updates.
        # Publish the simulated bodies and their mounted cameras to RTX at render time.
        SimulationManager.enable_fabric(True)
        carb.settings.get_settings().set_bool(
            "/physics/fabricUpdateTransformations", True
        )
        if not open_stage(str(Path(scene).resolve(strict=True))):
            raise OSError(scene)
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        self.hz = (
            PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
            .GetTimeStepsPerSecondAttr()
            .Get()
        )
        self.world = World(
            physics_dt=1 / self.hz,
            rendering_dt=1 / 30,
            physics_prim_path="/World/Physics",
            set_defaults=False,
            stage_units_in_meters=1,
            backend="numpy",
            device="cpu",
        )
        self.stage = stage
        self.shaft_radius = shaft_radius(stage)
        stage.SetEditTarget(stage.GetSessionLayer())
        from m1_camera import GaussianField

        self.field = GaussianField(
            stage.GetAttributeAtPath("/World/SDGS.station:gaussianSource")
            .Get()
            .resolvedPath
        )
        # Keep the native NuRec volume available in the delivered USD. The sensor uses
        # the same fit with per-pixel RTX depth termination for interactive acquisition.
        stage.GetPrimAtPath("/World/SDGS").SetActive(False)
        self.models = {}
        self.arms = {}
        for name, leaf in (("primary", "Robot"), ("opposite", "RobotOpposite")):
            path = ROOT + "/" + leaf
            self.models[name] = Piper(stage, path)
            self.arms[name] = self.world.scene.add(
                Articulation(path, name=name, reset_xform_properties=False)
            )
        self.boxes = self.world.scene.add(
            RigidPrim(
                [
                    ROOT + "/" + v
                    for v in (
                        "Box_A",
                        "Box_B",
                        "SpareBox",
                        "Box_ALid",
                        "Box_BLid",
                        "SpareBoxLid",
                    )
                ],
                name="boxes",
                reset_xform_properties=False,
            )
        )
        tubes = list(stage.GetPrimAtPath("/World/Tubes").GetChildren())
        for p in tubes:
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
        self.tubes = self.world.scene.add(
            RigidPrim(
                [str(p.GetPath()) for p in tubes],
                name="tubes",
                reset_xform_properties=False,
            )
        )
        self.contacts = {}
        self.subscription = (
            get_physx_simulation_interface().subscribe_contact_report_events(
                self._on_contacts
            )
        )
        self.render_scale = (
            stage.GetDefaultPrim().GetAttribute("station:wristRenderScale").Get() or 1
        )
        self.camera = Camera(
            self.world,
            WRIST,
            (640 * self.render_scale, 480 * self.render_scale),
            depth=True,
        )
        self.bounds = UsdGeom.BBoxCache(0, ["default"])
        self.target = None
        self.initial_rigids = [
            (view, *(v.copy() for v in view.get_world_poses()))
            for view in (self.tubes, self.boxes)
        ]
        self.flange_from_camera = np.linalg.inv(pose(stage, FLANGE)) @ pose(
            stage, WRIST
        )
        from itertools import product

        self.finger_bounds = {}
        for model in self.models.values():
            for finger in model.fingers:
                bounds = self.bounds.ComputeUntransformedBound(
                    stage.GetPrimAtPath(finger)
                ).ComputeAlignedRange()
                self.finger_bounds[finger] = np.array(
                    list(product(*zip(bounds.GetMin(), bounds.GetMax())))
                )

    def _on_contacts(self, headers, points):
        from omni.physx.bindings._physx import ContactEventType
        from pxr import PhysicsSchemaTools

        for h in headers:
            if h.actor0 != self.tube_id and h.actor1 != self.tube_id:
                continue
            key = (h.collider0, h.collider1)
            if h.type == ContactEventType.CONTACT_LOST:
                self.contacts.pop(key, None)
            elif h.num_contact_data:
                other = h.collider1 if h.actor0 == self.tube_id else h.collider0
                path = str(PhysicsSchemaTools.intToSdfPath(other))
                self.contacts[key] = path
                # Include lids, nearby vials and dock rails in the insertion history.
                # The fingers are allowed to grasp the tube before withdrawal.
                if "gripper_link" not in path:
                    indices = range(
                        h.contact_data_offset,
                        h.contact_data_offset + h.num_contact_data,
                    )
                    self.worst_target_separation = min(
                        self.worst_target_separation,
                        min(float(points[j].separation) for j in indices),
                    )
                    if path.endswith("/SlotFloor") and not any(
                        np.dot(points[j].impulse, points[j].impulse) > 0
                        for j in indices
                    ):
                        self.contacts.pop(key, None)

    def reset(
        self, *, source="A1", destination="F6", seed=None, randomize_lighting=False
    ):
        """Restore the authored inventory. The trial moves one named tube from A to B."""
        from motion import pose
        from perception.vision import slot_indices
        from pxr import PhysicsSchemaTools

        sr, sc = slot_indices(source)
        dr, dc = slot_indices(destination)
        tube = f"/World/Tubes/Rack_A_R{sr + 1:02d}_C{sc + 1:02d}"
        occupied = f"/World/Tubes/Rack_B_R{dr + 1:02d}_C{dc + 1:02d}"
        if not self.stage.GetPrimAtPath(tube) or self.stage.GetPrimAtPath(occupied):
            raise ValueError(
                "The source must contain a tube and the destination must be empty."
            )
        self.tube_id = PhysicsSchemaTools.sdfPathToInt(tube)
        self.contacts.clear()
        self.rest_window = deque(maxlen=round(0.6 * self.hz) + 1)
        self.worst_target_separation = 0.0
        self.lowest_contact_bottom = np.inf
        first = self.target is None
        self.world.reset(soft=not first)
        if first:
            self.initial_joints = {
                n: a.get_joint_positions().copy() for n, a in self.arms.items()
            }
        for view, positions, orientations in self.initial_rigids:
            view.set_world_poses(positions, orientations)
            view.set_velocities(np.zeros((len(positions), 6)))
        for name, arm in self.arms.items():
            joints = self.initial_joints[name]
            arm.set_joint_positions(joints)
            arm.set_joint_velocities(np.zeros_like(joints))
            arm.set_joint_position_targets(joints)
        self.contacts.clear()
        self.index = self.tubes.prim_paths.index(tube)
        self.box_index = self.boxes.prim_paths.index(ROOT + "/Box_B")
        cell = pose(self.stage, f"{ROOT}/Box_B/Slots/R{dr + 1:02d}_C{dc + 1:02d}")
        self.target = np.linalg.inv(pose(self.stage, ROOT + "/Box_B")) @ cell
        self.bounds.Clear()
        floor = self.bounds.ComputeWorldBound(
            self.stage.GetPrimAtPath(ROOT + "/Box_B/SlotFloor")
        ).ComputeAlignedRange()
        grid = self.bounds.ComputeWorldBound(
            self.stage.GetPrimAtPath(ROOT + "/Box_B/Dividers/CADGrid/Surface")
        ).ComputeAlignedRange()
        self.floor = float(floor.GetMax()[2] - cell[2, 3])
        self.mouth = float(grid.GetMax()[2] - cell[2, 3])
        self.axes = {
            name: np.array(
                [arm.dof_names.index(n) for n in self.models[name].arm_names]
            )
            for name, arm in self.arms.items()
        }
        self.jaw = {
            name: np.array([arm.dof_names.index("gripper")])
            for name, arm in self.arms.items()
        }
        self.command = {}
        for name, arm in self.arms.items():
            q = arm.get_joint_positions(joint_indices=self.axes[name])[0]
            self.command[name] = q.copy()
            arm.set_joint_position_targets(q[None], joint_indices=self.axes[name])
        rng = np.random.default_rng(seed)
        side_gain, ev = (
            (rng.uniform(0.85, 1.15), rng.uniform(-0.25, 0.25))
            if randomize_lighting
            else (1.0, 0.0)
        )
        apply_light_scale(self.stage, 1.0, side_gain)
        # Display-referred real radiance and native foreground share one sensor exposure.
        pixel = np.arange(256) / 255.0
        linear = (
            np.where(pixel <= 0.04045, pixel / 12.92, ((pixel + 0.055) / 1.055) ** 2.4)
            * 2**ev
        )
        self.lut = np.round(
            255
            * np.clip(
                np.where(
                    linear <= 0.0031308,
                    12.92 * linear,
                    1.055 * linear ** (1 / 2.4) - 0.055,
                ),
                0,
                1,
            )
        ).astype("uint8")
        self._advance(self.hz // 5)
        return self.observe()

    def observe(self):
        """Only camera pixels, encoder readings and previously issued motor targets."""
        from m1_camera import capture

        q = self.arms["primary"].get_joint_positions(
            joint_indices=self.axes["primary"]
        )[0]
        wrist = self.models["primary"].flange(q) @ self.flange_from_camera
        rgb, _ = capture(
            self.camera,
            self.stage,
            self.field,
            3 if self.render_scale > 1 else 1,
            wrist,
        )
        if self.render_scale > 1:
            import cv2

            rgb = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
        obs = {"wrist_rgb": self.lut[rgb]}
        for name, arm in self.arms.items():
            q = arm.get_joint_positions(joint_indices=self.axes[name])[0].copy()
            opening = arm.get_joint_positions(joint_indices=self.jaw[name])[0, 0]
            obs[name] = {
                "q_rad": q,
                "dq_rad_s": arm.get_joint_velocities(joint_indices=self.axes[name])[
                    0
                ].copy(),
                "q_error_rad": self.command[name] - q,
                "jaw_gap_m": float(opening + self.models[name].closed_gap),
            }
        return obs

    def step(self, arm_name, q_rad, jaw_gap_m):
        """Issue one arm's six bounded joint targets and physical jaw gap for one 30 Hz control tick."""
        arm = self.arms[arm_name]
        model = self.models[arm_name]
        q = np.asarray(q_rad, dtype=float)
        if (
            q.shape != (6,)
            or not np.isfinite(q).all()
            or np.any(q < model.limits[:, 0])
            or np.any(q > model.limits[:, 1])
        ):
            raise ValueError(
                "Expected six finite joint positions inside the selected arm's limits."
            )
        if (
            not np.isfinite(jaw_gap_m)
            or not model.closed_gap
            <= jaw_gap_m
            <= model.closed_gap + model.limit_opening
        ):
            raise ValueError("Jaw gap is outside the CAD gripper stroke.")
        self.command[arm_name] = q.copy()
        arm.set_joint_position_targets(q[None], joint_indices=self.axes[arm_name])
        arm.set_joint_position_targets(
            np.array([[model.opening(jaw_gap_m)]]), joint_indices=self.jaw[arm_name]
        )
        self._advance(self.hz // 30)
        return self.observe()

    def _advance(self, steps):
        for _ in range(steps):
            self.world.step(render=False)
            if self.worst_target_separation < 0:
                bp, bq = self.boxes.get_world_poses(indices=[self.box_index])
                tp, tq = self.tubes.get_world_poses(indices=[self.index])
                from scipy.spatial.transform import Rotation

                up = Rotation.from_quat(bq[0, [1, 2, 3, 0]]).apply([0, 0, 1])
                tube_axis = Rotation.from_quat(tq[0, [1, 2, 3, 0]]).apply([0, 0, 1])
                tilt = float(np.clip(up @ tube_axis, -1, 1))
                bottom = (
                    (tp[0] - bp[0]) @ up
                    + min(0.0436 * tilt, 0)
                    - 0.00605 * np.sqrt(1 - tilt**2)
                )
                self.lowest_contact_bottom = min(self.lowest_contact_bottom, bottom)
                if (
                    bottom
                    > max(self.target[2, 3] + self.mouth, self.lowest_contact_bottom)
                    + 0.00018
                ):
                    self.worst_target_separation = 0.0
                    self.lowest_contact_bottom = np.inf
            supported = ROOT + "/Box_B/SlotFloor" in self.contacts.values()
            state = (
                self._seat_state()
                if supported and self.worst_target_separation >= 0
                else None
            )
            if state and state["eligible"]:
                self.rest_window.append(
                    [state["relative_tip_m"], state["relative_cap_m"]]
                )
            else:
                self.rest_window.clear()

    def measure(self):
        """Check the actual tip and cap motion over 0.6 s of continuous support."""
        state = self._seat_state()
        span = max(0, len(self.rest_window) - 1) / self.hz
        excursion = None
        if self.rest_window:
            excursion = float(
                np.linalg.norm(
                    np.ptp(np.asarray(self.rest_window), axis=0), axis=1
                ).max()
            )
        stable = span if excursion is not None and excursion < 0.0000475 else 0.0
        return dict(
            success=bool(state["eligible"] and stable >= 0.6),
            stable_s=stable,
            observed_rest_excursion_m=excursion,
            **state,
        )

    def _seat_state(self):
        from scipy.spatial.transform import Rotation

        bp, bq = self.boxes.get_world_poses(indices=[self.box_index])
        tp, tq = self.tubes.get_world_poses(indices=[self.index])
        box_r = Rotation.from_quat(bq[0, [1, 2, 3, 0]]).as_matrix()
        tube_r = Rotation.from_quat(tq[0, [1, 2, 3, 0]]).as_matrix()
        slot_r = box_r @ self.target[:3, :3]
        relative = ((tp[0] - bp[0]) @ box_r - self.target[:3, 3]) @ self.target[:3, :3]
        axis = tube_r[:, 2] @ slot_r
        inside = False
        if axis[2] > 0:
            at_mouth = relative[:2] + axis[:2] * (self.mouth - relative[2]) / axis[2]
            # The shaft's elliptical section through a horizontal plane must fit in both axes.
            half_width = self.shaft_radius * np.sqrt(1 + (axis[:2] / axis[2]) ** 2)
            shaft_base = relative[:2] + 0.0061 * axis[:2]
            inside = bool(
                np.all(
                    np.maximum(np.abs(at_mouth), np.abs(shaft_base)) + half_width
                    <= 0.012095 / 2
                )
            )
        touching_floor = ROOT + "/Box_B/SlotFloor" in self.contacts.values()
        finger_contact = any("gripper_link" in path for path in self.contacts.values())
        # Use measured tip bounds on both arms. A tube merely balancing against the jaws cannot pass.
        cap = (tp[0] + tube_r[:, 2] * 0.0436)[2]
        withdrawn = True
        for name, model in self.models.items():
            arm = self.arms[name]
            q = arm.get_joint_positions(joint_indices=self.axes[name])[0]
            jaw = arm.get_joint_positions(joint_indices=self.jaw[name])[0, 0]
            frames = model.bodies(q, float(jaw))
            for finger in model.fingers:
                frame = frames[finger]
                points = self.finger_bounds[finger] @ frame[:3, :3].T + frame[:3, 3]
                lo, hi = points.min(0), points.max(0)
                if (
                    np.all(tp[0, :2] + 0.00605 >= lo[:2])
                    and np.all(tp[0, :2] - 0.00605 <= hi[:2])
                    and lo[2] <= cap
                ):
                    withdrawn = False
        floor_clearance = float(relative[2] - self.floor)
        seated = touching_floor and 0 <= floor_clearance <= 0.0000475
        return {
            "eligible": bool(
                inside
                and seated
                and withdrawn
                and not finger_contact
                and self.worst_target_separation >= 0
            ),
            "worst_target_contact_separation_m": self.worst_target_separation,
            "inside_target": inside,
            "floor_contact": touching_floor,
            "floor_clearance_um": floor_clearance * 1e6,
            "withdrawn": withdrawn,
            "finger_contact": finger_contact,
            "relative_tip_m": relative.tolist(),
            "relative_cap_m": (relative + 0.0436 * axis).tolist(),
        }

    def close(self):
        self.camera.close()
        self.subscription = None
        self.world.stop()
        self.world.clear_instance()


def verify(args):
    from time import perf_counter

    import cv2
    from m1_camera import capture
    from motion import pose
    from simulation.cameras import Camera

    def checkpoint(name):
        print(name, flush=True)
        (args.output / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")

    env = SortingStation(args.scene)
    review_cameras = []
    try:
        obs = env.reset()
        if set(obs) != {"wrist_rgb", "primary", "opposite"} or obs[
            "wrist_rgb"
        ].shape != (480, 640, 3):
            raise RuntimeError("Unexpected deployment observation.")
        cv2.imwrite(str(args.output / "wrist.png"), obs["wrist_rgb"][:, :, ::-1])
        checks = {
            "scene": str(Path(args.scene).resolve()),
            "sensor": "RTX meshes and depth-tested CUDA SDGS",
            "initial": env.measure(),
        }
        checkpoint("reset")
        elapsed = []
        for arm in ("primary", "opposite"):
            q = obs[arm]["q_rad"].copy()
            q[0] += 0.01
            start = perf_counter()
            obs = env.step(
                arm,
                q,
                np.clip(
                    obs[arm]["jaw_gap_m"],
                    env.models[arm].closed_gap,
                    env.models[arm].closed_gap + env.models[arm].limit_opening,
                ),
            )
            elapsed.append(perf_counter() - start)
            checks[arm] = {
                "q_command_rad": q.tolist(),
                "q_measured_rad": obs[arm]["q_rad"].tolist(),
                "q_error_rad": obs[arm]["q_error_rad"].tolist(),
            }
            checks["step_wall_s"] = elapsed
            checkpoint(arm)
        for name in ("sdgs_229", "sdgs_238"):
            camera = Camera(env.world, "/World/Cameras/" + name, (800, 600), depth=True)
            on, off = capture(camera, env.stage, env.field, 2)
            review_cameras.append(camera)
            cv2.imwrite(str(args.output / (name + ".jpg")), on[:, :, ::-1])
            cv2.imwrite(
                str(args.output / (name + "_without_field.jpg")), off[:, :, ::-1]
            )
            checks[name + "_changed_pixels"] = int(np.any(on != off, axis=2).sum())

            checkpoint(name)

        # Independent success-detector fixtures. Release the selected tube under gravity
        # from 0.25 mm above each floor with both arms parked.
        for label, path in (
            ("wrong_cell", "R06_C05"),
            ("overlap_history", "R06_C06"),
            ("bound_cell", "R06_C06"),
        ):
            if env.stage.GetPrimAtPath("/World/Tubes/Rack_B_" + path):
                raise ValueError("Occupied measurement control " + path)
            cell = pose(env.stage, ROOT + "/Box_B/Slots/" + path)
            raised = cell[:3, 3] + cell[:3, 2] * 0.03
            env.tubes.set_world_poses(
                raised[None], np.array([[1.0, 0.0, 0.0, 0.0]]), indices=[env.index]
            )
            env.tubes.set_velocities(np.zeros((1, 6)), indices=[env.index])
            env._advance(1)
            start = cell[:3, 3] + cell[:3, 2] * (env.floor + 0.00025)
            if label == "overlap_history":
                # Inject a wall intersection, then center the probe at the same height.
                # A credible detector must reject the subsequent supported dwell.
                intersecting = start + cell[:3, 0] * 0.00020
                env.tubes.set_world_poses(
                    intersecting[None],
                    np.array([[1.0, 0.0, 0.0, 0.0]]),
                    indices=[env.index],
                )
                env.tubes.set_velocities(np.zeros((1, 6)), indices=[env.index])
                env._advance(4)
            env.tubes.set_world_poses(
                start[None], np.array([[1.0, 0.0, 0.0, 0.0]]), indices=[env.index]
            )
            env.tubes.set_velocities(np.zeros((1, 6)), indices=[env.index])
            env._advance(round(0.75 * env.hz))
            checks[label] = env.measure()
            checkpoint(label)
        reset = env.reset(seed=19, randomize_lighting=True)
        cv2.imwrite(
            str(args.output / "wrist_randomized.png"), reset["wrist_rgb"][:, :, ::-1]
        )
        checks["after_reset"] = env.measure()
        checks["reset_tube_pose_error_m"] = float(
            np.linalg.norm(
                np.asarray(checks["after_reset"]["relative_tip_m"])
                - checks["initial"]["relative_tip_m"]
            )
        )
        checks["reset_actor_keys"] = list(reset)
        checks["light_image_changed_pixels"] = int(
            np.any(
                reset["wrist_rgb"]
                != cv2.imread(str(args.output / "wrist.png"))[:, :, ::-1],
                axis=2,
            ).sum()
        )
        (args.output / "runtime.json").write_text(json.dumps(checks, indent=2) + "\n")
        if (
            checks["initial"]["success"]
            or checks["wrong_cell"]["success"]
            or checks["overlap_history"]["success"]
            or not checks["overlap_history"]["inside_target"]
            or not checks["overlap_history"]["floor_contact"]
            or checks["overlap_history"]["worst_target_contact_separation_m"] >= 0
            or not checks["bound_cell"]["success"]
            or checks["after_reset"]["inside_target"]
            or checks["reset_tube_pose_error_m"] > 0.0000475
        ):
            raise RuntimeError(
                "Independent target-cell or reset controls failed; see runtime.json."
            )
    finally:
        for camera in review_cameras:
            camera.close()
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--experience", help="Optional headless Isaac camera experience")
    p.add_argument(
        "--visual-frames",
        type=int,
        help="Render registered review cameras and this many approach frames",
    )
    args = p.parse_args()
    if args.visual_frames is not None and args.visual_frames < 0:
        p.error("--visual-frames requires a nonnegative frame count")
    args.output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "limit_cpu_threads": 8,
            "disable_viewport_updates": True,
            "extra_args": [
                "--/renderer/multiGpu/enabled=false",
                "--/UJITSO/geometry=false",
                "--/rtx/translucency/enabled=true",
                "--/rtx/reflections/enabled=true",
                "--/rtx/post/aa/op=1",
                "--/app/file/ignoreUnsavedOnExit=true",
            ],
        },
        experience=args.experience or "",
    )
    import sys

    from simulation import close_app

    try:
        if args.visual_frames is None:
            verify(args)
        else:
            from m1_visual_review import review

            review(SortingStation, args)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        close_app(app, int(sys.exc_info()[0] is not None))
