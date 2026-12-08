"""Run opposed Piper-X grips and hinged replacement motion in the V4 Isaac world."""

from collections import deque
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from pxr import UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from box_grip_plan import GAP_M, arm_home, finger_points_in_flange, leading_pad
from box_skills import BoxMove, BoxTelemetry
from cooperative_scene import ARM_PATHS, BOX, LID, RACK
from grip_residual import ACTION_N, MAX_SAMPLE_INTERVAL_S, MEASURED_FORCE_MAX_N, limit_target_force
from isaac_lid_drive import IsaacArm, PushPoint
from lid_sweep import PUSH_GAP_M
from motion import WRIST, CollisionScene, MotionError, Planner, PredictedContact, apply, pose, transform
from simulation.config import State
from station_geometry import BoxPoseUnavailable, opposed_load
from station_skills import Phase
from station_vision import Keyframe, save_rgbd_keyframes
from transfer_monitor import TransferMonitor, record_or_raise


CONTROL_TICKS = 12
CLAMP_N = 10.5
YELLOW_CARRY_CLAMP_N = 11.9
BOX_CENTER_IN_BODY_M = np.array([.0625, .0625, 0.])


class GreenLidMotion:
    """Register the commissioned underside contact curve to the observed hinge."""

    def __init__(self, stage, arm, params, candidate):
        profile = params.get("box_rgbd_geometry") or params["d435_box_tags"]
        self.reference = np.asarray(profile["boxes"]["GreenBox"]["support_poses"]["Dock_B"])
        self.axis = np.asarray(params["green_opening_axis_body"])
        self.pivot = np.asarray(params["green_hinge_pivot_body_m"])
        self.closed_lid = np.asarray(params["green_body_from_closed_lid"])
        self.open_stop_deg = 125.0
        self.fingers = finger_points_in_flange(stage, arm, arm_home(stage, arm.root), PUSH_GAP_M)
        self.candidate = candidate

    def arc(self, body, start_deg, goal_deg):
        adjustment = body @ np.linalg.inv(self.reference)
        yaw = np.deg2rad(self.candidate["yaw_deg"])
        heading = adjustment[:3, :3] @ [np.cos(yaw), np.sin(yaw), 0.]
        up = body[:3, 2]
        jaw = np.cross(up, heading) * self.candidate["jaw_sign"]
        pivot = apply(body, self.pivot)
        anchor = apply(adjustment, self.candidate["lip_world_m"])
        world_axis = body[:3, :3] @ self.axis
        # The finger withdraws once the lid passes its balance point. The passive
        # hinge continues to its stop, whose angle is accepted via the D435.
        end = min(goal_deg, 97.)
        # Opening rates obtained from the instrumented native hinge trial.
        times = [0., .50, 1., 1.5, 2., 3., 4., 6., 7., 8., 9., 10., 10.15]
        angles = [0., 21.2, 36.3, 47.6, 54.7, 61.8, 67., 74.5, 78.5, 83.4, 89.3, 96.5, 97.]
        progress = np.interp(np.arange(0., 10.15, .025), times, angles)
        for angle in np.r_[start_deg, progress[(start_deg < progress) & (progress < end)], end]:
            spin = Rotation.from_rotvec(np.deg2rad(angle) * world_axis).as_matrix()
            pitch = np.deg2rad(np.interp(angle, [0., 97.], [
                self.candidate["approach_pitch_deg"], self.candidate["final_pitch_deg"]]))
            direction = np.cos(pitch) * heading + np.sin(pitch) * up
            attitude = np.column_stack((jaw, np.cross(direction, jaw), direction))
            outward = spin @ -up
            fingertip = self.fingers @ attitude.T
            projection = fingertip @ heading
            front = np.flatnonzero(projection > projection.max() - .0011)
            tip = fingertip[front[np.argmin(fingertip[front] @ outward)]]
            flange = transform(attitude, pivot + spin @ (anchor - pivot) - tip)
            lid = transform(spin, pivot - spin @ pivot) @ body @ self.closed_lid
            yield PushPoint(float(angle), flange, outward, lid, body)


class IsaacBoxDrive:
    def __init__(self, sequence, closing, plan_path, camera_factory, *, side_stream=None, side_calibration=None):
        self.sequence = sequence
        self.stage = sequence.stage
        self.params = closing.params
        self.main = IsaacArm(sequence, sequence.robot, sequence.model)
        self.closing = closing
        self.arms = (self.main, closing)
        self.clock = sequence.task
        self.contacts = sequence.contacts
        self.transfer_monitor = self.contacts.transfer_monitor
        self.guiding_with_residual = False
        self.look_at_joints = {}
        self.relocated = set()
        self.opened = False
        self.box = None
        self.grip_frames = ()
        self._grip_force_offset_n = 0.
        self._grip_force_step = 0
        self.last_views = {}
        self.secondary_camera = None
        self.camera_factory = camera_factory
        self.side_stream = side_stream
        self.side_calibration = side_calibration
        self.vision_torque = None
        self.green_effort_control = not sequence.args.grip_residual
        self.effort_history = deque(maxlen=4)
        self.markerless = "box_rgbd_geometry" in self.params
        self.parked = sequence.observe1, closing.q()
        path = Path(plan_path).expanduser().resolve(strict=True)
        calibration = path.read_bytes()
        plan = json.loads(calibration)
        sequence.report["box_plan"] = {"path": str(path), "sha256": sha256(calibration).hexdigest()}
        table = self.params["white_table"]
        self.paths = {"YellowBox": (BOX, LID), "GreenBox": (table["green_box"], self.params["green_lid"])}
        self.sources = {"YellowBox": "Dock_B", "GreenBox": "WhiteTable"}
        self.targets = {"YellowBox": "WhiteTable", "GreenBox": "Dock_B"}
        self.support_paths = {"Dock_B": RACK + "/Dock", "WhiteTable": table["table_top"]}
        self.routes = {"YellowBox": plan["outbound"], "GreenBox": plan["inbound"]}
        self.grips = {"YellowBox": plan["old_grips"], "GreenBox": plan["new_grips"]}
        for rows in self.grips.values():
            if tuple(row["robot"] for row in rows) != ARM_PATHS or [row["opposed_sign"] for row in rows] != [1, -1]:
                raise ValueError("The replacement plan must specify both opposed grips in station arm order.")
        self.grip_openings_m = (GAP_M, GAP_M)
        self.resolve_pad_moments = False
        self.pads = tuple(finger_points_in_flange(self.stage, arm.robot, arm_home(self.stage, arm.robot.root), GAP_M)
                          for arm in self.arms)
        self.opening = GreenLidMotion(self.stage, sequence.model, self.params, plan["green_lip"])
        self.hinges = {("YellowBox", False): closing.motion, ("GreenBox", True): self.opening}
        self.collisions = tuple(CollisionScene(self.stage, arm.robot, source="", source_floor="") for arm in self.arms)
        for scene in self.collisions:
            scene.transfer_monitor = self.transfer_monitor
        self.planners = tuple(Planner(arm.robot, scene) for arm, scene in zip(self.arms, self.collisions, strict=True))
        secondary_flange = closing.robot.root + "/flange_link/SDKFlange"
        self.secondary_optical = (np.linalg.inv(pose(self.stage, secondary_flange))
                                  @ pose(self.stage, secondary_flange + "/WristColorOptical"))
        self.primary_from_optical = sequence.vision.flange_from_camera
        self.report = sequence.report["box_moves"] = {}

    def begin_green_attempt(self):
        """Enter the same collection mode when the full native sequence reaches the green leg."""
        if self.transfer_monitor is None and self.green_effort_control:
            self.transfer_monitor = TransferMonitor(self.sequence.output, self.sequence.report,
                                                   lambda: self.clock.steps * self.main.dt)
            self.contacts.transfer_monitor = self.transfer_monitor
            for scene in (*self.collisions, self.sequence.planner.collision):
                scene.transfer_monitor = self.transfer_monitor
            if self.vision_torque is not None:
                self.vision_torque.continue_on_slip = True
                self.vision_torque.features.continue_on_slip = True
                self.vision_torque.report["continue_on_slip"] = True

    def configure(self, vision):
        self.vision = vision
        args = self.sequence.args
        if self.side_calibration is not None:
            self.side_world_from_optical = np.asarray(self.side_calibration["world_from_color_optical"])
        if self.green_effort_control or args.vision_torque_residual or args.record_vision_torque:
            from isaac_vision_torque import IsaacVisionTorque

            self.vision_torque = IsaacVisionTorque(
                self.sequence.output, self.sequence.report,
                self.params.get("box_rgbd_geometry") or self.params["d435_box_tags"], (vision, vision),
                self.side_calibration, policy=args.vision_torque_residual, record=args.record_vision_torque,
                markerless=vision if self.markerless else None, record_transitions=self.green_effort_control,
                exploration_seed=args.vision_torque_explore_seed, ppo_seed=args.vision_torque_ppo_seed,
                dqn_seed=args.vision_torque_dqn_seed, dqn_epsilon=args.vision_torque_dqn_epsilon,
                continue_on_slip=self.transfer_monitor is not None,
            )
        self.support = {
            name: {support.name: support for support in calibration.supports}
            for name, calibration in vision.calibration.items()
        }
        masses = {"YellowBox": self.params["total_mass_kg"], "GreenBox": self.params["green_loaded_mass_kg"]}
        self.moves = {}
        for box, mass in masses.items():
            target = self.targets[box]
            weight = mass * 9.81
            minimum = max(6., weight / (2 * self.params["box_material"]["dynamic"]))
            direct_limit = None if box == "GreenBox" and self.green_effort_control else (minimum, minimum)
            self.moves[box, target] = BoxMove(self.support[box][target], .030, direct_limit,
                                             .0015, 2.5, .80 * weight, .15 * weight)
            if box == "GreenBox":
                self.green_static_normal_reference_n = minimum

    def frame(self, index, renders=6):
        arm = self.arms[index]
        flange = arm.robot.flange(arm.q())
        camera = self.sequence.cameras[0]
        if index == 1:
            if self.secondary_camera is None:
                wrist = WRIST.replace(self.main.robot.root, arm.robot.root, 1)
                self.secondary_camera = self.camera_factory(wrist, self.sequence.vision.resolution, depth=True)
                self.sequence.cameras.append(self.secondary_camera)
                renders = max(renders, 12)
            camera = self.secondary_camera
            # Express both calibrated optical poses in the station camera frame.
            flange = flange @ self.secondary_optical @ np.linalg.inv(self.primary_from_optical)
        bgr, depth = camera.capture_rgbd(renders)
        name = "opposite" if index == 1 and self.markerless else "wrist"
        return Keyframe(bgr, depth, flange, self.sequence.observation_clock(), name)

    def views(self, index=0, renders=6):
        first = self.frame(index, renders)
        if not self.markerless:
            return (first,)
        other = self.frame(1 - index, 0)
        side = self.side_stream.try_frame(self.side_world_from_optical, other.captured_at, "side")
        return (first, other) if side is None else (first, other, side)

    def pair(self, index):
        first = self.views(index)
        self.settle(.20)
        return (*first, *self.views(index))

    def sync_scene(self, which, source="", other_goal=None, load_advance=None):
        other = 1 - which
        arm = self.arms[other]
        cache = UsdGeom.XformCache()
        policy = self.collisions[which]
        policy.source = source
        # These native shapes are used solely for collision prediction. The
        # servo and shared acceptance use encoders, forces and D435 frames.
        frames = arm.robot.bodies(arm.q() if other_goal is None else other_goal, arm.gap())
        dynamic = {path for paths in self.paths.values() for path in paths}
        for path in dynamic:
            world_from_object = pose(self.stage, path, cache)
            if load_advance is not None and path in self.paths[self.box]:
                world_from_object[:3, 3] += load_advance
            frames[path] = world_from_object
        tubes = self.clock.tube_poses()
        if load_advance is not None:
            for path in self.contacts.box_payload & tubes.keys():
                tubes[path][:3, 3] += load_advance
        IsaacArm.update_obstacles(policy, frames)
        policy.update_tubes(tubes)
        return self.planners[which]

    def look_at(self, body, offset):
        center = apply(body, [.0625, .0625, -.003])
        eye = center + offset
        forward = (center - eye) / np.linalg.norm(center - eye)
        right = np.cross(forward, [0., 0., 1.])
        right /= np.linalg.norm(right)
        return transform(np.column_stack((right, np.cross(forward, right), forward)), eye)

    def view_box(self, box, support, *, expect_lid=True, allow_proud=False):
        body = self.support[box][support].world_from_body
        offsets = ((0., -.21, .20), (0., .21, .20), (-.17, .11, .23), (-.16, -.13, .25),
                   (-.07, .18, .22), (-.16, .13, .25), (.17, -.11, .21))
        key = box, support
        saved = self.look_at_joints.get(key)
        preferred = (0, 1) if support == "Dock_B" else (1, 0)
        candidates = [(i, None) for i in preferred]
        if saved is not None:
            candidates.append(saved)
        candidates.extend((i, offset) for i in preferred for offset in offsets)
        best = None
        attempted = []
        # Prefer a clear camera view when several poses can see the same box.
        # A predicted contact stays available if all the other views fail.
        approaches = [(index, target, False) for index, target in candidates]
        for index, target, contact_path in approaches:
            arm = self.arms[index]
            if target is not None:
                try:
                    planner = self.sync_scene(index)
                    if len(target) == 3:
                        optical = self.look_at(body, target)
                        calibration = self.primary_from_optical if index == 0 else self.secondary_optical
                        flange = optical @ np.linalg.inv(calibration)
                        goal = arm.robot.solve(flange[:3, 3], flange[:3, :3], arm.q())
                    else:
                        goal = target
                    def joint_path():
                        return planner.joint(arm.q(), goal, arm.gap())

                    path = joint_path() if contact_path else planner.collision.screen_path(joint_path)
                except PredictedContact:
                    if self.transfer_monitor is not None and not contact_path:
                        approaches.append((index, target, True))
                    continue
                except MotionError:
                    continue
                arm.run_path(path, .52, settle=.25)
            first = self.views(index, 10)
            attempted.append(first[0])
            measured = (self.vision.estimate_body(box, first, support=support) if self.markerless
                        else self.vision.body_pose(box, first[0]))
            if measured is None:
                continue
            for _ in range(2):
                self.settle(.20)
                latest = self.views(index)
                frames = (*first, *latest)
                result, _ = self.vision.inspect(frames)
                observed = result.get(box)
                at_support = observed is not None and observed.location == support
                if allow_proud and not at_support and observed is not None and observed.stable:
                    from green_box_placement import over_slot

                    aligned = self.vision.estimate_body(box, latest, support=support, minimum_views=2) if self.markerless else measured
                    at_support = aligned is not None and over_slot(aligned, self.support[box][support])
                if observed is not None and observed.stable and at_support:
                    best = frames
                    if observed.lid_stable or not expect_lid:
                        self.look_at_joints[key] = index, arm.q()
                        return frames
                first = latest
        if best is not None:
            return best
        path = self.sequence.output / "keyframes" / f"unresolved_{box}_{support}_rgbd.npz"
        np.savez_compressed(path, bgr=np.stack([frame.bgr for frame in attempted]),
                            depth_m=np.stack([frame.depth_m for frame in attempted]),
                            world_from_flange=np.stack([frame.world_from_flange for frame in attempted]))
        raise MotionError(f"The D435 cannot resolve {box} at {support} from a clear observation pose.")

    def view_vacant_dock(self):
        self.main.run_path(self.sync_scene(0).joint(self.main.q(), self.sequence.observe1, self.main.gap()), .52)
        return self.pair(0)

    def view_open_contents(self):
        planner = self.sync_scene(0)
        arm = self.main
        start, gap = arm.q(), arm.gap()
        park = self.sequence.observe1
        survey = arm.robot.flange(park)
        optical = survey @ self.primary_from_optical
        point = survey[:3, 3] + optical[:3, :3] @ [.080, .038, .025]
        goal = arm.robot.solve(point, survey[:3, :3], park)
        def plan_view():
            try:
                paths = [planner.joint(start, goal, gap)]
            except MotionError:
                # Clear the raised lid from the withdrawal pose before changing wrist attitude.
                flange = arm.robot.flange(start)
                for offset in ((0., 0., 0.), (0., -.035, 0.), (0., -.040, .025),
                               (-.035, -.040, .025), (0., -.045, .045)):
                    try:
                        if any(offset):
                            clear = planner.cartesian(start, flange[:3, 3] + offset, flange[:3, :3], gap)
                            paths, clear_joints = [clear], clear[-1]
                        else:
                            paths, clear_joints = [], start
                        paths.extend((planner.joint(clear_joints, park, gap), planner.joint(park, goal, gap)))
                    except MotionError as blocked:
                        failure = blocked
                        continue
                    break
                else:
                    raise failure
            return paths

        paths = planner.collision.prefer_clear_path(plan_view)
        for path in paths:
            arm.run_path(path, .42)
        for _ in range(12):
            frames = self.pair(0)
            boxes, _ = self.vision.inspect(frames)
            observed = boxes.get("GreenBox")
            if observed is not None and observed.stable and observed.lid_stable:
                if observed.lid_deg >= self.opening.open_stop_deg - 3.:
                    break
            self.settle(.30)
        return frames

    def box_keyframes(self, phase, *, move_to_observation):
        if phase is Phase.CLOSE:
            if self.markerless:
                if move_to_observation:
                    self.clock.state = State.OBSERVE_BOX
                    self.last_views = {"YellowBox": self.view_box("YellowBox", "Dock_B")}
                return self.last_views
            if move_to_observation and self.closing.closed_view_body is not None:
                self.clock.state = State.OBSERVE_BOX
                self.closing.view_closed_lid()
                return {"YellowBox": self.view_box("YellowBox", "Dock_B")}
            return self.closing.box_keyframes(phase, move_to_observation=move_to_observation)
        if not move_to_observation:
            return self.last_views
        self.clock.state = State.OBSERVE_BOX
        if phase is Phase.OPEN and self.opened:
            views = {"GreenBox": self.view_open_contents()}
        elif phase is Phase.OPEN:
            views = {"GreenBox": self.view_box("GreenBox", "Dock_B")}
        else:
            views = {}
            if "YellowBox" in self.relocated and "GreenBox" not in self.relocated:
                views[None] = self.view_vacant_dock()
            specs = (("GreenBox", "WhiteTable"), ("YellowBox", "Dock_B")) if phase is Phase.REMOVE else (
                ("YellowBox", "WhiteTable"), ("GreenBox", "WhiteTable"))
            for box, support in specs:
                location = self.targets[box] if box in self.relocated else support
                views[box] = self.view_box(box, location, expect_lid=box == "YellowBox" or phase is Phase.INSTALL)
        self.last_views = views
        return views

    def box_telemetry(self, box):
        if box == self.box:
            frames = self.views() if self.markerless else (self.frame(0), self.frame(1))
        else:
            frames = tuple(reversed(self.last_views.get(box, ())))
        effort_control = box == "GreenBox" and self.green_effort_control
        readings = self.pad_load_feedback() if box == self.box else np.zeros((2, 2))
        grippers = tuple(arm.robot.flange(arm.q()) for arm in self.arms)
        gaps = tuple(float(arm.gap()[1] - arm.gap()[2]) for arm in self.arms)
        if box == self.box:
            for world_from_gripper, center in zip(grippers, self.contact_centers, strict=True):
                world_from_gripper[:3, 3] = apply(world_from_gripper, center)
            self.measured_pads = np.array([gripper[:3, 3] for gripper in grippers])
            self.grip_frames = frames
            normal_key = "last_estimated_squeeze_N" if effort_control else "last_gripper_force_N"
            vertical_key = "last_estimated_vertical_load_N" if effort_control else "last_gripper_vertical_N"
            self.report[box].update({normal_key: readings[:, 0].tolist(), vertical_key: readings[:, 1].tolist(),
                                     "last_gripper_gap_m": gaps})
            if effort_control:
                self.report[box]["last_estimated_yaw_moment_Nm"] = readings[:, 2].tolist()
                self.record_green_physics()
            if self.vision_torque is not None and box == "GreenBox":
                self.observe_vision_torque(frames)
        normal = None if effort_control else tuple(readings[:, 0])
        return BoxTelemetry(frames, grippers, normal, gaps, float(readings[:, 1].sum()),
                            arm_sampled_at=self.sequence.observation_clock(), arm_vertical_forces_n=tuple(readings[:, 1]))

    @property
    def estimates_green_pad_load(self):
        return self.box == "GreenBox" and self.green_effort_control

    def sample_pad_effort(self):
        if self.clock.steps % 4:
            return
        rotation = self.body_goal[:3, :3]
        loads = []
        for arm, pad, local_inward, bias in zip(self.arms, self.contact_centers, self.inward,
                                                self.effort_bias_nm, strict=True):
            q = arm.q()
            point = apply(arm.robot.flange(q), pad)
            linear, angular = arm.robot.point_jacobians(q, point)
            loads.append(opposed_load(linear, arm.joint_efforts() - bias, rotation @ local_inward,
                                      yaw_jacobian=angular[2],
                                      angular_jacobian=angular if self.resolve_pad_moments else None))
        self.effort_history.append((self.clock.steps, loads))
        self.audit_green_contact()

    def pad_load_feedback(self):
        if not self.estimates_green_pad_load:
            return self.contacts.box_feedback()
        if not self.effort_history or self.clock.steps - self.effort_history[-1][0] > 8:
            raise MotionError("Fresh rotary-joint effort is unavailable for the opposed green-box grip.")
        return np.median([loads for _, loads in self.effort_history], axis=0)

    def audit_green_contact(self):
        """Record the simulator witness without feeding its values to the controller."""
        audit = self.report["GreenBox"]["physx_contact_audit"]
        actual = self.contacts.box_feedback()
        audit["last_sample_s"] = self.clock.steps * self.main.dt
        audit["last_sample_phase"] = self.clock.state.value
        audit["last_normal_N"] = actual[:, 0].tolist()
        audit["last_vertical_N"] = actual[:, 1].tolist()
        if self.clock.state in (State.LIFT_BOX, State.CARRY_BOX):
            normal = actual[:, 0]
            low = audit.get("min_normal_during_lift_or_carry_N", normal)
            audit["min_normal_during_lift_or_carry_N"] = np.minimum(low, normal).tolist()
            if np.any(normal < self.green_static_normal_reference_n):
                audit["below_reference_samples"] += 1
                if "first_below_reference" not in audit:
                    audit["first_below_reference"] = {"simulation_s": self.clock.steps * self.main.dt,
                                                      "phase": self.clock.state.value, "normal_N": normal.tolist()}

    def write_green_transfer_witness(self, outcome):
        """Snapshot native contact and payload after the station has committed the outcome."""
        audit = self.report.get("GreenBox", {}).get("physx_contact_audit", {})
        normal = audit.get("last_normal_N")
        reference = self.green_static_normal_reference_n
        cache = UsdGeom.XformCache()
        body = pose(self.stage, self.paths["GreenBox"][0], cache)
        body_from_world = np.linalg.inv(body)
        origins = {}
        for prim in self.stage.GetPrimAtPath("/World/Tubes").GetChildren():
            if prim.GetName().startswith("Green_") and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                world_origin = pose(self.stage, str(prim.GetPath()), cache)[:3, 3]
                origins[prim.GetName()] = apply(body_from_world, world_origin).tolist()
        witness = {
            "schema": 1, "box": "GreenBox", "status": outcome["status"], "phase": outcome["phase"],
            "simulation_s": outcome["simulation_s"], "reason": outcome["reason"],
            "last_contact_sample_s": audit.get("last_sample_s"), "last_contact_phase": audit.get("last_sample_phase"),
            "static_reference_per_hand_N": reference, "last_normal_N": normal,
            "last_normal_below_reference": None if normal is None else [value < reference for value in normal],
            "world_from_body": body.tolist(), "active_green_vials": len(origins), "vial_origins_in_body_m": origins,
        }
        if self.markerless:
            bounds = self.params["box_rgbd_geometry"]["boxes"]["GreenBox"]["body_bounds_m"]
            low, high = np.asarray(bounds)
            witness["body_bounds_m"] = bounds
            witness["vial_origins_outside_body_bounds"] = [
                name for name, point in origins.items() if np.any(point < low) or np.any(point > high)]
        path = self.sequence.output / "green_transfer_audit.json"
        with path.open("x") as stream:
            json.dump(witness, stream, indent=2, allow_nan=False)
            stream.write("\n")

    def record_green_physics(self):
        actual = self.contacts.box_feedback()
        support_history = self.contacts.box_support_history
        witness = {"t_s": self.clock.steps * self.main.dt, "phase": self.clock.state.value,
                   "world_from_box": pose(self.stage, self.paths["GreenBox"][0]).tolist(),
                   "arm_joints_rad": [arm.q().tolist() for arm in self.arms],
                   "gripper_joints_m": [arm.gap().tolist() for arm in self.arms],
                   "normal_N": actual[:, 0].tolist(), "vertical_N": actual[:, 1].tolist(),
                   "support_vertical_N": {name: float(np.mean([tick.get(path, 0.) for tick in support_history]))
                                          for name, path in self.support_paths.items()} if support_history else {}}
        with (self.sequence.output / "green_physx_audit.jsonl").open("a") as stream:
            stream.write(json.dumps(witness, allow_nan=False) + "\n")

    @property
    def residual_active(self):
        return self.clock.state in (State.LIFT_BOX, State.CARRY_BOX) or self.guiding_with_residual

    def observe_vision_torque(self, frames, *, new_grasp=False):
        phase = self.clock.state
        active = self.residual_active and not new_grasp
        anchor = phase is State.GRIP_BOX or new_grasp
        if not (anchor or active):
            return
        now = self.sequence.observation_clock()
        torques = np.stack([arm.joint_efforts() for arm in self.arms])
        if self.markerless:
            side = next((frame for frame in frames if frame.camera_name == "side"), None)
        else:
            side = self.side_stream.try_frame(self.side_world_from_optical, now)
        self.vision_torque.observe(self.box, (*frames[:2], side), self.measured_pads, torques, now,
                                   phase.name, anchor=anchor, active=active, body_seed=self.body_goal)

    def single_view_guidance(self, box, frames):
        """Use the station-side depth image while the side grips hide both wrist views."""
        if not self.guiding_with_residual or not self.markerless:
            return None
        side = tuple(frame for frame in frames if frame.camera_name == "side")
        body = self.vision.estimate_body(box, side, seed=self.body_goal)
        if body is not None:
            self.transfer_monitor.record("side_camera_guidance", "The side RGB-D camera located the box during insertion.")
        return body

    def save_grip_frames(self, stage):
        path = self.sequence.output / "keyframes" / f"{self.box}_{stage}_rgbd.npz"
        save_rgbd_keyframes(path, self.grip_frames)

    def settle(self, seconds):
        self.clock.hold(seconds, servo_feedback=self.sample_pad_effort if self.estimates_green_pad_load else None)

    def stop_arms(self):
        for arm in self.arms:
            arm.command(arm.q(), np.zeros(6))
        if self.box is not None and self.grip_frames:
            self.save_grip_frames("stopped")

    def hold_commands(self):
        for arm, target in zip(self.arms, self.commanded, strict=True):
            arm.command(target, np.zeros(6))

    def hover_joints(self, index, position, attitude, seed, inward, planner, *, allow_direct=True):
        return planner.collision.prefer_clear_path(lambda: self.plan_hover(index, position, attitude, seed, inward,
                                                                          planner, allow_direct=allow_direct))

    def plan_hover(self, index, position, attitude, seed, inward, planner, *, allow_direct):
        arm = self.arms[index]
        start, gap = arm.q(), arm.gap()
        goal = arm.robot.solve(position, attitude, seed)
        if allow_direct:
            try:
                return [planner.joint(start, goal, gap)]
            except MotionError as error:
                failure = error
        for standoff, height in ((.055, .09), (.075, .09), (.04, .09), (.055, .135), (.10, .135)):
            vertical = np.array([0., 0., height])
            try:
                upper = arm.robot.solve(position + vertical - inward * standoff, attitude, goal)
                approach = arm.robot.solve(position + vertical, attitude, upper)
                return [planner.joint(start, upper, gap), planner.joint(upper, approach, gap),
                        planner.cartesian(approach, position, attitude, gap, fine=True)]
            except MotionError as error:
                failure = error
        raise failure

    def grip_opposed_sides(self, box, world_from_box):
        self.box = box
        self.grip_frames = ()
        self.clock.state = State.GRIP_BOX
        self.report[box] = {"source_pose_d435": world_from_box.tolist()}
        box_path, lid_path = self.paths[box]
        self.contacts.box_body = box_path
        self.contacts.box_supports = tuple(self.support_paths.values())
        prefix = "/World/Tubes/Rack_B_" if box == "YellowBox" else "/World/Tubes/Green_"
        tubes = {shape.owner for shape in self.collisions[0].tubes if shape.owner.startswith(prefix)}
        if box == "YellowBox":
            tubes.add(self.sequence.source_path)
        self.contacts.box_payload = {box_path, lid_path, *tubes}
        self.contacts.watch_box_contacts((box_path, lid_path))
        self.contacts.box_history.clear()
        self.contacts.box_pad_history.clear()
        self.contacts.box_support_history.clear()
        source = self.support[box][self.sources[box]]
        source_reference = source.world_from_body
        reference = self.support[box]["Dock_B"].world_from_body
        self.clamp_target_n = YELLOW_CARRY_CLAMP_N if box == "YellowBox" else CLAMP_N
        self.pad_reference = None
        if box == "YellowBox" or self.estimates_green_pad_load:
            # Preserve the observed center and heading while using the calibrated source normal.
            up = source_reference[:3, 2]
            heading = world_from_box[:3, 0] - (world_from_box[:3, 0] @ up) * up
            heading /= np.linalg.norm(heading)
            attitude = np.column_stack((heading, np.cross(up, heading), up))
            center = apply(world_from_box, BOX_CENTER_IN_BODY_M)
            world_from_box = transform(attitude, center - attitude @ BOX_CENTER_IN_BODY_M)
            self.report[box]["support_normal_contact_pose"] = world_from_box.tolist()
        self.body_goal = world_from_box.copy()
        self.local_grips = []
        self.contact_centers = []
        self.inward = []
        self.wrist_trim_rad = 0.
        self.yaw_trim_rad = np.zeros(2)
        for i, (arm, row) in enumerate(zip(self.arms, self.grips[box], strict=True)):
            attitude = np.asarray(row["tool_attitude_world"])
            normal = np.array([0., row["opposed_sign"], 0.])
            pad = leading_pad(self.pads[i], attitude, normal)
            self.contact_centers.append(pad)
            position = (np.asarray(row["flange_touch_world_m"]) +
                        attitude @ (np.asarray(row["pad_in_sdk_m"]) - pad))
            position += source_reference[:3, 3] - reference[:3, 3]
            position[2] += self.params.get("optical_plate_height_offset_m", 0.)
            local = np.linalg.inv(source_reference) @ transform(attitude, position)
            self.local_grips.append(local)
            self.inward.append(source_reference[:3, :3].T @ normal)
            target = world_from_box @ local
            inward = world_from_box[:3, :3] @ self.inward[-1]
            planner = self.sync_scene(i, box_path)
            arm.set_gap(planner, self.grip_openings_m[i])
            paths = self.hover_joints(i, target[:3, 3] - .007 * inward, target[:3, :3],
                                     row["ready_joints_rad"], inward, planner)
            for path in paths:
                arm.run_path(path, .44)
        self.inset = np.full(2, -.007)
        self.commanded = tuple(arm.q() for arm in self.arms)
        low = self.moves[box, self.targets[box]].min_grip_force_n
        if self.estimates_green_pad_load:
            self.hold_commands()
            self.clock.hold(.20)
            self.effort_bias_nm = np.stack([arm.joint_efforts() for arm in self.arms])
            self.effort_history.clear()
            self.report[box].update(
                feedback="encoder pose and biased rotary-joint effort projected at the pad",
                unloaded_joint_effort_nm=self.effort_bias_nm.tolist(),
                physx_contact_audit={"static_reference_per_hand_N": self.green_static_normal_reference_n,
                                     "below_reference_samples": 0})
            self.settle(.08)
            low = (self.clamp_target_n - 1.,) * 2

        def in_grip_band(reading):
            return np.all(reading >= low) and max(reading) < 13.5

        consecutive = 0
        for _ in range(185):
            self.servo(self.body_goal)
            forces = self.pad_load_feedback()[:, 0]
            consecutive = consecutive + 1 if in_grip_band(forces) else 0
            if consecutive >= 10:
                break
        if 0 < consecutive < 10 and self.estimates_green_pad_load and getattr(self, "acquiring", False):
            # The last approach increment can enter the band just as the moving sweep ends.
            self.hold_commands()
            for _ in range(10):
                self.settle(CONTROL_TICKS * self.main.dt)
                forces = self.pad_load_feedback()[:, 0]
                if not in_grip_band(forces):
                    break
            else:
                consecutive = 10
                self.report[box]["grasp_confirmed_at_rest"] = True
        if consecutive < 10:
            record_or_raise(self, "unsettled_grasp", MotionError(f"Opposed squeeze feedback did not settle ({forces.round(2).tolist()} N)."),
                            estimated_N=forces.tolist())
        key = "grasp_estimated_squeeze_N" if self.estimates_green_pad_load else "verified_grip_force_N"
        self.report[box][key] = forces.tolist()
        self.hold_commands()
        if box == "YellowBox":
            self.establish_carry_reserve(source)
        elif self.estimates_green_pad_load:
            self.establish_green_preload(source)

    def establish_green_preload(self, support, *, load_fraction=.42):
        """Take up vertical contact compliance while the table still supports the load."""
        local_up = self.body_goal[:3, :3].T @ [0., 0., 1.]
        original = np.array([local[:3, 3] for local in self.local_grips])
        offsets = np.zeros(2)
        # Leave the table carrying part of the weight while taking up pad compliance.
        fractions = np.broadcast_to(np.asarray(load_fraction, dtype=float), (2,))
        if not np.isfinite(fractions).all() or np.any(fractions <= 0.) or fractions.sum() >= 1.:
            raise ValueError("The two preload shares must be positive and leave weight on the source.")
        target = fractions * self.params["green_loaded_mass_kg"] * 9.81
        stable = 0
        preload = self.report["GreenBox"]["supported_preload"] = {
            "target_per_hand_N": float(target[0]) if np.isscalar(load_fraction) else target.tolist()}
        for step in range(150):
            loads = self.pad_load_feedback()
            vertical = loads[:, 1]
            preload.update(step=step, estimated_vertical_N=vertical.tolist(), offsets_m=offsets.tolist())
            error = target - vertical
            within = np.all(np.abs(error) <= .22) and np.min(loads[:, 0]) >= self.clamp_target_n - 1.5
            stable = stable + 1 if within else 0
            if stable >= 4 or step % 20 == 0:
                frames = self.box_telemetry(self.box).frames
                if self.markerless:
                    body = self.vision.estimate_body(self.box, frames, seed=self.body_goal, minimum_views=2)
                else:
                    body = next((pose for frame in frames if (pose := self.vision.body_pose(self.box, frame))
                                 is not None), None)
                if body is None:
                    record_or_raise(self, "preload_visibility",
                                    MotionError("RGB-D lost the supported green-box pose during preload."))
                elif not support.contains(body):
                    record_or_raise(self, "preload_motion", MotionError("The visible box moved during preload."))
                if stable >= 4:
                    self.hold_commands()
                    return
            offsets += np.clip(.000025 * error, -.000055, .000055)
            if np.max(np.abs(offsets)) > .005 or abs(offsets[0] - offsets[1]) > .0016:
                break
            for local, initial, offset in zip(self.local_grips, original, offsets, strict=True):
                local[:3, 3] = initial + offset * local_up
            self.servo(self.body_goal)
        record_or_raise(self, "preload",
                        MotionError("The green box could not establish a balanced partial lift on the table."))

    def establish_carry_reserve(self, support):
        """Build force reserve on the original support before taking the trial-lift reference."""
        stable = 0
        for _ in range(65):
            pressure = self.contacts.box_feedback()[:, 0]
            stable = stable + 1 if np.all((10.15 <= pressure) & (pressure <= 13.5)) else 0
            if stable == 4:
                break
            self.servo(self.body_goal)
        else:
            raise MotionError("The additional clamp reserve did not settle on both sides of the source.")
        for _ in range(3):
            frames = self.box_telemetry(self.box).frames
            if self.markerless:
                fused = self.vision.estimate_body(self.box, frames, seed=self.body_goal, minimum_views=2)
                poses = [] if fused is None else [fused]
            else:
                poses = [view for frame in frames if (view := self.vision.body_pose(self.box, frame)) is not None]
            if poses and all(support.contains(view) for view in poses):
                self.hold_commands()
                self.report[self.box]["supported_force_reserve_N"] = pressure.tolist()
                return
        raise MotionError("The D435 did not confirm the original support after establishing clamp reserve.")

    def set_grip_force_offset(self, offset_n):
        """Refresh a force request without directly commanding motion or opening either hand."""
        if not np.isfinite(offset_n) or not 0. <= offset_n <= ACTION_N[-1]:
            raise ValueError("The requested grip-force offset is outside its calibrated envelope.")
        self._grip_force_offset_n = float(offset_n)
        self._grip_force_step = self.clock.steps

    @property
    def grip_force_offset_n(self):
        elapsed = (self.clock.steps - self._grip_force_step) * self.main.dt
        if self.clock.state is State.CARRY_BOX and 0. <= elapsed <= MAX_SAMPLE_INTERVAL_S:
            return self._grip_force_offset_n
        return 0.

    def servo(self, body, *, adjust=True):
        bump_applied = False
        if adjust:
            force_target = self.clamp_target_n
            loads = self.pad_load_feedback()
            forces = loads[:, 0]
            offset = self.grip_force_offset_n
            if offset:
                force_target = limit_target_force(force_target, forces, offset)
                bump_applied = bool(np.any(force_target > self.clamp_target_n))
            change = np.clip((force_target - forces) * .000011, -.000095, .000095)
            self.inset = np.clip(self.inset + change, -.012, .006)
            if np.all(forces > 2.):
                if self.estimates_green_pad_load:
                    # The yaw moment reveals which end of the two-finger contact is loaded.
                    turn = -.012 * loads[:, 2]
                else:
                    pad_forces = self.contacts.box_pad_feedback()
                    turn = -.00024 * (pad_forces[:, 0] - pad_forces[:, 1])
                self.yaw_trim_rad = np.clip(self.yaw_trim_rad + np.clip(turn, -.0013, .0013), -.035, .035)
        target = []
        correction = 0.
        record_action = self.vision_torque is not None and self.box == "GreenBox" and self.residual_active
        if record_action:
            correction = self.vision_torque.offset_m(self.sequence.observation_clock())
        grasp_axis = body[:3, :3] @ self.inward[0]
        trim = Rotation.from_rotvec(self.wrist_trim_rad * grasp_axis).as_matrix()
        for arm, local, inward, inset, pad, yaw in zip(self.arms, self.local_grips, self.inward, self.inset,
                                                       self.contact_centers, self.yaw_trim_rad, strict=True):
            flange = body @ local
            position = flange[:3, 3] + (inset + correction) * (body[:3, :3] @ inward)
            attitude = trim @ Rotation.from_rotvec(yaw * body[:3, 2]).as_matrix() @ flange[:3, :3]
            position += (flange[:3, :3] - attitude) @ pad
            target.append(arm.robot.solve(position, attitude, arm.q()))
        source = self.paths[self.box][0]
        advance = body[:3, 3] - self.body_goal[:3, 3]
        for i, arm in enumerate(self.arms):
            planner = self.sync_scene(i, source, target[1 - i], advance)
            midpoint = .5 * (self.commanded[i] + target[i])
            planner.collision.require_clear(midpoint, arm.gap(), fingers_touch=True)
            planner.collision.require_clear(target[i], arm.gap(), fingers_touch=True)
        velocity = (np.asarray(target) - self.commanded) / (CONTROL_TICKS * self.main.dt)
        if np.max(np.abs(velocity)) > 1.2:
            record_or_raise(self, "trajectory_speed",
                            MotionError("The opposed-grip trajectory exceeded its joint speed limit."))
        for tick in range(1, CONTROL_TICKS + 1):
            for arm, q, dq in zip(self.arms, self.commanded, velocity, strict=True):
                arm.command(q + dq * tick * self.main.dt, dq)
            if tick == 1 and record_action:
                self.vision_torque.record_action(self.sequence.observation_clock(), correction)
            self.clock.advance(servo_feedback=self.sample_pad_effort if self.estimates_green_pad_load else None)
        self.commanded = target
        self.body_goal = body.copy()
        normal = self.pad_load_feedback()[:, 0]
        if self.estimates_green_pad_load and self.transfer_monitor is None and np.max(normal) > 19.:
            before = normal.tolist()
            self.hold_commands()
            self.settle(.10)
            normal = self.pad_load_feedback()[:, 0]
            self.report[self.box].setdefault("effort_overload_rechecks", []).append({
                "simulation_s": self.clock.steps * self.main.dt,
                "moving_estimate_N": before,
                "stationary_estimate_N": normal.tolist(),
            })
        if bump_applied and np.max(normal) > MEASURED_FORCE_MAX_N:
            record_or_raise(self, "residual_overload",
                            MotionError(f"The measured clamp load exceeded {MEASURED_FORCE_MAX_N:.1f} N with the grip residual."))
        if np.max(normal) > 19.:
            record_or_raise(self, "squeeze_overload",
                            MotionError(f"The opposed squeeze exceeded 19 N ({np.max(normal):.2f} N)."))

    def stabilize_lift_grip(self, during):
        estimated = self.estimates_green_pad_load
        minimum = (self.green_static_normal_reference_n if estimated else
                   np.asarray(self.moves[self.box, self.targets[self.box]].min_grip_force_n))
        if self.transfer_monitor is not None:
            forces = self.pad_load_feedback()[:, 0]
            if np.any(forces < minimum):
                self.transfer_monitor.record("low_trial_grip", "Grip was below its static reference during lift.",
                                             estimated_N=forces.tolist())
            return
        for _ in range(8):
            forces = self.pad_load_feedback()[:, 0]
            if not estimated and np.any(forces < minimum):
                record_or_raise(self, "trial_grip",
                                MotionError(f"Opposed grip fell below the trial-lift limit ({forces.round(2).tolist()} N)."))
            if np.all(forces >= minimum + .65):
                return
            self.servo(self.body_goal)
            if estimated:
                self.track_with_wrist_trim(during)
        record_or_raise(self, "trial_grip",
                        MotionError("The opposed grip could not stabilize at the current lift height."))

    def track_with_wrist_trim(self, during):
        measured, load = during()
        grasp_axis = self.body_goal[:3, :3] @ self.inward[0]
        deviation = Rotation.from_matrix(measured[:3, :3] @ self.body_goal[:3, :3].T).as_rotvec()
        tilt = float(deviation @ grasp_axis)
        move = self.moves[self.box, self.targets[self.box]]
        limit = np.deg2rad(move.max_rotation_slip_deg)
        available = min(.030, .8 * max(0., limit - abs(tilt)))
        target = float(np.clip(-.65 * tilt, -available, available))
        self.wrist_trim_rad = .65 * self.wrist_trim_rad + .35 * target
        if (self.pad_reference is not None and self.clock.state in {State.LIFT_BOX, State.CARRY_BOX}
                and measured[2, 3] - self.clamped_source_z > .0025 and load >= move.min_airborne_load_n):
            self.follow_contact_sites(measured, grasp_axis)
        return measured, load

    def contact_displacement(self, measured):
        return self.measured_pads - apply(measured, self.pad_reference)

    def trim_during_motion(self, during):
        try:
            self.track_with_wrist_trim(during)
        except BoxPoseUnavailable as error:
            record_or_raise(self, "travel_visibility", error)

    def follow_contact_sites(self, measured, grasp_axis):
        error = self.contact_displacement(measured)
        self.filtered_pad_drift = .55 * self.filtered_pad_drift + .45 * error
        drift = self.filtered_pad_drift - (self.filtered_pad_drift @ grasp_axis)[:, None] * grasp_axis
        # Preserve common horizontal motion. The trial lift also retains its mean vertical motion.
        drift[:, :2] -= drift[:, :2].mean(axis=0)
        if self.clock.state is State.LIFT_BOX:
            drift[:, 2] -= drift[:, 2].mean()
        scaled = np.sign(drift) * np.maximum(abs(drift) - .00012, 0.)
        limits = np.array([.0016, .00020, .00085])
        step = np.clip(-.32 * scaled, -.00018, .00018)
        self.pad_trim_world = np.clip(self.pad_trim_world + step, -limits, limits)
        local_trim = self.pad_trim_world @ self.body_goal[:3, :3]
        for target, local in zip(self.contact_local_initial + local_trim, self.local_grips, strict=True):
            local[:3, 3] = target

    def travel(self, goal, speed, during, *, trial_lift=False):
        initial = self.body_goal.copy()
        delta = goal[:3, 3] - initial[:3, 3]
        travel_rot = Rotation.from_matrix(initial[:3, :3].T @ goal[:3, :3]).as_rotvec()
        duration = 1.5 * max(np.linalg.norm(delta) / speed, np.linalg.norm(travel_rot) / .17)
        count = max(1, int(np.ceil(duration / (CONTROL_TICKS * self.main.dt))))
        for tick, ratio in enumerate(np.linspace(0., 1., count + 1)[1:], 1):
            if trial_lift:
                self.stabilize_lift_grip(during)
            progress = ratio**2 * (3. - 2. * ratio)
            attitude = initial[:3, :3] @ Rotation.from_rotvec(progress * travel_rot).as_matrix()
            self.servo(transform(attitude, initial[:3, 3] + progress * delta))
            if tick % (2 if trial_lift else 4) == 0:
                self.trim_during_motion(during)
        self.hold_commands()

    def lift_together(self, meters, *, during):
        if self.box == "YellowBox" or self.estimates_green_pad_load:
            measured, _ = during()
            self.pad_reference = apply(np.linalg.inv(measured), self.measured_pads)
            self.clamped_source_z = float(measured[2, 3])
            self.contact_local_initial = np.array([local[:3, 3] for local in self.local_grips])
            self.filtered_pad_drift = np.zeros((2, 3))
            self.pad_trim_world = np.zeros((2, 3))
        self.save_grip_frames("clamped")
        self.clock.state = State.LIFT_BOX
        goal = self.body_goal.copy()
        goal[2, 3] += meters
        try:
            self.travel(goal, .010, during, trial_lift=True)
            measured, load = during()
        finally:
            self.save_grip_frames("trial_lift")
        self.report[self.box].update(trial_pose_d435=measured.tolist(), trial_gripper_vertical_load_N=load)

    def carry_together(self, world_from_box, world_from_goal, *, during):
        self.clock.state = State.CARRY_BOX
        if self.pad_reference is not None:
            for _ in range(9):
                measured, _ = self.track_with_wrist_trim(during)
                if max(np.linalg.norm(self.contact_displacement(measured), axis=1)) <= .0012:
                    break
                self.servo(self.body_goal)
        route = self.routes[self.box]
        baseline = np.asarray(self.report[self.box]["source_pose_d435"])
        origin_z = baseline[2, 3]
        goal = self.body_goal.copy()
        goal[2, 3] += origin_z + route["height_m"] - world_from_box[2, 3]
        self.travel(goal, .025, during)
        destination_center = apply(world_from_goal, BOX_CENTER_IN_BODY_M)
        heights = [(x, y, route["height_m"]) for x, y in route.get("via_xy_m", ())]
        heights.extend(route.get("via_xy_and_lift_m", ()))
        heights.append((*destination_center[:2], route.get("goal_hover_lift_m", route["height_m"])))
        for x, y, height in heights:
            target = transform(world_from_goal[:3, :3], np.r_[x, y, origin_z + height]
                               - world_from_goal[:3, :3] @ BOX_CENTER_IN_BODY_M)
            observed, _ = self.track_with_wrist_trim(during)
            target[:3, 3] += self.body_goal[:3, 3] - observed[:3, 3]
            self.travel(target, .040, during)
        self.clock.state = State.SEAT_BOX
        observed, _ = self.track_with_wrist_trim(during)
        target = world_from_goal.copy()
        target[2, 3] += .010
        target[:3, 3] += self.body_goal[:3, 3] - observed[:3, 3]
        self.travel(target, .014, during)
        move = self.moves[self.box, self.targets[self.box]]
        for _ in range(60):
            observed, load = self.track_with_wrist_trim(during)
            if move.support.contains(observed) and load <= move.max_supported_load_n:
                self.unload_hands_at_support(move, during=during)
                return
            if observed[2, 3] < world_from_goal[2, 3] - .001 or self.body_goal[2, 3] <= target[2, 3] - .013:
                break
            lower = self.body_goal.copy()
            lower[2, 3] -= .00025
            lower[:2, 3] += np.clip(.20 * (world_from_goal[:2, 3] - observed[:2, 3]), -.00015, .00015)
            self.servo(lower)
        record_or_raise(self, "support_approach",
                        MotionError("The loaded box did not reach the support with the arms unloaded."))

    def unload_hands_at_support(self, move, *, during):
        """Reduce residual hand forces without lowering the box against the support."""
        original = np.array([local[2, 3] for local in self.local_grips])
        offsets = np.zeros(2)
        # Leave a small force margin for the separate stationary release check.
        target_load = .96 * move.max_supported_load_n

        def supported_sample():
            try:
                observed, load = during()
            except BoxPoseUnavailable as error:
                record_or_raise(self, "unload_visibility", error)
                vertical = self.pad_load_feedback()[:, 1]
                return None, float(vertical.sum()), vertical
            if not move.support.contains(observed) or load >= move.min_airborne_load_n:
                record_or_raise(self, "support_unload",
                                MotionError("The destination support was not confirmed while unloading the hands."))
            return observed, load, self.pad_load_feedback()[:, 1]

        self.hold_commands()
        self.settle(.08)
        for corrections in range(128):
            observed, load, vertical = supported_sample()
            if np.abs(vertical).sum() <= target_load:
                self.hold_commands()
                self.settle(.25)
                observed, load, vertical = supported_sample()
                if np.abs(vertical).sum() <= target_load:
                    self.save_grip_frames("seat")
                    self.report[self.box].update(pre_release_pose_d435=None if observed is None else observed.tolist(),
                                                 pre_release_gripper_vertical_load_N=load,
                                                 pre_release_each_hand_vertical_force_N=vertical.tolist(),
                                                 unloading_corrections=corrections)
                    return
            offsets += np.clip(-.000010 * vertical, -.000028, .000028)
            if np.max(np.abs(offsets)) > .0018:
                break
            for local, height in zip(self.local_grips, original + offsets, strict=True):
                local[2, 3] = height
            self.servo(self.body_goal, adjust=False)
            self.hold_commands()
            # The feedback averages the most recent sixteen physics samples.
            self.settle(.08)
        record_or_raise(self, "support_unload",
                        MotionError("Both hands did not unload within the qualified support motion."))

    def release_both(self):
        initial = self.inset.copy()
        for ratio in np.linspace(0., 1., 44)[1:]:
            self.inset = initial * (1. - ratio) - .012 * ratio
            self.servo(self.body_goal, adjust=False)
        self.hold_commands()
        self.settle(.18)
        pressure = self.pad_load_feedback()[:, 0]
        if np.max(pressure) > .18:
            record_or_raise(self, "release_pressure",
                            MotionError("The released fingers are still pressing on the supported box."))
        key = "released_estimated_squeeze_N" if self.estimates_green_pad_load else "released_grip_forces_N"
        self.report[self.box][key] = pressure.tolist()
        self.relocated.add(self.box)
        self.contacts.box_body = None
        self.contacts.box_payload.clear()
        self.contacts.box_history.clear()
        self.contacts.box_pad_history.clear()
        self.contacts.watch_box_contacts(())
        self.box = None
        self.retreat_to_survey()

    def press_and_verify_seat(self, lid_closed_deg):
        from green_box_placement import press_and_verify_seat

        press_and_verify_seat(self, lid_closed_deg)

    def retreat_to_survey(self):
        for index, arm in enumerate(self.arms):
            planner = self.sync_scene(index)
            paths = planner.collision.prefer_clear_path(lambda: self.plan_retreat(index, arm, planner))
            for path in paths:
                arm.run_path(path, .44)

    def plan_retreat(self, index, arm, planner):
        start, gap = arm.q(), arm.gap()
        try:
            paths = [planner.joint(start, self.parked[index], gap)]
        except MotionError as error:
            failure = error
            flange = arm.robot.flange(start)
            outward = -(self.body_goal[:3, :3] @ self.inward[index])
            offsets = []
            for setback, rise in ((.025, .038), (.025, .065), (.043, .038), (.043, .065)):
                horizontal = outward * setback
                offsets.append((horizontal, horizontal + [0., 0., rise]))
            # At the low dock pose a constant-height retreat can hit an arm joint limit.
            for setback, rise in ((0., .038), (.010, .045), (0., .065), (.020, .070)):
                offsets.append((outward * setback + [0., 0., rise],))
            for waypoints in offsets:
                try:
                    paths, q = [], start
                    for offset in waypoints:
                        path = planner.cartesian(q, flange[:3, 3] + offset, flange[:3, :3], gap)
                        paths.append(path)
                        q = path[-1]
                    paths.append(planner.joint(q, self.parked[index], gap))
                except MotionError as blocked:
                    failure = blocked
                    continue
                break
            else:
                raise failure
        return paths

    def follow_lid_arc(self, points, *, opening):
        if not opening:
            self.closing.follow_lid_arc(points, opening=False)
            return
        self.clock.state = State.OPEN_LID
        self.contacts.lid_history.clear()
        self.contacts.lid_mode = "open_approach"
        lid = self.paths["GreenBox"][1]
        self.contacts.watch_box_contacts((lid,))
        arm = self.main
        planner = self.sync_scene(0, lid)
        first = points[0]
        attitude = first.flange[:3, :3]
        initial = first.flange[:3, 3]
        try:
            arm.set_gap(planner)
            seed = self.opening.candidate["approach_joints_rad"]
            ready = initial + .0005 * first.outward + [0., -.007, -.004]
            for path in self.hover_joints(0, ready, attitude, seed, np.array([0., 1., 0.]), planner,
                                          allow_direct="GreenBox" not in self.relocated):
                arm.run_path(path, .34)
            self.contacts.lid_mode = "open_press"
            for clearance in np.linspace(.0025, -.0014, 17):
                self.sync_scene(0, lid)
                near = initial + clearance * first.outward
                arm.run_path(planner.cartesian(arm.q(), near, attitude, arm.gap(), fine=True,
                                               fingers_touch=True), .17, settle=.025)
                if self.contacts.lid_feedback() >= .012:
                    break
            else:
                record_or_raise(self, "lid_contact",
                                MotionError("The fingertip did not acquire the underside of the green lid."))
            current = arm.q()
            compression = .0004
            ticks = 6
            contact_gap, peak = 0, 0.
            for point in points[1:]:
                self.sync_scene(0, lid)
                force = self.contacts.lid_feedback()
                compression = float(np.clip(compression + np.clip((.16 - force) * .00012, -.00010, .00007),
                                            .00003, .00115))
                target = arm.robot.solve(point.flange[:3, 3] - compression * point.outward,
                                         point.flange[:3, :3], current)
                planner.collision.require_clear(target, arm.gap(), fingers_touch=True)
                velocity = (target - current) / (ticks * arm.dt)
                if np.max(np.abs(velocity)) > 1.8:
                    record_or_raise(self, "hinge_speed",
                                    MotionError("The green hinge sweep exceeded its joint speed limit."))
                for tick in range(1, ticks + 1):
                    arm.command(current + velocity * tick * arm.dt, velocity)
                    self.clock.advance()
                    peak = max(peak, self.contacts.lid_force)
                    contact_gap = 0 if self.contacts.lid_force >= .006 else contact_gap + 1
                    if contact_gap * arm.dt > .55 and point.angle_deg < 82.:
                        record_or_raise(self, "lid_contact",
                                        MotionError("The wrist lost lip contact before the green lid passed its balance point."))
                current = target
            self.sync_scene(0, lid)
            retreat = planner.cartesian(arm.q(), point.flange[:3, 3] + .032 * point.outward,
                                        point.flange[:3, :3], arm.gap(), fine=True, fingers_touch=True)
            arm.run_path(retreat, .28)
            self.settle(2.)
            self.opened = True
            self.sequence.report["green_lid_drive"] = {"peak_fingertip_force_N": peak,
                                                       "withdrawal_reference_deg": point.angle_deg}
        except Exception:
            self.stop_arms()
            raise
        finally:
            self.contacts.lid_mode = None
            self.contacts.watch_box_contacts(())
