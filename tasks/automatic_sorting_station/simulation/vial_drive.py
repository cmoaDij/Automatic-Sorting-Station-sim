"""Advance PhysX, command the vial gripper and record its measured motion."""

import cv2
import numpy as np
from m2_jaw import set_width_target
from motion import (
    FLANGE,
    GRIPPER_JOINTS,
    MotionError,
    angle_to_down,
    apply,
    planar_yaw,
    pose,
    transform,
)
from place_vial import Feedback
from pxr import UsdPhysics
from scipy.spatial.transform import Rotation

from .config import (
    ARM_RAMP_TIME_S,
    ARM_SPEED_SCALE,
    JOINT_SPEED_LIMIT_RAD_S,
    PHYSICS_DT,
    TRAVEL_SPEED_SCALE,
    State,
    ramped_path_times,
)

VERTICAL_STATES = set(State) - {State.MOVE_TO_OBSERVATION, State.SURVEY, State.APPROACH_PICK}
APPROACH_STATES = {State.MOVE_TO_OBSERVATION, State.SURVEY, State.APPROACH_PICK, State.ALIGN_PICK,
                   State.DESCEND, State.CLAMP, State.VERIFY_GRIP, State.LIFT}
PLACEMENT_STATES = {State.TRANSFER, State.ALIGN_PLACE, State.INSERT, State.RELEASE, State.RETREAT,
                    State.VERIFY, State.UPDATE_RECORD}
TRAVEL_STATES = {State.MOVE_TO_OBSERVATION, State.APPROACH_PICK, State.APPROACH_SCANNER,
                 State.TRANSFER, State.RETREAT}


class VialDrive:
    def __init__(self, args, output, report, trace, *, scene, robot, planner, contacts, vials,
                 vision, views, fixture, coarse_error):
        self.args = args
        self.output = output
        self.report = report
        self.scene = scene
        self.robot = robot
        self.planner = planner
        self.model = planner.robot
        self.contacts = contacts
        self.vials = vials
        self.vision = vision
        self.views = views
        self.fixture = fixture
        self.coarse_error = coarse_error
        self.trace = trace
        names = list(self.robot.dof_names)
        self.arm = np.array([names.index(name) for name in self.model.arm_names], dtype=np.int32)
        self.grip = np.array([names.index(name) for name in GRIPPER_JOINTS], dtype=np.int32)
        self.paths = list(self.vials.prim_paths)
        self.source_index = self.paths.index(self.scene.source_path)
        self.steps = 0
        self.wrist_frame_callback = None
        self.state = State.SURVEY
        self.attitude = None
        self.held = None
        self.vial_length_m = self.scene.vial_height
        self.pad_effort = 0.
        self.scan_code = None
        self.scan_frame = None
        self.scan_time = None
        self.live_scanner = None
        self.scanner_grip_check = False
        self.scan_attempt = None
        self.wrist_overlay = None
        self.max_tilt = 0.
        self.max_pick_yaw_error = 0.
        self.max_place_yaw_error = 0.
        self.max_joint_error = 0.
        self.initial_tubes = self.tube_poses()
        self.clamp_z = self.scene.slot_z + self.scene.rack["tube_top_m"] - .004

    def q(self):
        return self.robot.get_joint_positions()[0, self.arm].astype(float)

    def flange(self):
        return self.model.flange(self.q())

    def jaws(self):
        return self.robot.get_joint_positions()[0, self.grip].astype(float)

    def tube_poses(self):
        points, wxyz = self.vials.get_world_poses()
        rotations = Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).as_matrix()
        return {key: transform(r, p) for key, r, p in zip(self.paths, rotations, points)}

    def observe_tubes(self):
        tubes = self.tube_poses()
        self.planner.collision.update_tubes(tubes)
        return tubes[self.scene.source_path]

    def current_payload(self):
        return np.linalg.inv(self.flange()) @ self.tube_poses()[self.scene.source_path]

    def state_record(self, status):
        scene = self.scene
        report = self.report
        item = {"state": self.state.value, "status": status, "simulation_s": self.steps * PHYSICS_DT}
        if not self.args.real_sequence and status == "complete" and self.state in VERTICAL_STATES:
            tilt = angle_to_down(pose(scene.stage, FLANGE)[:3, 2])
            item["measured_tool_down_error_deg"] = tilt
            self.max_tilt = max(self.max_tilt, tilt)
            if tilt > .8:
                raise MotionError(f"The physical flange is {tilt:.3f}° away from vertical.")
        if not self.args.real_sequence and status == "complete" and self.state in {State.CLAMP, State.INSERT, State.RELEASE}:
            flange = pose(scene.stage, FLANGE)
            optical = pose(scene.stage, FLANGE + "/WristColorOptical")
            pinch = apply(flange, self.model.grasp_in_flange)
            ahead = float((optical[:3, 3] - pinch) @ scene.rack_front)
            nominal_rotation = scene.rack_attitude @ scene.optical_in_flange[:3, :3]
            angle_error = float(np.degrees(Rotation.from_matrix(
                nominal_rotation.T @ optical[:3, :3]).magnitude()))
            report["wrist_camera"]["samples"][self.state.value] = {
                "forward_of_grip_mm": ahead * 1000., "optical_angle_from_down_deg": angle_to_down(optical[:3, 2]),
                "angle_error_deg": angle_error,
            }
            if ahead < .060 or angle_error > .8:
                raise MotionError("The D435 deviates from the fixed forward working angle.")
        report["states"].append(item)
        print(f"{self.state.value.upper()} {status} t={self.steps * PHYSICS_DT:.3f}s", flush=True)

    def advance(self, command=None, servo_feedback=None):
        contacts = self.contacts
        scene = self.scene
        report = self.report
        contacts.pad_forces.clear()
        contacts.divider_contact_n = 0.0
        contacts.lid_force = 0.
        contacts.box_forces.fill(0.)
        contacts.box_pad_forces.fill(0.)
        contacts.box_support_vertical.clear()
        if self.model.padded_jaw:
            driven = self.grip if self.model.padded_jaw.slider_effort_limit_n is not None else self.grip[:1]
            gravity = self.robot.get_generalized_gravity_forces(joint_indices=driven)
            self.robot.set_joint_efforts(gravity, joint_indices=driven)
        scene.world.step(render=self.args.gui and self.steps % 8 == 0)
        self.steps += 1
        if self.args.v4_skills:
            contacts.update_jaws()
        if servo_feedback is not None:
            servo_feedback()
        contacts.check()
        if self.wrist_frame_callback is not None and self.steps % 8 == 0:
            self.wrist_frame_callback()
        if self.views.video is not None and self.steps % (240 // self.views.video.rate) == 0:
            self.record_frame()
        if self.steps % 6:
            return
        actual = self.q()
        flange = self.model.flange(actual)
        tube = self.tube_poses()[scene.source_path]
        tilt = angle_to_down(flange[:3, 2])
        if not self.args.real_sequence and self.state is State.SURVEY and command is not None:
            # Recovery views intentionally tilt the wrist. Track the orientation
            # of the collision-checked joint path until the survey is complete.
            planned = self.model.flange(command)[:3, :3]
            error = float(np.degrees(Rotation.from_matrix(planned.T @ flange[:3, :3]).magnitude()))
            if error > .8:
                raise MotionError(f"The wrist deviated from its planned survey orientation ({error:.3f}°).")
        elif not self.args.real_sequence and self.state in APPROACH_STATES:
            yaw_error = abs(np.degrees(planar_yaw(scene.rack_attitude[:3, 0], flange[:3, 0])))
            self.max_pick_yaw_error = max(self.max_pick_yaw_error, yaw_error)
            if yaw_error > .8 or tilt > .8:
                raise MotionError(f"The pick approach deviated from its rack-squared attitude ({yaw_error:.3f}° yaw).")
        if not self.args.real_sequence and self.state in PLACEMENT_STATES:
            error = abs(np.degrees(planar_yaw(scene.rack_attitude[:3, 0], flange[:3, 0])))
            self.max_place_yaw_error = max(self.max_place_yaw_error, error)
            if error > .8:
                raise MotionError(f"The placement approach deviated from its rack-squared attitude ({error:.3f}° yaw).")
        if not self.args.real_sequence and self.state in VERTICAL_STATES:
            self.max_tilt = max(self.max_tilt, tilt)
            if tilt > .8:
                raise MotionError(f"Measured tool deviation from vertical exceeds 0.8° ({tilt:.3f}°).")
        if command is not None:
            tracking = float(np.max(np.abs(actual - command)))
            self.max_joint_error = max(self.max_joint_error, tracking)
            if tracking > .023:
                from transfer_monitor import record_or_raise

                record_or_raise(contacts, "joint_tracking", MotionError(f"Piper-X joint tracking error exceeded 0.023 rad ({tracking:.4f})."),
                                error_rad=tracking)
        if self.held is not None:
            predicted = flange @ self.held
            offset = tube[:3, 3] - predicted[:3, 3]
            slip = np.linalg.norm(offset)
            if self.args.real_sequence:
                peak = report["gripper"].get("peak_relative_displacement_mm", 0.0)
                if slip * 1000 > peak:
                    report["gripper"]["peak_relative_displacement_mm"] = float(slip * 1000)
                    report["gripper"]["peak_displacement_in_flange_mm"] = (
                        flange[:3, :3].T @ offset * 1000
                    ).tolist()
            if self.args.real_sequence and self.scanner_grip_check:
                # The horizontal tube can pivot slightly around its real contact
                # section. Separate that motion from translation through the jaws.
                contact_z = self.held[:3, 2] @ (self.model.grasp_in_flange - self.held[:3, 3])
                contact_center = np.array([0., 0., np.clip(contact_z, .028, .0395)])
                clamp_slip = float(np.linalg.norm(apply(tube, contact_center) - apply(predicted, contact_center)))
                axes_cosine = tube[:3, 2] @ predicted[:3, 2]
                attitude = float(np.degrees(np.arccos(np.clip(axes_cosine, -1., 1.))))
                scan = report["scan"]
                scan["peak_grip_section_slip_mm"] = max(scan.get("peak_grip_section_slip_mm", 0.), clamp_slip * 1000)
                scan["peak_tube_axis_deviation_deg"] = max(scan.get("peak_tube_axis_deviation_deg", 0.), attitude)
                if clamp_slip > .00125 or attitude > 14.:
                    raise MotionError(f"Scanner grip moved {clamp_slip * 1000.:.2f} mm at the jaws, "
                                      f"with {attitude:.2f}° tube tilt.")
            elif slip > .0017:
                raise MotionError(f"The held vial slipped by {slip * 1000.:.2f} mm.")
        row = [self.steps * PHYSICS_DT, self.state.value, *actual, *flange[:3, 3], tilt, *tube[:3, 3],
               *self.jaws(), self.pad_effort]
        if self.args.real_sequence:
            efforts = self.robot.get_measured_joint_efforts(joint_indices=self.arm)
            row.extend(efforts[0])
            if self.args.v4_skills:
                row.extend((float(efforts[0, 1]) / 2.0, contacts.jaw_force()))
            if self.args.box_replacement:
                row.extend(contacts.box_feedback().ravel())
        self.trace.writerow(row)

    def hold(self, seconds, command=None, servo_feedback=None):
        for _ in range(round(seconds / PHYSICS_DT)):
            self.advance(command, servo_feedback)

    def stop_arm(self):
        self.robot.set_joint_velocity_targets(np.zeros((1, 6)), joint_indices=self.arm)
        self.robot.set_joint_position_targets(self.q()[None], joint_indices=self.arm)

    def insertion_feedback(self):
        # Effective geared motor torque constant for the simulation actuator model.
        motor_torque_per_amp = 2.0
        torque = float(self.robot.get_measured_joint_efforts(joint_indices=self.arm[1:2])[0, 0])
        return Feedback(self.steps * PHYSICS_DT, torque / motor_torque_per_amp, self.contacts.jaw_force(),
                        float(self.jaws()[0]) + self.model.closed_gap)

    def clear_test_stop(self):
        if self.fixture is not None and not self.report["insertion_test_fixture"]["cleared_on_reobserve"]:
            UsdPhysics.CollisionAPI(self.fixture.GetPrim()).GetCollisionEnabledAttr().Set(False)
            self.fixture.MakeInvisible()
            self.report["insertion_test_fixture"]["cleared_on_reobserve"] = True

    def record_frame(self, *, repetitions=1):
        views = self.views
        report = self.report
        if views.side_stream is None:
            overview = views.cameras[1].capture(1)
        else:
            self.scene.world.render()
            overview = views.side_stream.frame(views.side_world_from_optical, self.steps * PHYSICS_DT).bgr
        wrist = self.wrist_overlay if self.wrist_overlay is not None else views.cameras[0].capture(0)
        scan_image = self.live_scanner.capture(0) if self.live_scanner is not None else self.scan_frame
        controller = report.get("skill_controller", {})
        skill_result = controller.get("last_result")
        state = self.state.value
        active = controller.get("active_skill")
        if active:
            skill_result = {"skill": active, "status": "in_progress"}
        if state == "insert" and self.contacts.mode == "recover":
            state = "recover_insert"
        views.video.append(overview, wrist, state, self.steps * PHYSICS_DT,
                     route=f"Red {self.args.source}  >  Yellow {self.args.destination}",
                     inspection=len(report.get("inspection", {})) == 2, qr=self.scan_code,
                     scanner_frame=scan_image, scan_attempt=self.scan_attempt,
                     updated="inventory_update" in report,
                     skill_result=skill_result,
                     vial_skills=self.args.v4_skills,
                     repetitions=repetitions)

    def frame(self, name):
        image = self.views.cameras[1].capture()
        cv2.imwrite(str(self.output / f"{name}.jpg"), image)

    def wrist_evidence(self, filename, point, label):
        image = self.views.cameras[0].capture()
        x, y = self.vision.project(np.array([point]), self.flange())[0]
        cv2.drawMarker(image, (round(x), round(y)), (70, 250, 120), cv2.MARKER_CROSS, 19, 2, cv2.LINE_AA)
        cv2.putText(image, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .63, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.imwrite(str(self.output / filename), image)

    def drive(self, nodes, *, speed=.045, percent=None, during=None, cartesian_limit=None, servo_feedback=None):
        joint_speed = JOINT_SPEED_LIMIT_RAD_S
        if percent is None:
            speed *= ARM_SPEED_SCALE
            if self.state in TRAVEL_STATES:
                speed *= TRAVEL_SPEED_SCALE
        else:
            speed = 0.24 * percent / 100
            joint_speed = 1.8 * percent / 100
        if cartesian_limit is not None:
            speed = min(speed, cartesian_limit)
        if len(nodes) > 1:
            positions = np.array([self.model.flange(q)[:3, 3] for q in nodes])
            linear_times = np.linalg.norm(np.diff(positions, axis=0), axis=1) / speed
            joint_times = np.max(np.abs(np.diff(nodes, axis=0)), axis=1) / joint_speed
            path_times = np.r_[0., np.cumsum(np.maximum(np.maximum(linear_times, joint_times), PHYSICS_DT))]
            # Retain the checked path and ramp progress from rest at both endpoints.
            ramp = 0.34 if self.args.real_sequence and self.held is not None else ARM_RAMP_TIME_S
            progress = ramped_path_times(path_times[-1], PHYSICS_DT, ramp)
            targets = np.column_stack([np.interp(progress, path_times, joint) for joint in nodes.T])
            for target, velocity in zip(targets[1:], np.diff(targets, axis=0) / PHYSICS_DT):
                self.robot.set_joint_position_targets(target[None], joint_indices=self.arm)
                self.robot.set_joint_velocity_targets(velocity[None], joint_indices=self.arm)
                self.advance(target, servo_feedback)
                if during is not None:
                    during()
        self.robot.set_joint_velocity_targets(np.zeros((1, 6)), joint_indices=self.arm)
        self.hold(.21, nodes[-1], servo_feedback)
        xyz_error = np.linalg.norm(self.flange()[:3, 3] - self.model.flange(nodes[-1])[:3, 3])
        if xyz_error > .00034:
            raise MotionError(f"End-effector target missed by {xyz_error * 1000.:.3f} mm.")

    def straight(self, point, *, fine=False, speed=.045, fingers_touch=False, predicted=None):
        nodes = self.planner.cartesian(self.q(), point, self.attitude, self.jaws(), fine=fine,
                                  holding=self.held if predicted is None else predicted, fingers_touch=fingers_touch)
        self.drive(nodes, speed=speed)

    def check_gap(self, q, initial, target, *, touch):
        nominal = target * np.array([1., .5, -.5])
        samples = np.linspace(initial, nominal, int(np.ceil(np.max(abs(nominal - initial)) / .0004)) + 2)
        for value in samples:
            self.planner.collision.require_clear(q, value, holding=self.held, fingers_touch=touch)

    def set_gap(self, desired, *, touch=False):
        if touch and self.model.padded_jaw:
            desired = max(desired, self.model.padded_jaw.width_m)
        target = self.model.opening(desired)
        q = self.q()
        initial = self.jaws()
        self.check_gap(q, initial, target, touch=touch)
        for value in np.linspace(initial[0], target, 98):
            set_width_target(self.robot, self.grip, np.array([[value]]), self.model.padded_jaw)
            self.advance(q)
        self.hold(.26, q)
        if not touch and abs(self.jaws()[0] - target) > .0006:
            raise MotionError("Piper-X did not reach the requested free jaw gap.")

    def set_pad_effort(self, target):
        if self.model.padded_jaw:
            return
        # Model the active clamp through bounded symmetric joint efforts on the two sliders.
        for force in np.linspace(self.pad_effort, target, 120):
            self.robot.set_joint_efforts(np.array([[-force, force]]), joint_indices=self.grip[1:])
            self.pad_effort = float(force)
            self.advance()
