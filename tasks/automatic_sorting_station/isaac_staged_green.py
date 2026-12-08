"""Acquire the box at the observed table edge and place it on the scanner-side dock."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from box_grip_plan import arm_home, finger_points_in_flange, leading_pad
from green_box_placement import CENTER, place_via_rim
from isaac_box_drive import IsaacBoxDrive
from simulation.config import State
from station_geometry import MotionError, apply
from transfer_monitor import record_or_raise
from supported_table_slide import slide_to_overhang


class StagedGreenBoxDrive(IsaacBoxDrive):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        path = self.sequence.args.green_placement_plan or Path(__file__).with_name("green_centerline_placement_plan.json")
        contents = path.read_bytes()
        self.placement = json.loads(contents)
        self.target_mixed_openings = tuple(row.get("opening_m", .066) for row in self.placement["mixed_grips"])
        self.flat_openings = self.grip_openings_m
        self.flat_pads = self.pads
        self.flat_green_grips = [row.copy() for row in self.grips["GreenBox"]]
        self.sequence.report["green_placement_plan"] = {"path": str(path), "sha256": sha256(contents).hexdigest()}
        self.under_grip = False
        self.acquiring = False
        self.mixed_gap_ref = None

    def grip_opposed_sides(self, box, pose):
        self.under_grip = self.acquiring = False
        self.resolve_pad_moments = False
        self.mixed_gap_ref = None
        self.grip_openings_m = self.flat_openings
        self.pads = self.flat_pads
        if box != "GreenBox":
            return super().grip_opposed_sides(box, pose)
        self.grips[box] = [row.copy() for row in self.flat_green_grips]
        if not self.markerless or not self.green_effort_control:
            raise MotionError("The staged green procedure requires calibrated RGB-D surfaces and joint-effort feedback.")
        plan = self.placement
        dock = self.support[box]["Dock_B"].world_from_body
        if not np.allclose(dock, plan["dock_reference"], atol=1e-6, rtol=0.):
            raise MotionError("This rail route requires the calibrated scanner-side dock pose.")
        edge_x = plan["table_edge_x_m"]
        source = self.support[box]["WhiteTable"]
        contacts = plan["mixed_grips"]

        def toe_room(body):
            return np.array([edge_x - apply(body, np.asarray(row["toe_in_body"]))[0] for row in contacts])

        source_margin = plan.get("source_center_inside_edge_m")
        center_margin = apply(pose, CENTER)[0] - edge_x
        if source_margin is not None and source_margin <= .014:
            record_or_raise(self, "overhang",
                            MotionError("The planned overhang does not preserve the supported slide's center margin."))
        if min(toe_room(pose)) < .003 or (source_margin is not None and center_margin > source_margin + .002):
            super().grip_opposed_sides(box, pose)
            pose = slide_to_overhang(self, edge_x, center_margin_m=source_margin or .024)
        if apply(pose, CENTER)[0] <= edge_x or min(toe_room(pose)) < .003:
            record_or_raise(self, "overhang",
                            MotionError("The observed box lacks a supported overhang for both underside fingers."))
        self.edge_support = replace(source, world_from_body=pose.copy())
        self.edge_reference = pose.copy()
        self.under_grip = True
        self.resolve_pad_moments = bool(plan.get("resolve_pad_moments"))
        self.acquiring = True
        self.toe_depth = .00035
        self.grip_openings_m = self.target_mixed_openings
        self.pads = tuple(finger_points_in_flange(self.stage, arm.robot, arm_home(self.stage, arm.robot.root),
                                                  width) for arm, width in zip(self.arms, self.grip_openings_m, strict=True))
        for i, (row, grip) in enumerate(zip(self.grips[box], contacts, strict=True)):
            flange = dock @ np.asarray(grip["flange_in_body"])
            normal = np.array([0., row["opposed_sign"], 0.])
            pad = leading_pad(self.pads[i], flange[:3, :3], normal)
            row.update(tool_attitude_world=flange[:3, :3].tolist(), pad_in_sdk_m=pad.tolist(),
                       flange_touch_world_m=(flange[:3, 3] - [0., 0., self.toe_depth]).tolist(),
                       ready_joints_rad=grip["approach_joints_rad"])
        self.preload_height = None
        self.touch_seen = np.zeros(2, dtype=bool)
        self.center_trim = self.center_error = 0.
        self.touch_frames = 0
        super().grip_opposed_sides(box, pose)

    def hover_joints(self, index, position, attitude, seed, inward, planner, *, allow_direct=True):
        if not (self.acquiring and self.box == "GreenBox"):
            return super().hover_joints(index, position, attitude, seed, inward, planner, allow_direct=allow_direct)
        paths = super().hover_joints(index, position - .011 * inward, attitude, seed, inward, planner)
        return [*paths, planner.cartesian(paths[-1][-1], position, attitude, self.arms[index].gap(),
                                          fine=True, fingers_touch=True)]

    def edge_pose(self):
        sample = self.box_telemetry("GreenBox")
        seen = self.vision.estimate_body("GreenBox", sample.frames, seed=self.body_goal, minimum_views=2)
        if seen is None:
            record_or_raise(self, "grasp_visibility", MotionError("RGB-D lost the box during underside acquisition."))
        elif not self.edge_support.contains(seen):
            record_or_raise(self, "overhang", MotionError("The visible green box moved during underside acquisition."))
        return seen

    def establish_green_preload(self, support):
        if not self.under_grip:
            return super().establish_green_preload(support)
        self.acquiring = False
        if self.placement.get("preload_on_table"):
            fractions = self.placement.get("preload_fraction_per_hand", .34)
            super().establish_green_preload(self.edge_support, load_fraction=fractions)
        self.hold_commands()
        self.settle(.12)
        seen = self.edge_pose()
        self.report[self.box]["edge_supported_grasp"] = {
            "optical_pose": None if seen is None else seen.tolist(), "estimated_load_N": self.pad_load_feedback().tolist()}
        self.mixed_gap_ref = np.array([arm.gap()[1] - arm.gap()[2] for arm in self.arms])
        self.aperture_trim = np.zeros(2)
        self.report[self.box]["edge_supported_grasp"]["settled_jaw_gap_m"] = self.mixed_gap_ref.tolist()

    def hold_mixed_aperture(self):
        squeeze = self.pad_load_feedback()[:, 0]
        for i, arm in enumerate(self.arms):
            current = arm.gap()
            error = current[1] - current[2] - self.mixed_gap_ref[i] - .00030
            step = np.clip(-.22 * error, -.000065, .000040)
            if step < 0. and squeeze[i] > 14.:
                if self.transfer_monitor is None:
                    continue
                self.transfer_monitor.record("aperture_effort", "The aperture trim encountered high squeeze.",
                                             hand=i, estimated_N=float(squeeze[i]))
            trim = float(np.clip(self.aperture_trim[i] + step, -.00115, 0.))
            delta = trim - self.aperture_trim[i]
            if abs(delta) >= .000005:
                planner = self.sync_scene(i, self.paths["GreenBox"][0])
                planner.collision.require_clear(arm.q(), current + delta * np.array([1., .5, -.5]), fingers_touch=True)
                width = self.grip_openings_m[i] + trim
                arm.actuator.set_joint_position_targets(np.array([[width]]), joint_indices=arm.sliders[:1])
                self.aperture_trim[i] = trim

    def servo(self, body, *, adjust=True):
        if not self.under_grip or self.box != "GreenBox":
            return super().servo(body, adjust=adjust)
        if getattr(self, "mixed_gap_ref", None) is not None and self.clock.state in (
                State.LIFT_BOX, State.CARRY_BOX, State.SEAT_BOX):
            self.hold_mixed_aperture()
        if adjust:
            loads = self.pad_load_feedback()
            if self.acquiring:
                target = min(self.clamp_target_n, 2. + min(loads[:, 0]))
                step = np.clip(.000041 * (target - loads[:, 0]), -.000065, .000085)
                if self.preload_height is None:
                    self.preload_height = np.array([local[2, 3] for local in self.local_grips])
                self.touch_seen |= loads[:, 0] > .35
                bilateral = np.all(self.touch_seen)
                share = np.clip(loads[:, 1].mean(), .18, .68) if bilateral else .18
                for i, local in enumerate(self.local_grips):
                    if self.touch_seen[i] or abs(loads[i, 1]) > .28:
                        dz = np.clip(.000032 * (share - loads[i, 1]), -.000044, .000034)
                        highest = self.preload_height[i] + self.toe_depth
                        local[2, 3] = np.clip(local[2, 3] + dz, highest - .00125, highest)
                if bilateral and min(loads[:, 0]) > 1.4:
                    if self.touch_frames % 5 == 0:
                        seen = self.edge_pose()
                        self.center_error = 0. if seen is None else (apply(seen, CENTER) - apply(self.edge_reference, CENTER))[0]
                    self.touch_frames += 1
                    self.center_trim = np.clip(self.center_trim + np.clip(-.18 * self.center_error, -.00012, .00008),
                                               -.0022, .0022)
                    body = body.copy()
                    body[0, 3] = self.edge_reference[0, 3] + self.center_trim
            else:
                step = np.clip(.000012 * (10.65 - loads[:, 0]), -.000075, .000085)
            self.inset = np.clip(self.inset + step, -.018, .006)
        return super().servo(body, adjust=False)

    def travel(self, goal, speed, during, *, trial_lift=False):
        if self.under_grip and self.box == "GreenBox" and trial_lift:
            speed = .003
        return super().travel(goal, speed, during, trial_lift=trial_lift)

    def carry_with_supported_regrasp(self, lifted, dock, *, during, regrasp):
        return place_via_rim(self, lifted, dock, self.placement, during=during, regrasp=regrasp)
