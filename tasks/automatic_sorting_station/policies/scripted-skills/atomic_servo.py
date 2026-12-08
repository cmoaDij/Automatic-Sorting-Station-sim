"""Camera-guided, upright waypoints for local pickup and insertion."""

from copy import copy

import numpy as np
from scipy.spatial.transform import Rotation

from motion import MotionError, Planner, apply
from simulation.config import State
from station_vision import held_vial_bottom, matching_color_opening, metric_opening
from vial_learning.cap_measurement import depth_rim_center
from vial_learning.grasp_clearance import (
    ENTRY_GAP_MM, NARROW_ENTRY_GAP_MM, entry_width_cost, ranked_grasps, surveyed_neighbors,
)
from v4_sequence import grasp_width
from vial_learning.native_skill import Skill, vertical_move
from vision import slot_center, slot_indices


START_JITTER_M = .00125


def inspect_close_slot(seq, name, expected):
    """Resolve an ambiguous survey with the empty wrist before collection starts."""
    box, address = name.split("/")
    rack = seq.destination_rack
    center = apply(rack, slot_center(seq.vision.rack, box, address))
    top = center + rack[:3, 2] * seq.vision.rack["tube_top_m"]
    trace = seq.report.setdefault("close_survey", {}).setdefault(name, [])
    for angle in (0., 180., 90., -90.):
        attitude = seq.vertical @ Rotation.from_euler("z", angle, degrees=True).as_matrix()
        near = seq.height(center - attitude @ seq.model.grasp_in_flange, seq.taught_height(.223))
        try:
            q = seq.model.solve(near, attitude, seq.task.q())
            route = seq.planner.joint(seq.task.q(), q, seq.task.jaws())
        except MotionError:
            continue
        seq.task.drive(route, percent=30)
        frame = seq.keyframe()
        try:
            depth_rim_center(seq.vision, frame, top)
        except MotionError:
            cap = False
        else:
            cap = True
        if cap:
            trace.append({"yaw_deg": angle, "observed": "occupied"})
            return expected == "occupied"
        if expected == "empty":
            from station_vision import visible_slot_interior
            if visible_slot_interior(seq.vision, frame, center, rack[:3, :2]):
                trace.append({"yaw_deg": angle, "observed": "empty interior"})
                return True
        trace.append({"yaw_deg": angle, "observed": "unresolved"})
    return False


def fixture_planner(seq, *, envelope=True):
    """Plan candidate wrist poses against calibrated equipment without reading any vial poses."""
    fixture = copy(seq.planner.collision)
    fixture.obstacles = fixture.fixture
    fixture.bounds_min = fixture.bounds_min[:len(fixture.fixture)]
    fixture.bounds_max = fixture.bounds_max[:len(fixture.fixture)]
    # The entire square of intentionally varied local starts must clear the
    # lid and camera housing. Never mutate the live simulator guard's request.
    fixture.self_contact_request = seq.planner.collision.request
    fixture.request = type(fixture.request)()
    fixture.request.security_margin = seq.planner.collision.request.security_margin
    if envelope:
        fixture.request.security_margin += np.sqrt(2.) * START_JITTER_M
    return Planner(seq.model, fixture)


class AtomicSkill(Skill):
    # The second observation is taken after the first waypoint has actually run.
    phases = (0, 0, 1, 2, 3)
    direct_expert = True

    def finalize_rewards(self, mode):
        super().finalize_rewards(mode)
        if not self.pick or mode == "expert":
            return
        # The last alignment sets the aperture used during descent. The descent
        # waypoint's width component is not applied by the station's executor.
        index = self.phases.index(1) - 1
        if len(self.rows) <= index or "feedback" not in self.record["phases"][index]:
            return
        gap_mm = 1000. * self.record["phases"][index]["feedback"]["jaw_gap_m"]
        seq = self.seq
        neighbors = surveyed_neighbors(seq.slot_occupancy, self.slot, self.rack[:3, :2],
                                       seq.vertical[:, :2], seq.vision.rack["pitch_m"])
        registration_mm = 1000. * seq.report["destination_registration"]["translation_noise_m"]
        evidence = entry_width_cost(neighbors, gap_mm, registration_mm, seq.vial_cap_radius_mm)
        self.record["entry_width_reward"] = {"decision_index": index, **evidence}
        self.rows[index]["reward"] -= evidence["cost"]

    def prepare(self, expert):
        s = self.seq
        offset = self.rng.uniform(-START_JITTER_M, START_JITTER_M, 2)
        if self.pick:
            self.task.state = State.APPROACH_PICK
            self.task.set_gap(.030)
            anchor = self.pickup_approach(offset)
        else:
            self.task.state = State.ALIGN_PLACE
            current = self.task.flange()[:3, 3]
            try:
                s.model.solve(s.height(current, self.clearance_height), s.vertical, self.task.q())
            except MotionError:
                midway = s.height((current + self.goal) / 2., apply(s.base_from_world, current)[2])
                vertical_move(s, midway)
                current = self.task.flange()[:3, 3]
            vertical_move(s, s.height(current, self.clearance_height))
            anchor = self.placement_approach(offset)
            s.move_l(anchor, s.vertical, percent=30)
        self.overlay.render(s.cameras[0].capture(5), self.task.flange())
        vertical_move(s, anchor + self.axes @ offset)
        self.record["start_xy_jitter_mm"] = (1000. * offset).tolist()

    def pickup_approach(self, offset):
        s = self.seq
        old = s.vertical.copy()
        hint = s.model.grasp_in_flange.copy()
        last_error = None
        pixel_uncertainty_mm = 1000. * s.report["destination_registration"]["translation_noise_m"]
        for envelope, gap in ((True, ENTRY_GAP_MM), (True, NARROW_ENTRY_GAP_MM), (False, NARROW_ENTRY_GAP_MM)):
            static = fixture_planner(s, envelope=envelope)
            for yaw, margin in ranked_grasps(s.slot_occupancy, self.slot, self.rack[:3, :2],
                                            old[:, :2], s.vision.rack["pitch_m"], gap, s.vial_cap_radius_mm):
                # A negative overlap larger than the calibrated clearance tolerance
                # rules out both half-turns at this aperture.
                if gap == ENTRY_GAP_MM and margin < pixel_uncertainty_mm:
                    continue
                if margin < -1000. * s.planner.collision.request.security_margin:
                    continue
                for extra in (0., 180.):
                    attitude = old @ Rotation.from_euler("z", yaw + extra, degrees=True).as_matrix()
                    anchor = s.height(self.goal - attitude @ hint, s.taught_height(.193))
                    high = s.height(anchor, s.taught_height(.223))
                    try:
                        q = s.model.solve(high, attitude, self.task.q())
                        static.joint(self.task.q(), q, self.task.jaws())
                        down = static.cartesian(q, anchor, attitude, self.task.jaws(), fine=True)
                        if not envelope:
                            # Check the commanded start instead of assuming the entire jitter square
                            # is swept. Actual waypoints still go through the independent native guard.
                            static.cartesian(down[-1], anchor + self.axes @ offset, attitude, self.task.jaws())
                        grasp_z = max(s.taught_height(.177), apply(s.base_from_world, self.goal - attitude @ hint)[2] - .0035)
                        static.cartesian(down[-1], s.height(anchor, grasp_z), attitude, s.model.opening(gap / 1000.))
                    except MotionError as error:
                        last_error = error
                        continue
                    s.vertical = attitude
                    s.vial_tip_hint = hint
                    self.entry_gap = gap
                    self.record["grasp_plan"] = {"yaw_deg": yaw + extra, "tip_in_flange_m": hint.tolist(),
                            "entry_gap_mm": gap, "close_gap_mm": grasp_width(self.seq.model) * 1000., "swept_start_envelope": envelope,
                            "neighbor_clearance_mm": min(margin,100.)}
                    s.move_j(q, percent=30)
                    vertical_move(s, anchor)
                    return anchor
        raise MotionError(f"No collision-free upright camera approach: {last_error}")

    def placement_approach(self, offset):
        s = self.seq
        hint = getattr(s, "vial_tip_hint", s.model.grasp_in_flange)
        start = self.task.flange()[:3, 3]
        old = s.vertical.copy()
        jaws = self.task.jaws()
        for envelope in (True, False):
            static = fixture_planner(s, envelope=envelope)
            for yaw in (0., 90., -90., 180., 45., -45., 135., -135.):
                attitude = old @ Rotation.from_euler("z", yaw, degrees=True).as_matrix()
                anchor = s.height(self.goal - attitude @ hint, self.clearance_height)
                try:
                    q = s.model.solve(anchor, attitude, self.task.q())
                    if not envelope:
                        static.cartesian(q, anchor + self.axes @ offset, attitude, jaws)
                    # Screen the empty tool envelope near the lid. The registered
                    # held-vial path and all contact gates still run at execution.
                    static.cartesian(q, s.height(anchor, self.cal.release_height_m), attitude, jaws, fine=True)
                    intermediate = np.linspace(0., yaw, max(1, int(abs(yaw) / 3.)) + 1)[1:]
                    turns = [(start, old @ Rotation.from_euler("z", a, degrees=True).as_matrix()) for a in intermediate]
                    turn = static.follow(self.task.q(), turns, jaws)
                    static.cartesian(turn[-1], anchor, attitude, jaws)
                except MotionError as error:
                    last_error = error
                    continue
                if yaw:
                    checked = s.planner.follow(self.task.q(), turns, jaws, holding=self.task.held)
                    self.task.drive(checked, percent=10)
                s.vertical = attitude
                self.record["placement_yaw_change_deg"] = yaw
                return anchor
        raise MotionError(f"No upright placement approach clears the open lid: {last_error}")

    def pickup_target(self, frame):
        s = self.seq
        try:
            top = depth_rim_center(s.vision, frame, self.goal)
        except MotionError:
            _, top = s.vision.inner_rim_ellipse(frame.bgr, frame.world_from_flange, self.goal, self.rack[:3, :2])
            binding = "inner RGB rim"
        else:
            binding = "outer RGB-D rim"
        self.record.setdefault("measured_rims", []).append({"sensor": binding, "center_m": top.tolist()})
        # Register the finger contact section to the observed rim. This keeps
        # the same engagement depth as the commissioned F1 pickup across the rack.
        axis = s.world_from_base[:3, 2]
        flange = top - s.vertical @ s.vial_tip_hint - .0035 * axis
        z = max(s.taught_height(.177), apply(s.base_from_world, flange)[2])
        self.pick_height = z
        return s.height(flange, z)

    def opening_target(self, frame):
        s = self.seq
        axes = self.rack[:3, :2]
        # The held tube can occlude a local divider. A neighboring visible
        # opening on the same calibrated grid measures the same translation.
        pitch = s.vision.rack["pitch_m"]
        row, col = slot_indices(self.slot)
        # The outside shell is wider than an internal divider. Measure nearby
        # interior cells and transport their observed centers by the grid pitch.
        cells = sorted(((r, c) for r in range(max(1, row-2), min(9, row+3))
                        for c in range(max(1, col-2), min(9, col+3))),
                       key=lambda rc: (rc[0]-row)**2 + (rc[1]-col)**2)
        if (row, col) not in cells:
            cells.append((row, col))
        error = None
        centers = []
        color_centers = []
        for r, c in cells:
            offset = pitch * (axes @ [r-row, c-col])
            nominal = self.goal + offset
            try:
                center = metric_opening(s.vision, frame, nominal, axes)
                color = matching_color_opening(s.vision, frame, nominal, axes, center)
                if np.linalg.norm(center - nominal) > .0025:
                    raise MotionError("Close-view opening disagrees with the rack survey.")
            except MotionError as exc:
                error = exc
                continue
            centers.append(center - offset)
            color_centers.append(color - offset)
            if len(centers) == 5:
                break
        if not centers:
            raise error
        # Three independent image constraints: two-marker grid registration,
        # close-view divider color, and close-view metric depth. An occluding
        # shaft or a thick rim can bias one of the close-view measurements.
        depth = np.median(centers, axis=0)
        color = np.median(color_centers, axis=0)
        measured = np.median((self.goal, color, depth), axis=0)
        # The marker reprojection error measures how far the registered grid
        # can move in this wrist view. Limit leverage from partially seen dividers.
        sigma = s.report["destination_registration"]["translation_noise_m"]
        delta = measured - self.goal
        distance = np.linalg.norm(delta)
        center = self.goal + delta * sigma / max(np.hypot(sigma, distance), np.finfo(float).eps)
        self.record.setdefault("opening_observations", []).append({
            "grid_m": self.goal.tolist(), "color_m": color.tolist(), "depth_m": depth.tolist(),
            "visible_cells": len(centers)})
        bottom = held_vial_bottom(s.vision, frame, getattr(s, "vial_tip_hint", s.model.grasp_in_flange),
                                  s.vial_radius_m)
        self.record["expert_measured_bottom_in_flange_m"] = bottom.tolist()
        self.record["expert_measured_opening_m"] = center.tolist()
        xy = (center - s.vertical @ bottom)[:2]
        return self.at_height_xy(xy, self.cal.release_height_m)

    def at_height_xy(self, xy, base_height):
        axis = self.seq.base_from_world[2]
        z = (base_height - axis[3] - axis[:2] @ xy) / axis[2]
        return np.r_[xy, z]

    def expert_waypoint(self, phase, start):
        s = self.seq
        height = apply(s.base_from_world, start)[2]
        if phase == 0:
            frame = s.keyframe()
            if self.pick:
                end = s.height(self.pickup_target(frame), height)
                gap = self.entry_gap
            else:
                try:
                    self.insertion_end = self.opening_target(frame)
                except MotionError as error:
                    if self.decision != 0:
                        raise
                    self.record["close_view_revisit"] = str(error)
                    lateral = .002 * self.rack[:3, 0]
                    return np.r_[lateral @ self.axes * 1000., height * 1000., grasp_width(self.seq.model) * 1000.]
                end = self.at_height_xy(self.insertion_end[:2], height)
                gap = grasp_width(self.seq.model) * 1000.
            return np.r_[(end - start) @ self.axes * 1000., height * 1000., gap]
        if self.pick:
            height = self.pick_height + (.051 if phase == 3 else 0.)
            end = (self.at_height_xy(start[:2], height) if phase == 3 else s.height(start, height))
            return np.r_[(end - start) @ self.axes * 1000., height * 1000.,
                         self.entry_gap if phase == 1 else grasp_width(self.seq.model) * 1000.]
        if phase == 1:
            # Follow gravity through the upright rack even when the robot base
            # has a small surveyed tilt. The wrist attitude remains fixed.
            return np.r_[(self.insertion_end - start) @ self.axes * 1000.,
                         self.cal.release_height_m * 1000., grasp_width(self.seq.model) * 1000.]
        return self.action(phase, start)

