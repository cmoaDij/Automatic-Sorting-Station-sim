"""Survey, pick, scan and place a vial, then verify the resulting inventory."""

from datetime import datetime, timezone

import cv2
import numpy as np
from motion import (
    FINGERS,
    STATION,
    MotionError,
    angle_to_down,
    apply,
    planar_yaw,
    pose,
    transform,
)
from scipy.spatial.transform import Rotation
from station_geometry import inside_slot_opening
from m2_target_check import bounded_close_hint
from perception.active_target import ViewBlocked, acquire_target, fit_target
from perception.center_marker import register_center
from station_vision import Keyframe
from vial_learning.cap_measurement import depth_rim_center
from vision import slot_center

from .config import (
    INSERT_FEED_M_S,
    PAD_EFFORT_N,
    PHYSICS_DT,
    PICK_GAP_M,
    PLACE_GAP_M,
    SCAN_BAND_Z_M,
    SCAN_STEP_DEG,
    State,
)
from .results import write_json
from .vial_drive import VialDrive


class Transfer(VialDrive):
    def move_to_observation(self):
        scene = self.scene
        self.set_gap(PICK_GAP_M)
        station_point = apply(scene.world_from_rack, slot_center(scene.rack, "Rack_B", self.args.destination))
        initial = self.q()
        self.attitude = scene.rack_attitude
        corners = station_point + np.array([[-.014, -.014, 0.], [-.014, .014, 0.],
                                            [.014, -.014, 0.], [.014, .014, 0.]])
        error = None
        for setback, height in ((0., .080), (.030, .084), (.040, .092), (.050, .10)):
            stop = station_point - setback * scene.world_from_rack[:3, 1] + np.array([0., 0., height])
            waypoint = stop - scene.rack_attitude @ self.model.grasp_in_flange
            try:
                pixels = self.vision.project(corners, transform(scene.rack_attitude, waypoint))
                if np.any(pixels < 4.) or np.any(pixels > np.array(self.vision.resolution) - 5.):
                    raise MotionError("The destination inspection region is outside the wrist image.")
                path = self.planner.cartesian(initial, waypoint, scene.rack_attitude, self.jaws())
            except MotionError as blocked:
                error = blocked
                continue
            self.drive(path)
            self.report["observation_move"] = {
                "viewed_rack": "Rack_B",
                "joints_before_rad": initial.tolist(),
                "joints_after_rad": self.q().tolist(),
                "flange_world_m": self.flange()[:3, 3].tolist(),
                "collision_samples": len(path),
                "setback_m": setback,
            }
            return
        raise MotionError(
            f"No clear rack-squared path to the D435 observation position: {error}"
        )

    def survey(self):
        scene = self.scene
        report = self.report
        image = self.views.cameras[0].capture(16)
        cv2.imwrite(str(self.output / "survey_d435.jpg"), image)
        register = (
            (lambda im, f: register_center(self.vision, im, f))
            if "center_marker_side_m" in scene.rack
            else self.vision.acquire_rack
        )
        try:
            self.rack_pose, rms = register(image, self.flange())
            if rms > 1.0:
                raise MotionError(
                    "Wrist survey exceeded one pixel of reprojection error."
                )
            report["vision"]["survey_marker_rms_px"] = rms
            report["vision"]["coarse_pose"] = "D435 ArUco"
        except MotionError:
            from m2_overview import candidates
            from v4_sequence import OBSERVATION_1

            initial = self.q().copy()
            for label, q in candidates(self.model, self.vision, OBSERVATION_1):
                try:
                    path = self.planner.collision.screen_path(
                        lambda q=q: self.planner.joint(self.q(), q, self.jaws())
                    )
                except MotionError:
                    continue
                self.drive(path)
                overview = self.views.cameras[0].capture(8)
                try:
                    rack_pose, rms = register(overview, self.flange())
                except MotionError:
                    continue
                if rms > 1.0:
                    continue
                self.rack_pose = rack_pose
                report["vision"].update(
                    coarse_pose="D435 ArUco", overview=label, survey_marker_rms_px=rms
                )
                cv2.imwrite(str(self.output / "registered_overview.png"), overview)
                back = self.planner.collision.screen_path(
                    lambda: self.planner.joint(self.q(), initial, self.jaws())
                )
                self.drive(back)
                image = self.views.cameras[0].capture(8)
                break
            else:
                raise MotionError(
                    "No reachable wrist overview registered the required rack marker."
                )
        report["vision"]["initial_xy_error_world_mm"] = list(
            self.args.initial_xy_error_mm
        )
        self.rack_pose[2, 3] = scene.slot_z
        self.order_anchors = {}
        self.order_centers = {}
        for placing, box, address in (
            (False, "Rack_A", self.args.source),
            (True, "Rack_B", self.args.destination),
        ):
            local = slot_center(scene.rack, box, address)
            if not placing:
                local[2] += scene.rack["tube_top_m"]
            self.order_anchors[placing] = apply(self.rack_pose, local)
            self.order_centers[placing] = apply(scene.world_from_rack, local)
        self.src = self.marked_target(False)
        self.src[2] -= scene.rack["tube_top_m"]
        self.dst = self.marked_target(True)
        if self.args.scan:
            try:
                opening = fit_target(
                    self.vision,
                    image,
                    None,
                    self.flange(),
                    self.order_anchors[True],
                    self.dst,
                    self.rack_pose[:3, :2],
                    True,
                )
            except MotionError:
                opening = None
            point = self.dst if opening is None else opening
            status = "pending close inspection" if opening is None else "empty"
            self.wrist_overlay = self.vision.annotate(
                image,
                self.flange(),
                self.dst,
                point,
                point,
                f"Yellow rack {self.args.destination} {status}",
            )
            cv2.imwrite(
                str(self.output / "observation_destination.png"), self.wrist_overlay
            )
            report["inspection"]["destination"] = {
                "slot": f"Rack_B/{self.args.destination}",
                "occupied": None if opening is None else False,
                "image": "observation_destination.png",
            }
            self.hold(0.8)
            self.wrist_overlay = None
        self.observe_tubes()

    def marked_target(self, placing):
        axes = self.rack_pose[:3, :2]
        hint, bias, valid = bounded_close_hint(
            self.vision,
            self.flange(),
            self.order_centers[placing],
            self.scene.world_from_rack[:3, :2],
            self.order_anchors[placing],
            axes,
            axes.T @ self.coarse_error,
        )
        if not valid:
            raise MotionError(
                "The registered target is outside the designated slot opening."
            )
        self.report["vision"].setdefault("applied_bias_rack_mm", {})[
            "place" if placing else "pick"
        ] = (1000 * bias).tolist()
        return hint

    def pick_approach(self):
        self.set_gap(PICK_GAP_M)
        self.pick_view_z = self.clamp_z + 0.058
        self.attitude = self.scene.rack_attitude
        waypoint = (
            np.r_[self.src[:2], self.pick_view_z]
            - self.scene.rack_attitude @ self.model.grasp_in_flange
        )
        q = self.q()
        start = self.flange()[:3, 3]
        row = self.scene.world_from_rack[:3, 0]
        # Set up along the rack axes at a fixed height before the vertical approach.
        waypoints = [
            start + ((waypoint - start) @ row) * row,
            np.r_[waypoint[:2], start[2]],
            waypoint,
        ]
        paths = [q[None]]
        for point in waypoints:
            if np.linalg.norm(self.model.flange(q)[:3, 3] - point) < 0.00008:
                continue
            segment = self.planner.cartesian(
                q, point, self.scene.rack_attitude, self.jaws()
            )
            paths.append(segment[1:])
            q = segment[-1]
        self.report["pick_motion"] = {
            "method": "rack-axis straight approach with locked wrist yaw",
            "closing_axis_world": self.scene.rack_attitude[:3, 0].tolist(),
            "waypoints_world_m": [point.tolist() for point in waypoints],
        }
        self.drive(np.concatenate(paths))

    def visual_align(self, *, place):
        name = "place" if place else "pick"
        nominal = self.marked_target(place)
        camera = self.views.cameras[0]
        use_depth_rim = (
            not place and camera.has_depth and "vial_rim_radius_m" in self.scene.rack
        )
        for attempt in range(6):
            flange = self.flange()

            def capture():
                if camera.has_depth:
                    bgr, depth = camera.capture_rgbd(6)
                else:
                    bgr, depth = camera.capture(), None
                return bgr, depth, self.flange()

            # The order anchor remains fixed while the wrist moves. The extra
            # coarse XY perturbation belongs to the hint, not the address.
            anchor = self.order_anchors[place]
            start_view = self.flange()[:3, 3].copy()

            def move_view(xyz):
                try:
                    nodes = self.planner.collision.screen_path(
                        lambda: self.planner.cartesian(
                            self.q(),
                            xyz,
                            self.attitude,
                            self.jaws(),
                            fine=True,
                            holding=self.held,
                        )
                    )
                except MotionError as exc:
                    raise ViewBlocked(str(exc)) from exc
                self.drive(nodes, speed=0.012)

            search = acquire_target(
                self.vision,
                anchor,
                nominal,
                self.rack_pose[:3, :2],
                place,
                capture,
                move_view,
            )
            self.report["vision"].setdefault(name + "_acquisition", []).append(
                search.evidence
            )
            if not search.acquired:
                raise MotionError(
                    f"The wrist could not resolve the marked {name} target after reobservation."
                )
            measured = search.point
            explored = any(search.evidence[-1]["offset_m"])
            if explored:
                self.straight(start_view, fine=True, speed=0.012)
            image, depth, flange = capture()
            if place:
                held = flange @ self.held
                length = (nominal[2] - held[2, 3]) / held[2, 2]
                axis_point = held[:3, 3] + held[:3, 2] * length
            else:
                if use_depth_rim and not explored:
                    # Depth refines the RGB-addressed rim when the optical fit is available.
                    try:
                        refined = depth_rim_center(
                            self.vision, Keyframe(image, depth, flange), measured
                        )
                    except MotionError:
                        refined = measured
                    if inside_slot_opening(
                        refined,
                        anchor,
                        self.rack_pose[:3, :2],
                        self.scene.rack["clear_width_m"],
                    ):
                        measured = refined
                axis_point = apply(flange, self.model.grasp_in_flange)
                axis_point[2] = nominal[2]
            delta = measured - axis_point
            delta[2] = 0.0
            error = float(np.linalg.norm(delta))
            annotated = self.vision.annotate(
                image,
                flange,
                nominal,
                measured,
                axis_point,
                f"{name}: {error * 1000.0:.2f} mm",
            )
            cv2.imwrite(str(self.output / f"d435_{name}_{attempt:02d}.png"), annotated)
            self.report["vision"].setdefault(name, []).append({"iteration": attempt, "residual_mm": error * 1000.,
                                                         "xy_mm": (delta[:2] * 1000.).tolist()})
            if error <= .00032:
                return measured
            if error > .005 or attempt == 5:
                break
            step = delta * min(.9, .0025 / error)
            self.straight(flange[:3, 3] + step, fine=True, speed=.012)
        raise MotionError(f"D435 {name} XY servo did not converge to 0.32 mm.")

    def pick_align(self):
        self.pick_point = self.visual_align(place=False)
        if self.args.scan:
            last = self.report["vision"]["pick"][-1]["iteration"]
            self.report["inspection"]["source"] = {"slot": f"Rack_A/{self.args.source}", "occupied": True,
                                              "image": f"d435_pick_{last:02d}.png"}

    def descend(self):
        at = np.r_[self.pick_point[:2], self.clamp_z] - self.attitude @ self.model.grasp_in_flange
        rejected = []
        for gap in (PICK_GAP_M, .0108, .0106, .0104):
            if gap != PICK_GAP_M:
                self.set_gap(gap)
                self.hold(.32)
            joints = self.q()
            sliders = self.jaws()
            try:
                path = self.planner.cartesian(joints, at, self.attitude, sliders, fine=True)
            except MotionError as error:
                rejected.append({"command_gap_mm": gap * 1000., "reason": str(error)})
                continue
            self.report["pick_motion"].update({"command_gap_mm": gap * 1000.,
                                          "measured_gap_mm": (sliders[1] - sliders[2]) * 1000.,
                                          "rejected_approach_gaps": rejected})
            self.drive(path, speed=.017)
            return
        self.report["pick_motion"]["rejected_approach_gaps"] = rejected
        raise MotionError(f"No clear front-facing descent between the neighboring vials: {rejected[-1]['reason']}")

    def clamp(self):
        self.contacts.mode = "grasp"
        self.set_gap(.004, touch=True)
        self.set_pad_effort(PAD_EFFORT_N)
        self.hold(.35)
        self.frame("01_clamp")

    def proof(self):
        self.contacts.mode = "hold"
        start = self.tube_poses()[self.scene.source_path]
        initial_holding = self.current_payload()
        waypoint = self.flange()[:3, 3] + np.array([0., 0., .008])
        self.straight(waypoint, fine=True, speed=.012, predicted=initial_holding)
        raised = self.tube_poses()[self.scene.source_path]
        lift = float(raised[2, 3] - start[2, 3])
        self.report["gripper"]["proof_lift_mm"] = lift * 1000.
        self.report["gripper"]["fingers_in_contact"] = sorted(part.rsplit("/", 1)[1] for part in self.contacts.touched_jaws)
        if lift < .0068 or lift > .0092 or FINGERS != self.contacts.touched_jaws:
            raise MotionError(f"Native grip not confirmed. Vial rose {lift * 1000.:.2f} mm.")
        self.held = self.current_payload()
        tilt = self.attitude @ self.held[:3, 2]
        self.report["gripper"]["held_vial_tilt_deg"] = angle_to_down(-tilt)
        self.observe_tubes()

    def lift(self):
        current = self.flange()[:3, 3]
        payload_offset = self.attitude @ self.held[:3, 3]
        self.travel_bottom_z = self.scene.slot_z + .047
        if getattr(self.args, "layout", None) == "open":
            # With the higher seats the original lift exceeds upright arm reach.
            # Carry 10 mm above the taller shell. The planner checks the entire
            # arm and held tube against both lids, the center tag and other vials.
            from pxr import UsdGeom
            bounds = UsdGeom.BBoxCache(0., ["default"])
            rims = [bounds.ComputeWorldBound(self.scene.stage.GetPrimAtPath(
                    f"{STATION}/{rack}/Shell")).ComputeAlignedRange().GetMax()[2] for rack in ("Rack_A", "Rack_B")]
            self.travel_bottom_z = max(rims) + .010
            self.report["carry_vial_bottom_z_m"] = self.travel_bottom_z
        self.straight(np.r_[current[:2], self.travel_bottom_z - payload_offset[2]])
        self.frame("02_lift")
        self.wrist_evidence("d435_source_after.png", np.r_[self.pick_point[:2], self.scene.slot_z],
                            f"Red rack {self.args.source} after pickup")

    def approach_scanner(self):
        scanner = self.scene.scanner
        self.held = self.current_payload()
        self.scan_pivot = self.held[:3, 3] + SCAN_BAND_Z_M * self.held[:3, 2]
        failures = []
        # Position a band of the cylinder inside the scanner view using the mount geometry.
        for distance in (scanner.distance + .010, scanner.distance, .095):
            self.scan_center = apply(scanner.world_from_scanner, np.array([0., 0., -distance]))
            for angle in (0., -12., -24., -36.):
                try:
                    route, attitude = self.plan_scan_angle(angle)
                except MotionError as error:
                    failures.append({"distance_m": distance, "wrist_yaw_deg": angle, "reason": str(error)})
                    continue
                self.drive(route, speed=.060)
                self.attitude = attitude
                self.scan_start_angle = angle
                self.report["scan"]["planned_distance_mm"] = distance * 1000.
                self.report["scan"]["entry_wrist_yaw_deg"] = angle
                self.report["scan"]["rejected_poses"] = failures
                self.frame("scanner_presentation")
                return
        self.report["scan"]["rejected_poses"] = failures
        raise MotionError("No collision-free entry to the scanner rotation region was found.")

    def plan_scan_angle(self, angle):
        attitude = Rotation.from_euler("z", angle, degrees=True).as_matrix() @ self.scene.rack_attitude
        start = self.q()
        yaw = planar_yaw(self.model.flange(start)[:3, 0], attitude[:3, 0])
        return self.planner.carry(start, self.scan_center, self.held, yaw, self.jaws(),
                             pivot_in_flange=self.scan_pivot)

    def read_scanner(self):
        scanner = self.scene.scanner
        read_camera = self.views.camera(scanner.reader.SCANNER_CAMERA, scanner.resolution)
        self.views.cameras.append(read_camera)
        detector = cv2.QRCodeDetector()
        scan = self.report["scan"]
        scan["mode"] = "stop-and-read axial rotation"
        scan["observations"] = []
        scan["blocked_rotation"] = []
        scanner_from_world = np.linalg.inv(scanner.world_from_scanner)
        first_tube = self.tube_poses()[self.scene.source_path]

        def sample(angle):
            index = len(scan["observations"])
            image = read_camera.capture(12 if index == 0 else 5)
            self.live_scanner = read_camera
            self.scan_frame = image
            payload = scanner.reader.decode_frame(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), detector, scanner.contrast)
            matched = payload == scanner.expected_qr
            status = "matched" if matched else "other QR" if payload else "no read"
            measured = self.tube_poses()[self.scene.source_path]
            axis_point = apply(scanner_from_world @ measured, np.array([0., 0., SCAN_BAND_Z_M]))
            filename = f"scanner_trial_{index + 1:02d}.png"
            cv2.imwrite(str(self.output / filename), image)
            actual = float(np.degrees(planar_yaw(self.scene.rack_attitude[:3, 0], self.flange()[:3, 0])))
            self.scan_attempt = {"number": index + 1, "yaw_deg": actual, "status": status}
            scan["observations"].append({
                "target_yaw_deg": angle, "measured_yaw_deg": actual, "decoded_qr": payload,
                "status": status, "image": filename, "simulation_s": self.steps * PHYSICS_DT,
                "measured_tube_turn_deg": float(np.degrees(planar_yaw(first_tube[:3, 0], measured[:3, 0]))),
                "axis_center_in_scanner_mm": (axis_point * 1000.).tolist(),
            })
            print(f"SCANNER VIEW {index + 1} yaw={actual:.1f} {status}", flush=True)
            if matched:
                self.scan_code = payload
                self.scan_time = datetime.now(timezone.utc).isoformat()
                cv2.imwrite(str(self.output / "scanner_read.png"), image)
                scan.update({"decoded_qr": payload, "attempts": index + 1, "image": "scanner_read.png",
                             "measured_distance_mm": -axis_point[2] * 1000.,
                             "matched_wrist_yaw_deg": actual, "read_at_utc": self.scan_time})
            self.hold(.30 if matched else .18)
            return matched

        def sweep():
            start_angle = self.scan_start_angle
            if sample(start_angle):
                return
            for direction in (-1., 1.):
                passed = [start_angle]
                for step in range(1, int(360. / SCAN_STEP_DEG)):
                    angle = start_angle + direction * step * SCAN_STEP_DEG
                    try:
                        path, attitude = self.plan_scan_angle(angle)
                    except MotionError as blocked:
                        scan["blocked_rotation"].append({"yaw_deg": angle, "reason": str(blocked)})
                        break
                    self.scan_attempt = {"number": len(scan["observations"]) + 1, "yaw_deg": angle,
                                         "status": "turning"}
                    self.drive(path, speed=.035)
                    self.attitude = attitude
                    passed.append(angle)
                    if sample(angle):
                        return
                if direction < 0.:
                    # Return along the checked sector before trying the opposite direction.
                    for angle in reversed(passed[:-1]):
                        path, self.attitude = self.plan_scan_angle(angle)
                        self.scan_attempt = {"number": len(scan["observations"]), "yaw_deg": angle,
                                             "status": "returning"}
                        self.drive(path, speed=.035)

        try:
            sweep()
        finally:
            self.live_scanner = None
            read_camera.product.hydra_texture.set_updates_enabled(False)
        if self.scan_code is None:
            cv2.imwrite(str(self.output / "scanner_unread.png"), self.scan_frame)
            raise MotionError("The EW-3200 found no matching QR in the reachable rotation sector.")
        self.hold(.8)

    def square_after_scan(self):
        path, attitude = self.plan_scan_angle(0.)
        self.drive(path, speed=.035)
        self.attitude = attitude
        self.report["scan"]["exit_wrist_yaw_deg"] = float(
            np.degrees(planar_yaw(self.scene.rack_attitude[:3, 0], self.flange()[:3, 0])))

    def transfer(self):
        goal = np.r_[self.dst[:2], self.travel_bottom_z]
        current = self.q()
        opening = self.jaws()
        self.attitude = self.scene.rack_attitude
        offset = self.scene.rack_attitude @ self.held[:3, 3]
        path = self.planner.cartesian(current, goal - offset, self.scene.rack_attitude, opening, holding=self.held)
        self.carry_flange_z = goal[2] - offset[2]
        near = np.r_[self.dst[:2], self.scene.slot_z + .006] - offset
        self.planner.cartesian(path[-1], near, self.scene.rack_attitude, opening, holding=self.held)
        self.drive(path, speed=.060)
        self.report["transfer"] = {"yaw_change_deg": 0., "method": "straight with the camera facing the racks"}
        self.frame("03_transfer")

    def place_align(self):
        self.place_point = self.visual_align(place=True)

    def insert(self):
        self.contacts.mode = "insert"
        offset = self.attitude @ self.held[:3, 3]
        axis = self.attitude @ self.held[:3, 2]
        tilt = angle_to_down(-axis)
        if tilt > 3.:
            raise MotionError(f"Held vial axis is tilted by {tilt:.2f}° at insertion.")
        # Enter the opening axially and leave a short final seating distance for gravity.
        bottom_z = self.scene.floor_z + .005
        current_bottom = self.flange()[:3, 3] + offset
        target_axis = self.place_point[:2] - axis[:2] * (self.scene.slot_z - bottom_z) / axis[2]
        entry_z = self.scene.slot_z + .004
        above = np.r_[target_axis, entry_z] - offset
        self.straight(above, fine=True, speed=.027)
        end = np.r_[target_axis, bottom_z] - offset
        if current_bottom[2] <= self.scene.slot_z:
            raise MotionError("No vertical approach clearance remains over the destination slot.")
        self.straight(end, fine=True, speed=INSERT_FEED_M_S)
        self.frame("04_insert")

    def release(self):
        self.contacts.mode = "release"
        self.held = None
        self.set_pad_effort(0.)
        self.observe_tubes()
        self.set_gap(PLACE_GAP_M, touch=True)
        self.hold(.35)
        self.observe_tubes()

    def retreat(self):
        waypoint = self.flange()[:3, 3] + np.array([0., 0., .070])
        if getattr(self.args, "layout", None) == "open":
            # The upright carry pose above this same opening already cleared
            # the shell and the seated vial. Return the empty wrist to its height.
            waypoint[2] = self.carry_flange_z
        self.straight(waypoint, speed=.032)
        self.hold(.45)
        self.frame("05_placed")

    def check_vial_placement(self):
        """Independent simulator judge, sampled after release and retreat."""
        scene = self.scene
        final = self.tube_poses()
        tube = final[scene.source_path]
        cell = pose(scene.stage, scene.dest_owner) @ scene.target_cell_in_box
        center = cell[:3, 3]
        bottom = tube[:3, 3]
        top = apply(tube, np.array([0., 0., scene.vial_height]))
        targets = np.array([item[:3, 3] for item in final.values()])
        drift = max(float(np.linalg.norm(final[name][:3, 3] - self.initial_tubes[name][:3, 3]))
                    for name in self.paths if name != scene.source_path)
        linear_speed = float(np.linalg.norm(self.vials.get_velocities()[self.source_index, :3]))
        half_space_z = (np.stack((bottom, top)) - center) @ cell[:3, 2]
        inside = inside_slot_opening([bottom, top], center, cell[:3, :2], scene.rack["clear_width_m"])
        contacts_now = set(self.contacts.vial_contacts.values())
        outcome = {
            "source_empty": not inside_slot_opening(targets, scene.source_cell[:3, 3], scene.source_cell[:3, :2],
                                                   scene.rack["clear_width_m"]).any(),
            "released": self.held is None and contacts_now.isdisjoint(FINGERS),
            "in_target_slot": bool(inside.all() and half_space_z[0] < 0. < half_space_z[1]),
            "supported_by_target_floor": scene.dest_floor in contacts_now,
            "settled": linear_speed <= .006,
            "placed_vial": scene.source_path,
            "target_slot": f"Rack_B/{self.args.destination}",
            "destination_xy_error_mm": float(np.linalg.norm((bottom - center) @ cell[:3, :2]) * 1000.),
            "seating_height_error_mm": float(abs(half_space_z[0] - scene.evidence["slot_floor_rack_z_m"]) * 1000.),
            "placed_vial_tilt_deg": float(np.degrees(np.arccos(np.clip(tube[2, 2], -1., 1.)))),
            "placed_vial_speed_mm_s": linear_speed * 1000.,
            "other_vials_max_displacement_mm": drift * 1000.,
        }
        outcome["placed"] = all(outcome[k] for k in ("source_empty", "released", "in_target_slot",
                                                      "supported_by_target_floor", "settled"))
        self.report["outcome"] = outcome
        return outcome["placed"]

    def verify(self):
        if not self.check_vial_placement():
            raise MotionError(f"Physical placement verification failed: {self.report['outcome']}.")
        if self.report["outcome"]["other_vials_max_displacement_mm"] > .6:
            raise MotionError(f"Another vial moved during transfer: {self.report['outcome']}.")
        top = apply(self.tube_poses()[self.scene.source_path], np.array([0., 0., self.scene.vial_height]))
        self.wrist_evidence("d435_destination_after.png", top,
                            f"Yellow rack {self.args.destination} after placement")

    def update_record(self):
        stage = self.scene.stage
        if self.scan_code != self.scene.scanner.expected_qr or not self.report["outcome"]["placed"]:
            raise MotionError("The inventory update requires a matching QR read and a verified placement.")
        slots = {}
        for rack_name in ("Rack_A", "Rack_B"):
            grid = stage.GetPrimAtPath(f"{STATION}/{rack_name}/Slots")
            slots.update({f"{rack_name}/{slot.GetAttribute('tubeSlot:id').Get()}": None for slot in grid.GetChildren()})
        tubes = {}
        for path in sorted(self.paths):
            prim = stage.GetPrimAtPath(path)
            identity = prim.GetAttribute("tube:qrPayload").Get()
            location_path, = prim.GetRelationship("tube:initialSlot").GetTargets()
            slot = stage.GetPrimAtPath(location_path).GetAttribute("tubeSlot:id").Get()
            location = f"{location_path.GetParentPath().GetParentPath().name}/{slot}"
            if identity in tubes or slots[location] is not None:
                raise MotionError(f"An initial simulation inventory entry is duplicated at {location}.")
            slots[location] = identity
            tubes[identity] = {"qr_code": identity, "location": location}
        origin = f"Rack_A/{self.args.source}"
        destination = f"Rack_B/{self.args.destination}"
        if slots[origin] != self.scan_code or slots[destination] is not None:
            raise MotionError("The scanned vial and planned move disagree with the initial inventory.")
        timestamp = datetime.now(timezone.utc).isoformat()
        slots[origin] = None
        slots[destination] = self.scan_code
        change = {"qr_code": self.scan_code, "previous_location": origin, "location": destination,
                  "scan_at_utc": self.scan_time, "updated_at_utc": timestamp, "state": "placed_verified"}
        tubes[self.scan_code] = change
        inventory = {"scope": "Isaac Sim cycle", "scene_sha256": self.report["source_sha256"],
                     "vial_count": len(tubes), "slots": slots, "tubes": tubes, "last_move": change}
        target = self.output / "inventory.json"
        write_json(target, inventory)
        self.report["inventory_update"] = {"file": target.name, **change}
        if self.views.video is not None:
            self.hold(1.5)

    def run(self):
        args = self.args
        steps = [(State.MOVE_TO_OBSERVATION, self.move_to_observation)] if args.scan else []
        steps.extend([
            (State.SURVEY, self.survey), (State.APPROACH_PICK, self.pick_approach),
            (State.ALIGN_PICK, self.pick_align), (State.DESCEND, self.descend), (State.CLAMP, self.clamp),
            (State.VERIFY_GRIP, self.proof), (State.LIFT, self.lift),
        ])
        if args.scan:
            steps.extend([(State.APPROACH_SCANNER, self.approach_scanner), (State.SCAN, self.read_scanner),
                          (State.ALIGN_AFTER_SCAN, self.square_after_scan)])
        steps.extend([
            (State.TRANSFER, self.transfer),
            (State.ALIGN_PLACE, self.place_align), (State.INSERT, self.insert), (State.RELEASE, self.release),
            (State.RETREAT, self.retreat), (State.VERIFY, self.verify),
        ])
        if args.scan:
            steps.append((State.UPDATE_RECORD, self.update_record))
        for state, command in steps:
            self.state = state
            self.state_record("start")
            command()
            self.state_record("complete")
