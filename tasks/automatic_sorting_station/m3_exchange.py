"""Run the nominal Rack B box exchange with one Piper-X arm and live GPU contacts."""

import argparse
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from m2_jaw import set_width_target, smooth_fraction
from m2_layout import ROOT, ROWS
from m2_physics import CONTROL_HZ, PHYSICS_HZ, GpuCapacityMonitor, configure_gpu_contacts, prepare_colliders
from m2_sort import commands, world_matrix
from simulation.results import write_json


SAMPLE_HZ = 30
SETTLED_SAMPLES = 20
SUPPORT_XY_TOLERANCE_M = .004
SUPPORT_ROTATION_TOLERANCE_DEG = 3.
# Keep the measured primary within one collision-check joint interval of park.
PARK_TOLERANCE_RAD = .007


def body_frame(view):
    xyz, quaternion = view.get_world_poses()
    return world_matrix(xyz[0].cpu().numpy(), quaternion[0].cpu().numpy())


def closed_lid_angle(body, lid, closed_in_body):
    relative = body[:3, :3].T @ lid[:3, :3] @ closed_in_body[:3, :3].T
    return float(-np.rad2deg(Rotation.from_matrix(relative).as_rotvec()[1]))


def finger_friction(view):
    tangents, _, counts, starts = (item.cpu().numpy() for item in view.get_friction_data(dt=1 / PHYSICS_HZ))
    return np.array([tangents[start:start + count].sum(axis=0) for start, count in
                     zip(starts[0, :2], counts[0, :2], strict=True)])


class Box:
    def __init__(self, stage, name, views, tube_view, stock, closed_in_body):
        from motion import pose
        from pxr import UsdGeom, UsdPhysics

        self.name = name
        self.body, self.lid = views
        self.closed_in_body = closed_in_body
        self.initial = pose(stage, name)
        self.tube_view = tube_view
        self.stock = stock
        body_from_world = np.linalg.inv(self.initial)
        bottom = name + "/HandlingCollisions/Plate"
        plate = UsdGeom.Mesh.Get(stage, bottom)
        plate_in_body = body_from_world @ pose(stage, bottom)
        self.bottom_points = np.array(plate.GetPointsAttr().Get()) @ plate_in_body[:3, :3].T + plate_in_body[:3, 3]
        self.cell_origins = {path: (body_from_world @ pose(stage, path))[:3, 3] for path in stock.values()}
        self.cell_mouths = np.array([(body_from_world @ pose(
            stage, f"{name}/Slots/R{ROWS.index(address[0]) + 1:02d}_C{int(address[1:]):02d}"))[2, 3]
            for address in stock])
        self.masses = {path: UsdPhysics.MassAPI(stage.GetPrimAtPath(path)).GetMassAttr().Get()
                       for path in (name, name + "Lid", *stock.values())}
        self.gross_kg = sum(self.masses.values())
        self.tube_frames = [body_from_world @ pose(stage, path) for path in stock.values()]
        self.tube_order = []

    def register_views(self):
        body_center = self.body.get_coms()[0].cpu().numpy().reshape(-1, 3)[0]
        lid_center = self.lid.get_coms()[0].cpu().numpy().reshape(-1, 3)[0]
        center = self.masses[self.name] * body_center + self.masses[self.name + "Lid"] * (
            self.closed_in_body[:3, :3] @ lid_center + self.closed_in_body[:3, 3])
        if self.tube_view is not None:
            names = self.tube_view._physics_view.prim_paths
            self.tube_order = [names.index(path) for path in self.stock.values()]
            positions = self.tube_view.get_coms()[0].cpu().numpy().reshape(-1, 3)[self.tube_order]
            center += sum(self.masses[path] * (frame[:3, :3] @ com + frame[:3, 3])
                          for path, frame, com in zip(self.stock.values(), self.tube_frames, positions, strict=True))
        self.center_in_body = center / self.gross_kg

    def observe(self, tool):
        body = body_frame(self.body)
        angle = closed_lid_angle(body, body_frame(self.lid), self.closed_in_body)
        retained = list(self.stock)
        max_shift = 0.
        cargo_pz = sum(self.masses[path] * view.get_linear_velocities()[0, 2].item() for path, view in
                       zip((self.name, self.name + "Lid"), (self.body, self.lid), strict=True))
        if self.tube_view is not None:
            xyz = self.tube_view.get_world_poses()[0].cpu().numpy()[self.tube_order]
            v_z = self.tube_view.get_linear_velocities()[:, 2].cpu().numpy()[self.tube_order]
            cargo_pz += np.array([self.masses[path] for path in self.stock.values()]) @ v_z
            local = (xyz - body[:3, 3]) @ body[:3, :3]
            delta = local - list(self.cell_origins.values())
            xy = np.max(np.abs(delta[:, :2]), axis=1)
            max_shift = float(xy.max())
            # A vial can rise inside the divider without leaving its addressed cell.
            inside = (xy < .00627) & (local[:, 2] < self.cell_mouths) & (delta[:, 2] > -.00627)
            retained = [address for address, same_cell in zip(self.stock, inside, strict=True) if same_cell]
        normals = np.array([view.get_contact_force_matrix(dt=1 / PHYSICS_HZ)[0].cpu().numpy()
                            for view in (self.body, self.lid)])
        fingers = np.linalg.norm(normals[:, :2], axis=2).sum(axis=0)
        vertical = normals[:, :2, 2].sum(axis=0) + sum(finger_friction(view)[:, 2] for view in (self.body, self.lid))
        return dict(box_xyz_m=body[:3, 3].tolist(), box_rpy_deg=Rotation.from_matrix(
                        body[:3, :3] @ self.initial[:3, :3].T).as_euler("xyz", degrees=True).tolist(),
                    bottom_z_m=float((self.bottom_points @ body[2, :3] + body[2, 3]).min()),
                    lid_deg=angle, lid_finger_N=float(np.linalg.norm(normals[1, :2], axis=1).sum()),
                    finger_normal_N=fingers.tolist(), hand_vertical_N=float(vertical.sum()),
                    support_N=dict(dock=float(normals[:, 2, 2].sum()), table=float(normals[:, 3, 2].sum())),
                    cargo_momentum_z_kg_m_s=float(cargo_pz), retained_slots=retained, max_cell_shift_m=max_shift,
                    body_in_tool_m=np.linalg.solve(tool, body)[:3, 3].tolist())


class Exchange:
    def __init__(self, world, model, arm, primary, boxes, neighbor_tubes, capacity, trace, park, *, shared=False):
        import torch

        self.world = world
        self.model = model
        self.arm = arm
        self.primary = primary
        self.boxes = boxes
        self.neighbor_tubes = neighbor_tubes
        self.neighbor_initial = neighbor_tubes.get_world_poses()[0].cpu().numpy()
        self.shared = shared
        self.primary_locked = not shared
        self.capacity = capacity
        self.trace = trace
        self.tick = 0
        self.phase = "reset"
        self.ops = torch
        self.axes = [arm.dof_names.index(name) for name in model.arm_names]
        self.jaws = [arm.dof_names.index(name) for name in ("gripper", "gripper_joint1", "gripper_joint2")]
        self.dofs = self.axes + self.jaws
        self.limits = arm.get_max_efforts(joint_indices=self.dofs)
        self.primary_axes = [primary.dof_names.index(name) for name in model.arm_names]
        self.primary_park = np.asarray(park)
        self.primary_limits = primary.get_max_efforts(joint_indices=self.primary_axes)
        if not shared:
            self.primary.set_joint_positions(self.cuda([park]), joint_indices=self.primary_axes)
        primary.set_joint_position_targets(primary.get_joint_positions())
        primary.set_joint_velocity_targets(primary.get_joint_velocities() * 0.)
        self.q = arm.get_joint_positions(joint_indices=self.axes)[0].cpu().numpy()
        self.width = 0.
        self.samples = deque(maxlen=SETTLED_SAMPLES)
        self.check_stock = False
        self.held_box = None
        self.peak_park_error_rad = 0.
        self.peak_neighbor_shift_m = 0.
        self.peak_slip_m = 0.

    def cuda(self, array):
        return self.ops.as_tensor(array, dtype=self.ops.float32, device="cuda:0")

    def initialize(self, q, width):
        self.q = np.asarray(q)
        self.arm.set_joint_positions(self.cuda([q]), joint_indices=self.axes)
        self.arm.set_joint_positions(self.cuda([[width, width / 2, -width / 2]]), joint_indices=self.jaws)
        self.arm.set_joint_velocities(self.cuda(np.zeros((1, len(self.dofs)))), joint_indices=self.dofs)
        self.set_width(width)

    def set_width(self, width):
        self.width = width
        set_width_target(self.arm, self.jaws, self.cuda([[width]]), self.model.padded_jaw)

    def observe(self):
        measured_q = self.arm.get_joint_positions(joint_indices=self.axes)[0].cpu().numpy()
        parked_q = self.primary.get_joint_positions(joint_indices=self.primary_axes)[0].cpu().numpy()
        neighbor_shift = self.neighbor_tubes.get_world_poses()[0].cpu().numpy() - self.neighbor_initial
        tool = self.model.flange(measured_q)
        return dict(phase=self.phase, step=self.tick * (PHYSICS_HZ // CONTROL_HZ), time_s=self.tick / CONTROL_HZ,
                    world_step=self.world.current_time_step_index,
                    opposite_q_rad=measured_q.tolist(), opposite_target_rad=self.q.tolist(),
                    primary_error_rad=float(np.max(np.abs(parked_q - self.primary_park))),
                    neighboring_stock_shift_m=float(np.linalg.norm(neighbor_shift, axis=1).max()),
                    boxes={box.name: box.observe(tool) for box in self.boxes})

    def record(self):
        from motion import MotionError

        row = self.observe()
        self.trace.write(json.dumps(row, allow_nan=False) + "\n")
        self.samples.append(row)
        if self.primary_locked:
            self.peak_park_error_rad = max(self.peak_park_error_rad, row["primary_error_rad"])
            if self.shared and row["primary_error_rad"] > PARK_TOLERANCE_RAD:
                raise MotionError("The primary did not remain at its checked park target during exchange.")
        self.peak_neighbor_shift_m = max(self.peak_neighbor_shift_m, row["neighboring_stock_shift_m"])
        if self.held_box is not None:
            box = row["boxes"][self.held_box]
            displacement = np.asarray(box["body_in_tool_m"]) - self.held_origin
            self.peak_slip_m = max(self.peak_slip_m, float(np.linalg.norm(displacement)))
            if abs(box["lid_deg"]) >= 2. or max(box["finger_normal_N"]) <= 0.:
                raise MotionError(f"The {self.held_box} lost its closed grip during carry.")
        if self.check_stock:
            if row["neighboring_stock_shift_m"] >= .00627:
                raise MotionError("A neighboring rack vial left its original cell.")
            for box in self.boxes:
                if row["boxes"][box.name]["retained_slots"] != list(box.stock):
                    raise MotionError(f"{box.name} lost a vial from its addressed cell during {self.phase}.")
        return row

    def mark(self, phase):
        self.phase = phase
        row = self.record()
        print(f"{phase} at step {row['step']} ({row['time_s']:.2f} s)", flush=True)
        return row

    def step(self, q):
        self.arm.set_joint_position_targets(self.cuda(q[None]), joint_indices=self.axes)
        self.arm.set_joint_velocity_targets(self.cuda(((q - self.q) * CONTROL_HZ)[None]), joint_indices=self.axes)
        gravity = self.arm.get_generalized_gravity_forces(joint_indices=self.dofs)
        self.arm.set_joint_efforts(gravity.clamp(-self.limits, self.limits), joint_indices=self.dofs)
        gravity = self.primary.get_generalized_gravity_forces(joint_indices=self.primary_axes)
        self.primary.set_joint_efforts(gravity.clamp(-self.primary_limits, self.primary_limits), joint_indices=self.primary_axes)
        self.q = q
        for _ in range(PHYSICS_HZ // CONTROL_HZ):
            self.world.step(render=False)
        self.tick += 1
        if self.tick % (CONTROL_HZ // SAMPLE_HZ) == 0:
            self.record()
        if self.tick % (CONTROL_HZ // 10) == 0:
            self.capacity.sample()

    def wait(self, seconds):
        for _ in range(round(seconds * CONTROL_HZ)):
            self.step(self.q)

    def follow(self, path, speed=.04):
        path = np.vstack((self.q, path))
        for q in commands(self.model, path, speed, .60, rate=CONTROL_HZ):
            self.step(q)

    def jaw(self, width):
        start = self.width
        for i in range(1, CONTROL_HZ // 2 + 1):
            self.set_width(start + (width - start) * smooth_fraction(i / (CONTROL_HZ // 2)))
            self.step(self.q)
        self.wait(.12)

    def live_poses(self):
        poses = {}
        for box in self.boxes:
            poses[box.name] = body_frame(box.body)
            poses[box.name + "Lid"] = body_frame(box.lid)
            if box.tube_view is not None:
                xyz, rotations = (item.cpu().numpy()[box.tube_order] for item in box.tube_view.get_world_poses())
                poses.update({path: world_matrix(position, rotation) for path, position, rotation in
                              zip(box.stock.values(), xyz, rotations, strict=True)})
        if self.shared:
            xyz, rotations = (part.cpu().numpy() for part in self.neighbor_tubes.get_world_poses())
            poses.update({path: world_matrix(position, rotation) for path, position, rotation in
                          zip(self.neighbor_tubes._physics_view.prim_paths, xyz, rotations, strict=True)})
        return poses

    def handoff_guard(self, stage, model, parked_model, parked_arm):
        """Check the handoff against the measured stock, lids, and stationary arm."""
        from motion import CollisionScene, pose

        joints = parked_arm.get_joint_positions()[0].cpu().numpy()
        axes = [parked_arm.dof_names.index(name) for name in parked_model.arm_names]
        jaws = [parked_arm.dof_names.index(name) for name in ("gripper", "gripper_joint1", "gripper_joint2")]
        live = {**self.live_poses(), **parked_model.bodies(joints[axes], joints[jaws])}
        guard = CollisionScene(stage, model, "", "")
        guard.fixture = [guard.placed(part[0], live[part[0].owner]) if part[0].owner in live else part
                         for part in guard.fixture]
        guard.update_tubes({shape.owner: live[shape.owner] if shape.owner in live else pose(stage, shape.owner)
                            for shape in guard.tubes})
        return guard

    def start_shared(self, stage, plan):
        """Command the primary to park, then move the opposite arm to the M3 entry."""
        from lid_sweep import PUSH_GAP_M
        from m3_exchange_plan import join
        from motion import MotionError, Planner
        from piper_eaik import AnalyticPiper

        self.set_width(float(self.arm.get_joint_positions(joint_indices=self.jaws)[0, 0].item()))
        primary_model = AnalyticPiper(stage)
        primary_jaws = [self.primary.dof_names.index(name) for name in ("gripper", "gripper_joint1", "gripper_joint2")]
        q = self.primary.get_joint_positions(joint_indices=self.primary_axes)[0].cpu().numpy()
        jaw = self.primary.get_joint_positions(joint_indices=primary_jaws)[0].cpu().numpy()
        self.check_stock = True
        self.mark("park primary after sorting")
        guard = self.handoff_guard(stage, primary_model, self.model, self.arm)
        planner = Planner(primary_model, guard)
        park_path = join(planner, q, self.primary_park, jaw, self.primary_park)
        for target in commands(primary_model, park_path, .040, .54, rate=CONTROL_HZ):
            self.primary.set_joint_position_targets(self.cuda([target]), joint_indices=self.primary_axes)
            self.primary.set_joint_velocity_targets(self.cuda([(target - q) * CONTROL_HZ]), joint_indices=self.primary_axes)
            self.step(self.q)
            q = target
        self.primary.set_joint_position_targets(self.cuda([self.primary_park]), joint_indices=self.primary_axes)
        self.primary.set_joint_velocity_targets(self.cuda(np.zeros((1, len(self.primary_axes)))), joint_indices=self.primary_axes)
        self.wait(SETTLED_SAMPLES / SAMPLE_HZ)
        if any(row["primary_error_rad"] > PARK_TOLERANCE_RAD for row in self.samples):
            raise MotionError("The primary did not settle within the checked park joint interval.")
        self.primary_locked = True
        # Resolve the opposite approach using the observed parked primary, not its authored transform.
        self.mark("primary parked")
        width = self.model.opening(PUSH_GAP_M)
        guard = self.handoff_guard(stage, self.model, primary_model, self.primary)
        for sample in np.linspace(self.width, width, 9):
            guard.require_clear(self.q, sample)
        self.jaw(width)
        entry = np.asarray(plan["close"]["entry"][0])
        bridge = join(Planner(self.model, guard), self.q, entry, width, entry)
        self.follow(bridge, .040)


def close_old(exchange, box, plan):
    from lid_sweep import PUSH_GAP_M
    from motion import MotionError

    width = exchange.model.opening(PUSH_GAP_M)
    exchange.jaw(width)
    exchange.mark("close approach")
    exchange.follow(plan["close"]["entry"])
    exchange.mark("close old lid")
    exchange.follow(plan["close"]["arc"], .045)
    exchange.follow(plan["paths"]["old_withdraw"], .025)
    exchange.mark("settle old lid")
    for _ in range(16):
        exchange.wait(.25)
        closed = exchange.samples[-1]["boxes"][box.name]
        if abs(closed["lid_deg"]) < 2. and closed["lid_finger_N"] <= .18 and closed["support_N"]["dock"] > 0.:
            exchange.mark("old lid closed")
            return
    raise MotionError("The old lid did not settle shut on the supported box after withdrawal.")


def open_spare(exchange, box, plan):
    from lid_sweep import PUSH_GAP_M
    from motion import MotionError

    route = plan["open"]
    exchange.jaw(exchange.model.opening(PUSH_GAP_M))
    initial_box = body_frame(box.body)
    placement = initial_box @ np.linalg.inv(plan["dock_pose"])

    def in_dock_frame(path):
        rebased = []
        previous = exchange.q
        for recorded in path:
            target = placement @ exchange.model.flange(recorded)
            q = exchange.model.solve(target[:3, 3], target[:3, :3], previous)
            if np.max(np.abs(q - previous)) > .35:
                raise MotionError("The adjusted spare-lid route crossed a joint branch.")
            rebased.append(q)
            previous = q
        return rebased

    exchange.follow(plan["paths"]["open_bridge"])
    exchange.follow(in_dock_frame(route["entry"]), .018)
    angles = np.array(route["angle_deg"])
    arc = np.array(route["arc"])
    normal = np.array(route["outward"])
    axis = -initial_box[:3, 1]
    compression = 0.
    exchange.mark("open spare lid")
    for _ in range(40 * 40):
        body = body_frame(box.body)
        angle = closed_lid_angle(body, body_frame(box.lid), box.closed_in_body)
        if angle >= angles[-1] - .3:
            break
        if np.linalg.norm(body[:3, 3] - initial_box[:3, 3]) > .003:
            raise MotionError("The spare moved out of its seated pose during opening.")
        measured_force = np.linalg.norm(box.lid.get_contact_force_matrix(dt=1 / PHYSICS_HZ)[0, :2].cpu().numpy(), axis=1).sum()
        if measured_force > 3.:
            raise MotionError(f"Lid contact reached {measured_force:.2f} N at {angle:.2f} degrees, above the 3 N limit.")
        requested = np.clip(angle + .35, 0., angles[-1])
        flange = placement @ exchange.model.flange([np.interp(requested, angles, by_joint) for by_joint in arc.T])
        outward = placement[:3, :3] @ np.array([np.interp(requested, angles, component) for component in normal.T])
        # Reinforce the lip normal in the swing plane to maintain opening torque.
        swing_outward = outward - axis * (outward @ axis)
        outward += .65 * swing_outward / np.linalg.norm(swing_outward)
        outward /= np.linalg.norm(outward)
        compression = np.clip(compression + np.clip((1.6 - measured_force) * .00012, -.0002, .00010), -.0003, .0028)
        target = exchange.model.solve(flange[:3, 3] - compression * outward, flange[:3, :3], exchange.q)
        if np.max(np.abs(target - exchange.q)) * 40 > 1.8:
            raise MotionError("The opening controller reached the commissioned wrist speed limit.")
        for q in np.linspace(exchange.q, target, CONTROL_HZ // 40 + 1)[1:]:
            exchange.step(q)
    else:
        raise MotionError(f"The active opening stalled at {angle:.2f} degrees.")
    exchange.mark("lid past balance")
    exchange.follow(in_dock_frame(route["retreat"]), .035)
    exchange.wait(8.)
    last = [row["boxes"][box.name] for row in exchange.samples]
    if any(row["lid_deg"] < 124. or row["lid_finger_N"] > .18 or row["support_N"]["dock"] <= 0.
           for row in last):
        raise MotionError("The spare lid did not remain at its open stop on the dock.")
    exchange.mark("spare lid open and stock verified")


def descend_to_table(exchange, box, goal, guard, support_path):
    from m3_exchange_plan import checked_joints
    from motion import MotionError

    feedback_hz = 10
    command_ticks = CONTROL_HZ // feedback_hz
    max_travel_m = .012 / feedback_hz
    angle_limit = np.deg2rad(SUPPORT_ROTATION_TOLERANCE_DEG)
    table_height = (box.bottom_points @ goal[2, :3] + goal[2, 3]).min()
    for _ in range(8 * feedback_hz):
        body = body_frame(box.body)
        offset = goal[:2, 3] - body[:2, 3]
        offset_m = np.linalg.norm(offset)
        rotation = Rotation.from_matrix(goal[:3, :3] @ body[:3, :3].T).as_rotvec()
        angle = np.linalg.norm(rotation)
        gap = (box.bottom_points @ body[2, :3] + body[2, 3]).min() - table_height
        flange = exchange.model.flange(exchange.q)
        held = np.linalg.solve(flange, body)
        if gap <= guard.request.security_margin:
            if offset_m > SUPPORT_XY_TOLERANCE_M or angle > angle_limit:
                raise MotionError(f"Table contact occurred at {offset_m * 1000:.2f} mm offset and {np.rad2deg(angle):.2f} degrees tilt.")
            return flange, held

        # Recover the loaded box pose above the table before lowering again.
        aligned = offset_m <= SUPPORT_XY_TOLERANCE_M / 2 and angle <= angle_limit / 2
        travel = np.r_[.3 * offset, -.5 * gap if aligned else 0.]
        travel *= max_travel_m / max(np.linalg.norm(travel), max_travel_m)
        tilt = .35 * rotation
        tilt *= .008 / max(np.linalg.norm(tilt), .008)
        desired = body.copy()
        desired[:3, 3] += travel
        desired[:3, :3] = Rotation.from_rotvec(tilt).as_matrix() @ body[:3, :3]
        target = desired @ np.linalg.inv(held)
        q = exchange.model.solve(target[:3, 3], target[:3, :3], exchange.q)
        checked_joints(exchange.model, [q])
        guard.require_clear(q, exchange.width, holding=held, payload_fixture_prefix=support_path)
        for sample in np.linspace(exchange.q, q, command_ticks + 1)[1:]:
            exchange.step(sample)
    raise MotionError("The old box did not reach the table during the checked descent.")


def footprint_error(box, body, goal):
    offsets = box.bottom_points @ (body[:2, :3] - goal[:2, :3]).T + body[:2, 3] - goal[:2, 3]
    return float(np.linalg.norm(offsets, axis=1).max())


def align_loaded_dock(exchange, box, goal, approach_height, guard, *, ramped=False, shoulder=False):
    """Correct the measured spare pose above the rails and confirm the footprint at rest."""
    from m3_exchange_plan import checked_joints
    from motion import MotionError, Planner

    command_ticks = CONTROL_HZ // 10
    body = body_frame(box.body)
    for _ in range(24):
        error = footprint_error(box, body, goal)
        print(f"Loaded dock footprint error {error * 1000:.3f} mm", flush=True)
        if error <= guard.request.security_margin:
            exchange.wait(.12)
            body = body_frame(box.body)
            if footprint_error(box, body, goal) <= guard.request.security_margin:
                return np.linalg.solve(exchange.model.flange(exchange.q), body)
            continue

        held = np.linalg.solve(exchange.model.flange(exchange.q), body)
        if shoulder:
            # Repeated starts and stops can roll the suspended box in the jaws.
            # Keep the origin high while correcting translation and tilt in one ramp.
            level = goal.copy()
            level[2, 3] = max(body[2, 3], approach_height - (box.bottom_points @ goal[2, :3]).min())
            frame = level @ np.linalg.inv(held)
            path = Planner(exchange.model, guard).follow(
                exchange.q, [(frame[:3, 3], frame[:3, :3])], exchange.width, holding=held)
            checked_joints(exchange.model, path)
            exchange.follow(path, .016)
            exchange.wait(.12)
            body = body_frame(box.body)
            continue

        target = body.copy()
        xy = .3 * (goal[:2, 3] - body[:2, 3])
        target[:2, 3] += xy * (.0012 / max(float(np.linalg.norm(xy)), .0012))
        tilt = .35 * Rotation.from_matrix(goal[:3, :3] @ body[:3, :3].T).as_rotvec()
        tilt *= .008 / max(float(np.linalg.norm(tilt)), .008)
        target[:3, :3] = Rotation.from_rotvec(tilt).as_matrix() @ body[:3, :3]
        clear_z = approach_height - (box.bottom_points @ target[2, :3]).min()
        target[2, 3] = max(target[2, 3], clear_z)
        frame = target @ np.linalg.inv(held)
        q = exchange.model.solve(frame[:3, 3], frame[:3, :3], exchange.q)
        samples = np.linspace(exchange.q, q, command_ticks + 1)
        checked_joints(exchange.model, samples[::3])
        for joint in samples[::3]:
            guard.require_clear(joint, exchange.width, holding=held)
        if ramped:
            # Use the checked leveling ramp and reobserve after a stationary dwell.
            exchange.follow([q], .016)
            exchange.wait(.12)
        else:
            for joint in samples[1:]:
                exchange.step(joint)
        body = body_frame(box.body)
    raise MotionError("The measured box footprint could not align above the dock.")


def place_on_support(exchange, box, goal, support_path, weight, destination, *, shoulder=False):
    from m3_exchange_plan import bind_payload, carrying_guard, checked_joints
    from motion import MotionError, Planner
    from pxr import UsdGeom

    exchange.wait(.20)
    live = exchange.live_poses()
    guard = carrying_guard(exchange.world.stage, exchange.model, box.name, live=live)
    body = live[box.name]
    held = bind_payload(exchange.model, guard, exchange.q, body)
    planner = Planner(exchange.model, guard)
    above = goal.copy()
    above[2, 3] = body[2, 3]
    loaded_dock = destination == "dock" and bool(box.stock)
    lower_before_level = loaded_dock or (destination == "dock" and exchange.shared)
    if lower_before_level:
        # Lower before leveling to keep the opposite wrist within the checked
        # Jacobian limit while the box is still clear of the dock rails.
        rail = exchange.world.stage.GetPrimAtPath(support_path)
        rail_height = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(rail).ComputeAlignedRange().GetMax()[2]
        approach_height = rail_height + .003
        approach = body.copy()
        approach[:2, 3] = goal[:2, 3]
        approach[2, 3] = approach_height - (box.bottom_points @ body[2, :3]).min()
        frame = approach @ np.linalg.inv(held)
        lower = planner.follow(exchange.q, [(frame[:3, 3], frame[:3, :3])], exchange.width, holding=held)
        checked_joints(exchange.model, lower)
        exchange.follow(lower, .018)
        exchange.wait(.10)
        exchange.mark("spare reached approach height above rails")
        body = body_frame(box.body)
        held = np.linalg.solve(exchange.model.flange(exchange.q), body)
        above[2, 3] = approach_height - (box.bottom_points @ goal[2, :3]).min()
    if lower_before_level and (exchange.shared or shoulder):
        held = align_loaded_dock(exchange, box, goal, approach_height, guard,
                                 ramped=len(box.stock) == 6, shoulder=shoulder)
    else:
        tolerance = guard.request.security_margin if destination == "dock" else SUPPORT_XY_TOLERANCE_M
        for attempt in range(6):
            if footprint_error(box, body, goal) <= tolerance:
                break
            if attempt == 5:
                raise MotionError(f"The measured box footprint could not align above the {destination}.")
            frame = above @ np.linalg.inv(held)
            level = planner.follow(exchange.q, [(frame[:3, 3], frame[:3, :3])], exchange.width, holding=held)
            checked_joints(exchange.model, level)
            exchange.follow(level, .016 if loaded_dock else .012)
            exchange.wait(.12)
            body = body_frame(box.body)
            held = np.linalg.solve(exchange.model.flange(exchange.q), body)
            # Leveling can shift the handle in the jaws. Check below at the measured approach height.
    exchange.mark(box.name.rsplit("/", 1)[-1] + " aligned above " + destination)
    if destination == "table" and box.stock:
        frame, held = descend_to_table(exchange, box, goal, guard, support_path)
        exchange.mark("loaded box reached table")
    else:
        frame = goal @ np.linalg.inv(held)
        lower = planner.cartesian(exchange.q, frame[:3, 3], frame[:3, :3], exchange.width, fine=True,
                                  holding=held, payload_fixture_prefix=support_path)
        checked_joints(exchange.model, lower)
        exchange.follow(lower, .012)
    target = frame[:3, 3].copy()
    # Positive hand load calls for descent. A downward load indicates preload
    # against the support, so back off while the jaws still hold the box.
    for _ in range(34):
        exchange.wait(.10)
        recent = list(exchange.samples)[-3:]
        support = np.mean([row["boxes"][box.name]["support_N"][destination] for row in recent])
        hand = np.mean([row["boxes"][box.name]["hand_vertical_N"] for row in recent])
        if support >= .8 * weight and abs(hand) <= .2 * weight:
            exchange.wait(.15)
            settled = list(exchange.samples)[-4:]
            if all(row["boxes"][box.name]["support_N"][destination] >= .8 * weight for row in settled):
                return
        else:
            limit = .00014 if support <= 0. else .00005
            target[2] -= np.clip(hand * .00005, -limit, limit)
            if abs(target[2] - frame[2, 3]) > .004:
                break
            q = exchange.model.solve(target, frame[:3, :3], exchange.q)
            guard.require_clear(q, exchange.width, holding=held, payload_fixture_prefix=support_path)
            for sample in np.linspace(exchange.q, q, 7)[1:]:
                exchange.step(sample)
    raise MotionError(f"The {destination} did not take the load from the opposite hand.")


def transfer(exchange, box, plan, label, source, destination, report, *, lift_only=False):
    from box_vision import Support
    from m3_box_setup import HANDLE_CLOSE_M, HANDLE_OPEN_M
    from m3_exchange_plan import DOCK, TABLE
    from motion import MotionError
    from pxr import UsdGeom

    path = plan["paths"]
    initial = body_frame(box.body)
    exchange.mark(label + " approach")
    exchange.follow(path[label + "_approach"], .020)
    close_m = plan.get("spare_close_m", HANDLE_CLOSE_M) if label == "spare" else HANDLE_CLOSE_M
    exchange.jaw(close_m)
    exchange.mark(label + " grip")
    exchange.follow(path[label + "_lift"], .020)
    exchange.wait(.25)
    apex = exchange.mark(label + " trial lift")["boxes"][box.name]
    rise = apex["box_xyz_m"][2] - initial[2, 3]
    weight = box.gross_kg * 9.81
    original_support = exchange.world.stage.GetPrimAtPath(DOCK if source == "dock" else TABLE)
    support_top = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(original_support).ComputeAlignedRange().GetMax()[2]
    clearance = apex["bottom_z_m"] - support_top
    report[label] = dict(measured_lift_m=rise, apex=apex, gross_kg=box.gross_kg, close_command_m=close_m,
                         com_body_m=box.center_in_body.tolist(), clearance_above_support_m=clearance)
    if label == "spare" and "spare_grip_raise_m" in plan:
        report[label]["grip_raise_m"] = plan["spare_grip_raise_m"]
        report[label]["grip_advance_m"] = plan.get("spare_grip_advance_m", 0.)
    if (rise <= .002 or clearance <= 0. or apex["support_N"][source] > .20 or min(apex["finger_normal_N"]) <= 0.
            or apex["hand_vertical_N"] < .8 * weight
            or abs(apex["lid_deg"]) >= 2.):
        raise MotionError(f"The {label} box did not clear its {source} under opposed finger load.")
    exchange.mark(label + " lift verified")
    if lift_only:
        return
    exchange.held_box = box.name
    exchange.held_origin = apex["body_in_tool_m"]
    exchange.peak_slip_m = 0.
    exchange.mark(label + " carry")
    exchange.follow(path[label + "_carry"], .040)
    exchange.mark(label + " carry complete")
    report[label]["peak_carry_slip_m"] = exchange.peak_slip_m
    exchange.held_box = None
    goal = np.asarray(plan["dock_pose"] if destination == "dock" else plan["stage_box_pose"])
    support = Support(destination, goal, SUPPORT_XY_TOLERANCE_M, .003, SUPPORT_ROTATION_TOLERANCE_DEG)
    exchange.mark(label + " lower")
    place_on_support(exchange, box, goal, DOCK if destination == "dock" else TABLE, weight, destination,
                     shoulder=label == "spare" and "spare_grip_raise_m" in plan)
    supported = exchange.mark(label + " before release")["boxes"][box.name]
    if not support.contains(body_frame(box.body)) or abs(supported["lid_deg"]) >= 2.:
        raise MotionError(f"The {label} box did not seat closed at its checked {destination} pose.")
    exchange.jaw(HANDLE_OPEN_M)
    exchange.follow(path[label + "_leave"], .020)
    exchange.wait(SETTLED_SAMPLES / SAMPLE_HZ)
    observed = [row["boxes"][box.name] for row in exchange.samples]
    terminal = exchange.mark(label + " supported after withdrawal")["boxes"][box.name]
    elapsed = (len(observed) - 1) / SAMPLE_HZ
    reaction = weight + (observed[-1]["cargo_momentum_z_kg_m_s"] - observed[0]["cargo_momentum_z_kg_m_s"]) / elapsed
    report[label].update(
        support_before_release_N=supported["support_N"][destination], final=terminal,
        expected_weight_N=weight, settled_reaction_N=reaction,
        min_support_N=min(row["support_N"][destination] for row in observed),
        max_finger_N=max(max(row["finger_normal_N"]) for row in observed),
    )
    if (not support.contains(body_frame(box.body)) or report[label]["min_support_N"] <= 0.
            or report[label]["max_finger_N"] > .18
            or abs(reaction - weight) > .20 * weight):
        raise MotionError(f"The {label} box did not remain supported through the seating observation.")


@dataclass(frozen=True)
class ExchangeAssets:
    scene: Path
    plan_path: Path
    plan: dict
    load: str
    lift_only: bool
    stock: dict
    handle_kg: dict
    closed_in_body: np.ndarray


def author_exchange(stage, source_scene, plan_path, *, load, vial_count=None, lift_only=False):
    """Author the exchange assets before collider cooking and before the first reset."""
    from pxr import PhysxSchema

    from m3_box_setup import (CARRY_BOXES, CENTERED_SPARE_CLOSE_M, OLD_BOX, SPARE_BOX,
                              SHOULDER_GRIPS, add_carry_handle, install_load, set_world_pose)
    from m3_exchange_plan import DOCK
    from motion import pose

    plan = json.loads(plan_path.read_text())
    if "spare_close_m" in plan and (load, vial_count, plan["spare_close_m"]) != ("partial", 6, CENTERED_SPARE_CLOSE_M):
        raise ValueError("The centered spare grip requires the checked six-vial close command")
    if "spare_grip_raise_m" in plan or "spare_grip_advance_m" in plan:
        offset = plan.get("spare_grip_advance_m", 0.), plan.get("spare_grip_raise_m")
        if "spare_close_m" not in plan or offset not in SHOULDER_GRIPS.values():
            raise ValueError("The shoulder route requires an approved offset on the centered grip")
    if Path(plan["source_scene"]).resolve() != source_scene.resolve():
        raise ValueError("The exchange plan was checked against a different USD stage.")
    PhysxSchema.PhysxCollisionAPI(stage.GetPrimAtPath(DOCK)).GetContactOffsetAttr().Set(.0001)
    handle_kg = {box: add_carry_handle(stage, box) for box in CARRY_BOXES}
    stock = install_load(stage, load, vial_count)
    closed_in_body = np.linalg.solve(pose(stage, SPARE_BOX), pose(stage, SPARE_BOX + "Lid"))
    if lift_only:
        set_world_pose(stage, OLD_BOX + "Lid", pose(stage, OLD_BOX) @ closed_in_body)
        for attr in ("localPos0", "localPos1", "localRot0", "localRot1", "lowerLimit", "upperLimit"):
            name = f"physics:{attr}"
            stage.GetAttributeAtPath(f"{OLD_BOX}Hinge.{name}").Set(stage.GetAttributeAtPath(f"{SPARE_BOX}Hinge.{name}").Get())
    scene = Path(stage.GetRootLayer().realPath).resolve()
    return ExchangeAssets(scene, plan_path.resolve(), plan, load, lift_only, stock, handle_kg, closed_in_body)


def create_exchange_scene(source_scene, output, plan_path, *, load, vial_count=None):
    """Create the shared authored station for continuous sort and qualified-load exchange."""
    from pxr import Usd

    if (load, vial_count) not in (("empty", None), ("partial", 6)):
        raise ValueError("The shared chain uses the verified M3 empty or balanced six-vial load")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    stage = Usd.Stage.CreateNew(str(output))
    stage.GetRootLayer().subLayerPaths = [str(source_scene.resolve(strict=True))]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    assets = author_exchange(stage, source_scene, plan_path, load=load, vial_count=vial_count)
    stage.GetRootLayer().Save()
    return assets


@dataclass(frozen=True)
class RegisteredExchange:
    assets: ExchangeAssets
    world: object
    model: object
    opposite: object
    primary: object
    boxes: tuple[Box, Box]
    neighbor: object


def register_exchange(world, assets, *, primary=None):
    """Register all shared contact and stock views so one reset initializes them."""
    from isaacsim.core.prims import Articulation, RigidPrim

    from m3_box_setup import CARRY_BOXES
    from m3_exchange_plan import DOCK, OPPOSITE, TABLE
    from piper_eaik import AnalyticPiper

    stage = world.stage
    if Path(stage.GetRootLayer().realPath).resolve() != assets.scene:
        raise ValueError("Open the exchange-authored station before registering the exchange")
    model = AnalyticPiper(stage, OPPOSITE)
    arm = world.scene.add(Articulation(OPPOSITE, name="opposite", reset_xform_properties=False))
    if primary is None:
        primary = world.scene.add(Articulation(ROOT + "/Robot", name="primary", reset_xform_properties=False))
    boxes = []
    for name in CARRY_BOXES:
        views = [world.scene.add(RigidPrim(path, name=path.rsplit("/", 1)[-1], reset_xform_properties=False,
                                         track_contact_forces=True, max_contact_count=1024,
                                         contact_filter_prim_paths_expr=[*sorted(model.fingers), DOCK, TABLE]))
                 for path in (name, name + "Lid")]
        contents = assets.stock[name]
        tube_view = world.scene.add(RigidPrim(list(contents.values()), name=name.rsplit("/", 1)[-1] + "Stock",
                                             reset_xform_properties=False)) if contents else None
        boxes.append(Box(stage, name, views, tube_view, contents, assets.closed_in_body))
    neighbor_paths = [str(prim.GetPath()) for prim in stage.GetPrimAtPath("/World/Tubes").GetChildren()
                      if prim.GetName().startswith("Rack_A_")]
    neighbor = world.scene.add(RigidPrim(neighbor_paths, name="NeighborStock", reset_xform_properties=False))
    return RegisteredExchange(assets, world, model, arm, primary, tuple(boxes), neighbor)


def execute_exchange(registered, output, capacity, *, colliders, shared=False, started=None):
    """Run the M3 contact controller without resetting the registered world."""
    import torch
    from pxr import Usd

    from m3_box_setup import HANDLE_OPEN_M
    from motion import MotionError

    if started is None:
        started = time.perf_counter()
    assets, world, model, boxes = registered.assets, registered.world, registered.model, registered.boxes
    lift_only = assets.lift_only
    if shared and lift_only:
        raise ValueError("The live chain requires a continuous exchange")
    for box in boxes:
        box.register_views()
    report = dict(status="started", scene=str(assets.scene), plan=str(assets.plan_path), gpu=torch.cuda.get_device_name(),
                  physics_hz=PHYSICS_HZ, control_hz=CONTROL_HZ, backend="gpu-pgs", load=assets.load, colliders=colliders,
                  inventory={box.name: list(box.stock) for box in boxes}, handle_mass_kg=assets.handle_kg,
                  shared_station=shared, entry_world_step=world.current_time_step_index)
    old, spare = boxes
    plan = {**assets.plan, "paths": assets.plan["paths"].copy()}
    paths = plan["paths"]
    with (output / "trace.jsonl").open("x", buffering=1) as trace:
        exchange = Exchange(world, model, registered.opposite, registered.primary, boxes, registered.neighbor,
                            capacity, trace, plan["primary_park_rad"], shared=shared)
        try:
            if shared:
                exchange.start_shared(Usd.Stage.Open(str(assets.scene)), plan)
            elif lift_only:
                width = HANDLE_OPEN_M
                paths["old_approach"] = paths["old_approach"][-5:]
                exchange.initialize(paths["old_approach"][0], width)
            else:
                from lid_sweep import PUSH_GAP_M

                width = model.opening(PUSH_GAP_M)
                exchange.initialize(plan["close"]["entry"][0], width)
            exchange.wait(.5)
            exchange.check_stock = True
            exchange.mark("initial load")
            if not lift_only:
                close_old(exchange, old, plan)
                exchange.jaw(HANDLE_OPEN_M)
                exchange.follow(paths["old_bridge"])
            transfer(exchange, old, plan, "old", "dock", "table", report, lift_only=lift_only)
            if not lift_only:
                exchange.follow(paths["spare_bridge"])
                transfer(exchange, spare, plan, "spare", "table", "dock", report)
                open_spare(exchange, spare, plan)
            report["status"] = "lift_verified" if lift_only else "exchange_verified"
        except MotionError as error:
            report.update(status="blocked", reason=str(error), failure_phase=exchange.phase)
            print(f"Stopped during {exchange.phase}: {error}", flush=True)
        report.update(final=exchange.observe(), wall_s=time.perf_counter() - started, gpu_buffers=capacity.buffers,
                      peak_primary_error_rad=exchange.peak_park_error_rad, peak_neighbor_shift_m=exchange.peak_neighbor_shift_m)
    write_json(output / "report.json", report)
    return report


def run(args, options):
    import carb.settings
    from isaacsim.core.api import World
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.stage import open_stage
    from pxr import PhysxSchema

    started = time.perf_counter()
    SimulationManager.enable_fabric(True)
    settings = carb.settings.get_settings()
    settings.set_bool("/physics/fabricUpdateTransformations", True)
    if not open_stage(str(args.scene.resolve())):
        raise OSError(args.scene)
    world = World(physics_dt=1 / PHYSICS_HZ, rendering_dt=1 / SAMPLE_HZ, stage_units_in_meters=1.,
                  set_defaults=False, physics_prim_path="/World/Physics", backend="torch", device="cuda:0")
    stage = world.stage
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.GetPrimAtPath("/World/SDGS").SetActive(False)
    physics = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
    configure_gpu_contacts(physics)
    physics.CreateTimeStepsPerSecondAttr().Set(PHYSICS_HZ)
    assets = author_exchange(stage, args.scene, options.plan, load=options.load,
                             vial_count=options.vial_count, lift_only=args.lift_only)
    colliders = prepare_colliders(stage)
    registered = register_exchange(world, assets)
    world.reset()
    settings.set_bool("/physics/updateToUsd", False)
    execute_exchange(registered, args.output, GpuCapacityMonitor(stage), colliders=colliders, started=started)


if __name__ == "__main__":
    from m2_run import execute

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--load", choices=("empty", "partial", "asymmetric", "full"), required=True)
    parser.add_argument("--vial-count", type=int, help="Even count per box for a partial or asymmetric load control")
    options, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    execute(lambda args: run(args, options))
