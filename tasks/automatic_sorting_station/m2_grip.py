"""Physical jaw-close, lift, return, release and retraction probes in isolated GPU stations."""

import hashlib
import json
import struct

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from m2_jaw import set_width_target, smooth_fraction, travel_samples
from m2_layout import SLOTS, support_depths


def local_contact_bounds(stage, body_path, shapes):
    from itertools import product

    from pxr import UsdGeom

    body = stage.GetPrimAtPath(body_path)
    cache = UsdGeom.BBoxCache(0, ["default"])
    boxes = [
        cache.ComputeRelativeBound(shape, body).ComputeAlignedRange()
        for shape in shapes
    ]
    lo = np.min([box.GetMin() for box in boxes], axis=0)
    hi = np.max([box.GetMax() for box in boxes], axis=0)
    return np.array(list(product(*zip(lo, hi, strict=True))))


class GripProbe:
    def __init__(self, station, stage, routes, arm_gravity_control=False, hold_s=0.5, candidates=(),
                 *, station_root="/World/envs/env_.*/Workstation"):
        from isaacsim.core.prims import RigidPrim
        from motion import Piper, pose

        self.s = station
        self.stage = stage
        self.arm_gravity_control = arm_gravity_control
        self.hold_s = hold_s
        self.model = Piper(stage)
        self.depths = support_depths(stage)
        rows = json.loads(routes.read_text())
        by_address = {(r["rack"], r["slot"]): r for r in rows}
        self.plans = []
        self.routes = by_address
        self.candidates = candidates
        for rack, _, _, slot in SLOTS:
            row = by_address[rack, slot]
            if "lift_joints" not in row:
                self.plans.append(None)
                continue
            if self.model.padded_jaw:
                self.model.padded_jaw.check_route(row)
            self.plans.append(
                (row["pregrasp_joints"], row["grasp_joints"], row["lift_joints"])
            )
        for row in candidates:
            if self.model.padded_jaw:
                self.model.padded_jaw.check_route(row)
        self.arm = station.arms["primary"]
        self.wrist_index = self.arm.body_names.index(self.model.arm[-1].child.rsplit("/", 1)[1])
        self.finger_indices = [self.arm.body_names.index(f"gripper_link{i}") for i in (1, 2)]
        sdk = pose(stage, self.model.root + "/flange_link/SDKFlange")
        self.sdk_in_finger = np.stack([np.linalg.solve(pose(stage, path), sdk) for path in sorted(self.model.fingers)])
        self.jaw = [
            self.arm.dof_names.index(k)
            for k in ("gripper", "gripper_joint1", "gripper_joint2")
        ]
        self.kp, self.kd = self.arm.get_gains(joint_indices=station.axes["primary"])
        self.fingers = []
        self.finger_bounds = []
        for finger in ("gripper_link1", "gripper_link2"):
            path = self.model.root + "/" + finger
            body = stage.GetPrimAtPath(path)
            cad = body.GetChild("FingerCAD")
            pads = (
                [p for p in cad.GetChildren() if p.GetName().startswith("InnerPad_")]
                if cad
                else []
            )
            self.finger_bounds.append(
                (path, local_contact_bounds(stage, path, pads or [body]))
            )
            view = RigidPrim(
                station_root + "/Robot/" + finger,
                name="friction_" + finger,
                reset_xform_properties=False,
            )
            view.initialize()
            self.fingers.append(
                (view, view._physics_view.get_material_properties().clone())
            )
        probe = "/World/Tubes/Rack_A_R01_C01"
        self.tube_bounds = local_contact_bounds(
            stage, probe, [stage.GetPrimAtPath(probe)]
        )

    def route(self, case):
        i, parameter, value = case
        rack, _, _, slot = SLOTS[i]
        return self.candidates[value] if parameter == "route" else self.routes[rack, slot]

    def run(self, batch, inventory, active, fixture_snapshot, contacts=None, *, trace_pickup=False, inventory_indices=None, fixture_poses=None):
        from m2_retention import MIN_FINGER_NORMAL_N, retained
        from m2_slot_faces import immersed_margin

        s = self.s
        arm = self.arm
        axes = s.axes["primary"]
        device = s.device
        ids = torch.as_tensor(active, device=device)

        def as_gpu(x):
            return torch.as_tensor(x, device=device, dtype=torch.float32)

        lane_ids = s.arm_lanes["primary"].cpu().tolist()
        commanded = [batch[i] for i in lane_ids]
        rows = [self.route(case) for case in commanded]
        guided = bool(rows[0].get("guided_return"))
        if guided and contacts is None:
            raise ValueError("A measured return requires the GPU PGS contact view.")
        valid = ["lift_joints" in r for r in rows]
        default = s.initial["primary"][:, axes].cpu().numpy()
        pre, contact, lift = [
            as_gpu(
                np.stack(
                    [
                        row[key] if allow else default[j]
                        for j, (row, allow) in enumerate(
                            zip(rows, valid, strict=True)
                        )
                    ]
                )
            )
            for key in ("pregrasp_joints", "grasp_joints", "lift_joints")
        ]
        gain = as_gpu([[v if d == "pd_scale" else 1.0] for _, d, v in commanded])
        arm.set_gains(kps=self.kp * gain, kds=self.kd * gain, joint_indices=axes)
        for view, base in self.fingers:
            lanes = [
                int(p.split("/")[3].split("_")[1])
                for p in view._physics_view.prim_paths
            ]
            mu = base.clone()
            mu[:, :, :2] *= torch.tensor(
                [
                    batch[e][2] if batch[e][1] == "friction_scale" else 1.0
                    for e in lanes
                ],
                device=mu.device,
            )[:, None, None]
            view._physics_view.set_material_properties(
                mu, torch.arange(len(mu), device=mu.device, dtype=torch.int32)
            )
        opened = as_gpu([self.model.opening(r.get("entry_gap_m", 0.030)) for r in rows])
        closed = as_gpu(
            [self.model.opening(r.get("closed_gap_m", 0.007)) for r in rows]
        )
        independent = bool(
            self.model.padded_jaw and self.model.padded_jaw.direct_finger_drives
        )
        metered = (
            independent and self.model.padded_jaw.slider_effort_limit_n is not None
        )
        if metered:
            maximum = self.model.padded_jaw.slider_effort_limit_n
            effort = as_gpu([[r.get("pickup_effort_limit_n", maximum)] for r in rows])
            arm.set_max_efforts(
                effort.expand(-1, 2).contiguous(),
                joint_indices=self.jaw[1:],
            )
        sampled = any("descent" in r for r in rows)
        if sampled:
            pad = torch.zeros_like(pre[:, :2])
            driven = (list(axes) if self.arm_gravity_control else []) + self.jaw[:1]
            limits = arm.get_max_efforts(joint_indices=driven)
        pickup_trace = [[] for _ in batch]
        carry_trace = [[] for _ in batch]
        command_hashes = [hashlib.sha256() for _ in batch]
        jaw_target = opened
        for j, e in enumerate(lane_ids):
            if metered:
                command_hashes[e].update(struct.pack("<f", float(effort[j, 0])))
        step_number = 0
        phase = None
        lift_start = 0

        def measure(target, actual):
            frames = fixture_snapshot(batch)
            load = contacts(batch, frames, walls=True)
            xyz, quaternion = inventory.get_world_poses(indices=ids)
            xyz = (xyz - s.origins).cpu().numpy()
            tube_rot = Rotation.from_quat(quaternion.cpu().numpy(), scalar_first=True).as_matrix()
            links = arm._physics_view.get_link_transforms()[:, [self.wrist_index, *self.finger_indices]].cpu().numpy()
            wrists = links[:, 0]
            wrist_rot = Rotation.from_quat(wrists[:, 3:]).as_matrix()
            flange_rot = wrist_rot @ self.model.end_from_flange[:3, :3]
            flange_pos = wrists[:, :3] - contacts.origins[lane_ids] + wrist_rot @ self.model.end_from_flange[:3, 3]
            # With both slider drives at their force limit the midpoint can move
            # relative to the wrist. Reconstruct the grip frame from both measured bodies.
            fingers = links[:, 1:]
            finger_rot = Rotation.from_quat(fingers[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3)
            midpoint = (fingers[:, :, :3] + (finger_rot @ self.sdk_in_finger[:, :3, 3, None])[..., 0]).mean(1)
            midpoint -= contacts.origins[lane_ids]
            jaw_frames = finger_rot @ self.sdk_in_finger[:, :3, :3]
            pair_q = Rotation.from_matrix(jaw_frames.reshape(-1, 3, 3)).as_quat().reshape(-1, 2, 4)
            pair_q[:, 1] *= np.where((pair_q[:, 0] * pair_q[:, 1]).sum(1) >= 0, 1, -1)[:, None]
            jaw_rot = Rotation.from_quat(pair_q.mean(1)).as_matrix()
            diagnostic = trace_pickup and phase in ("descent", "closure", "lift")
            if diagnostic or trace_pickup and phase == "return":
                slides = arm.get_joint_positions(joint_indices=self.jaw).cpu().numpy()
            patches = None
            if diagnostic and (phase == "closure" or phase == "lift" and step_number - lift_start <= s.hz // 6):
                patches = contacts.finger_patches(xyz, tube_rot)
            for j, e in enumerate(lane_ids):
                center, rotation, _ = frames[e]
                base = rotation.T @ (xyz[e] - center)
                direction = rotation.T @ tube_rot[e, :, 2]
                sample = dict(
                    phase=phase, physics_step=step_number,
                    tube_base_in_slot_mm=(1000 * base).tolist(),
                    tube_axis_in_slot=direction.tolist(),
                    tube_base_in_flange_mm=(1000 * (flange_rot[j].T @ (xyz[e] - flange_pos[j]))).tolist(),
                    tube_quat_in_flange_xyzw=Rotation.from_matrix(flange_rot[j].T @ tube_rot[e]).as_quat().tolist(),
                    tube_base_in_jaw_mm=(1000 * (jaw_rot[j].T @ (xyz[e] - midpoint[j]))).tolist(),
                    tube_quat_in_jaw_xyzw=Rotation.from_matrix(jaw_rot[j].T @ tube_rot[e]).as_quat().tolist(),
                    finger_normal_N=load[e, :2].tolist(), floor_normal_N=float(load[e, 2]),
                    slot_wall_lateral_normal_N=float(load[e, 3]),
                )
                i = batch[e][0]
                margin = immersed_margin(base, direction, self.depths[SLOTS[i][0]],
                                         contacts.bounds[i], contacts.profile)
                sample["immersed_wall_clearance_mm"] = 1000 * margin if margin is not None else None
                if phase in ("lift", "hold", "return"):
                    carry_trace[e].append(sample)
                if diagnostic or trace_pickup and phase == "return":
                    sample.update(
                        jaw_width_mm=float(1000 * (slides[j, 1] - slides[j, 2] + self.model.closed_gap)),
                        target_q=target[j].cpu().tolist(), actual_q=actual[j].cpu().tolist(),
                    )
                if diagnostic:
                    if patches is not None:
                        sample["finger_patches_in_vial"] = patches[e]
                    pickup_trace[e].append(sample)

        def step(target, ticks=None):
            nonlocal step_number
            if sampled:
                gravity = arm.get_generalized_gravity_forces(joint_indices=driven)
                arm.set_joint_efforts(
                    torch.cat(
                        (
                            gravity.clamp(-limits, limits),
                            arm.get_generalized_gravity_forces(
                                joint_indices=self.jaw[1:]
                            )
                            if metered
                            else pad,
                        ),
                        dim=1,
                    ),
                    joint_indices=driven + self.jaw[1:],
                )
            control_ticks = s.hz // s.control_hz
            remaining = control_ticks if ticks is None else ticks
            if contacts:
                inputs = torch.cat((target, jaw_target[:, None]), dim=1).cpu().numpy().astype("<f4", copy=False)
                for j, e in enumerate(lane_ids):
                    command_hashes[e].update(struct.pack("<I", remaining) + inputs[j].tobytes())
            sampled_carry = contacts and phase in ("lift", "hold", "return")
            while remaining:
                count = min(control_ticks, remaining) if sampled_carry else remaining
                actual = s.step("primary", target, count)
                step_number += count
                remaining -= count
                if sampled_carry or trace_pickup and phase:
                    measure(target, actual)
            return actual

        def path(key, count, fallback=None):
            return as_gpu(
                np.array(
                    [
                        (r[key] if key in r else fallback(r))
                        if ok
                        else [default[j]] * count
                        for j, (r, ok) in enumerate(zip(rows, valid, strict=True))
                    ]
                )
            )

        def follow(points, widths=None, rate_scale=1):
            subdivisions = s.control_hz // 30 if contacts else min(8, s.hz // 30)
            subdivisions = subdivisions if independent else 1
            if widths is not None:
                points = torch.cat((points, widths[:, :, None]), dim=2)
            for target in travel_samples(points.unbind(1), subdivisions * rate_scale, metered):
                if widths is not None:
                    command_jaw(target[:, -1])
                    target = target[:, :-1]
                step(target.contiguous(), s.hz // (30 * subdivisions))

        arm.set_joint_positions(pre, joint_indices=axes)
        arm.set_joint_velocities(torch.zeros_like(pre), joint_indices=axes)
        arm.set_joint_position_targets(pre, joint_indices=axes)
        jaw = torch.stack((opened, opened / 2, -opened / 2), dim=1)
        arm.set_joint_positions(jaw, joint_indices=self.jaw)
        arm.set_joint_velocities(torch.zeros_like(jaw), joint_indices=self.jaw)

        def command_jaw(value):
            nonlocal jaw_target
            jaw_target = value
            set_width_target(
                arm, self.jaw, value[:, None].contiguous(), self.model.padded_jaw
            )

        def align_extraction(points):
            """Center the held shaft while the lower end remains guided by the slot."""
            from scipy.spatial.transform import Rotation

            bias = np.zeros((len(batch), len(axes)))
            for tick, target in enumerate(
                travel_samples(points.unbind(1), s.control_hz // 30, metered)
            ):
                frames = fixture_snapshot(batch)
                loads = contacts(batch, frames)
                feet, attitudes = inventory.get_world_poses(indices=ids)
                feet = (feet - s.origins).cpu().numpy()
                shaft_axes = Rotation.from_quat(attitudes.cpu().numpy(), scalar_first=True).as_matrix()[:, :, 2]
                actual = arm.get_joint_positions(joint_indices=axes).cpu().numpy()
                for j, e in enumerate(lane_ids):
                    if not np.all(loads[e, :2] >= MIN_FINGER_NORMAL_N):
                        continue
                    center, slot_rotation, _ = frames[e]
                    up_axis = slot_rotation[:, 2]
                    from_slot = feet[e] - center
                    lateral = from_slot - up_axis * (from_slot @ up_axis)
                    flange = self.model.flange(actual[j])[:3, 3]
                    angle = np.cross(shaft_axes[e], up_axis)
                    angle *= min(.25, np.deg2rad(.15) / max(np.linalg.norm(angle), 1e-9))
                    xyz = -np.clip(lateral * .25, -.00012, .00012) + np.cross(angle, flange - feet[e])
                    jacobian = np.vstack(self.model.point_jacobians(actual[j], flange))
                    adjustment = np.linalg.solve(jacobian, np.r_[xyz, angle])
                    bias[j] = np.clip(bias[j] + adjustment, -.035, .035)
                step(target + as_gpu(bias), s.hz // s.control_hz)
            return as_gpu(bias)

        def move(a, b, ticks):
            for t in range(1, ticks + 1):
                u = t / ticks
                step(a + (b - a) * (u * u * (3 - 2 * u)))

        command_jaw(opened)
        if contacts:
            step(pre, s.hz // 8)
        capture_widths = None
        if any("descent_widths_m" in row for row in rows):
            capture_widths = as_gpu(
                [
                    [
                        self.model.opening(g)
                        for g in row.get(
                            "descent_widths_m",
                            [row.get("entry_gap_m", 0.030)] * len(row["descent"]),
                        )
                    ]
                    if ok
                    else [float(opened[j])] * 13
                    for j, (row, ok) in enumerate(zip(rows, valid, strict=True))
                ]
            )
        at_entry = opened if capture_widths is None else capture_widths[:, -1]
        phase = "descent"
        if sampled:
            down, up = path("descent", 13), path("lift", 19)
            follow(down, capture_widths)
        else:
            move(pre, contact, 7)
        phase = "closure"
        lead = rows[0].get("lift_during_close")
        hold_target = contact
        if lead:
            fractions = as_gpu([r["lift_during_close"] for r in rows])
        if metered:
            step(contact, s.hz // 8)
            for tick in range(1, 61):
                command_jaw(at_entry + (closed - at_entry) * smooth_fraction(tick / 60))
                if lead:
                    progress = ((tick / 60 - fractions[:, :1]) / (1 - fractions[:, :1])).clamp(0, 1)
                    progress = smooth_fraction(progress) * fractions[:, 1:]
                    hold_target = torch.lerp(contact, up[:, 1], progress)
                step(hold_target, s.hz // 120)
        else:
            command_jaw(closed)
        if sampled and not self.model.padded_jaw:
            from v4_sequence import GRASP_EFFORT_N

            pad[:] = as_gpu([-GRASP_EFFORT_N / 2, GRASP_EFFORT_N / 2])
        step(hold_target, s.hz // 8 if metered else (18 if sampled else 5) * (s.hz // 30))
        initial = inventory.get_world_poses(indices=ids)[0].clone()
        close_frame = fixture_snapshot(batch)
        if contacts:
            close_load = contacts(batch, close_frame)
        phase = "lift"
        lift_start = step_number
        lift_bias = torch.zeros_like(lift)
        if sampled:
            travel = torch.cat((hold_target[:, None], up[:, 1:]), dim=1) if lead else up
            if rows[0].get("aligned_extraction"):
                lift_bias = align_extraction(travel)
            else:
                follow(travel, rate_scale=rows[0].get("lift_time_scale", 1))
        else:
            move(contact, lift, 9)
        phase = "hold"
        step(lift + lift_bias, max(1, round(self.hold_s * s.hz)))
        phase = None
        raised, orientation = inventory.get_world_poses(indices=ids)
        lift_frame = fixture_snapshot(batch)
        if contacts:
            lift_load = contacts(batch, lift_frame)
        raised, orientation = raised.clone(), orientation.clone()
        actual = arm.get_joint_positions(joint_indices=axes).clone()
        actual_jaw = arm.get_joint_positions(joint_indices=self.jaw).cpu().numpy()
        from motion import apply

        tips = (raised - s.origins).cpu().numpy()
        tube_rot = Rotation.from_quat(
            orientation.cpu().numpy(), scalar_first=True
        ).as_matrix()
        apex_span = []
        for j, e in enumerate(lane_ids):
            target_box = self.tube_bounds @ tube_rot[e].T + tips[e]
            bodies = self.model.bodies(actual[j].cpu().numpy(), actual_jaw[j])
            gaps = []
            for finger, vertices in self.finger_bounds:
                finger_box = apply(bodies[finger], vertices)
                gaps.append(
                    float(
                        np.max(
                            np.maximum(
                                target_box.min(0) - finger_box.max(0),
                                finger_box.min(0) - target_box.max(0),
                            )
                        )
                    )
                )
            apex_span.append(gaps)
        errors = (actual - lift).abs().amax(dim=1)
        early_release = sampled and bool(
            self.model.padded_jaw and self.model.padded_jaw.direct_finger_drives
        )
        phase = "return"
        release_ok = [True] * len(batch)
        height_mm = 1000 * np.ptp(self.tube_bounds[:, 2])
        if contacts:
            motion_limit_mm = (1000 * self.model.padded_jaw.thickness_m if self.model.padded_jaw
                               else contacts.radial_play_mm)
        if guided:
            from m2_guided_return import ALIGN_SEGMENTS, EXIT_SEGMENTS, FEED_SEGMENTS, LiveReturnPlanner, projected_margin
            from m2_retention import endpoint_drift
            from motion import MotionError

            planner = LiveReturnPlanner(self.stage, self.model, inventory, inventory_indices, fixture_poses(), contacts.origins)
            plans, aligned_samples, failures = {}, {}, {}
            references = {}
            for j, e in enumerate(lane_ids):
                i = batch[e][0]
                center, rotation, _ = lift_frame[e]
                depth = self.depths[SLOTS[i][0]]
                sample = carry_trace[e][-1]
                references[e] = next(r for r in carry_trace[e] if r["phase"] == "hold")
                aligned_samples[e] = None
                failures[e] = None
                if sample["tube_base_in_slot_mm"][2] <= 0 or any(
                    min(r["finger_normal_N"]) < MIN_FINGER_NORMAL_N
                    or endpoint_drift(r, references[e], height_mm) > motion_limit_mm for r in carry_trace[e]
                ):
                    failures[e] = "Unstable grip or base below the mouth at the end of the hold"
                    continue
                try:
                    row = dict(rows[j], lift_joints=(lift + lift_bias)[j].cpu().tolist())
                    plans[e] = planner.plan(e, row, sample, tips[e], center, rotation, contacts.bounds[i], depth)
                except MotionError as error:
                    failures[e] = str(error)
            start_q = (lift + lift_bias).cpu().numpy()
            returning = as_gpu(np.array([plans[e]["return_path"] if e in plans else [start_q[j]] * (ALIGN_SEGMENTS + FEED_SEGMENTS + 1)
                                         for j, e in enumerate(lane_ids)]))
            release = lift + lift_bias
            segments = returning.shape[1] - 1
            subdivisions = s.control_hz // 30
            for tick, target in enumerate(travel_samples(returning.unbind(1), subdivisions, metered), start=1):
                distance = smooth_fraction(tick / (segments * subdivisions)) * segments if metered else tick / subdivisions
                for e in lane_ids:
                    if failures[e]:
                        continue
                    sample = carry_trace[e][-1]
                    if min(sample["finger_normal_N"]) < MIN_FINGER_NORMAL_N or endpoint_drift(
                            sample, references[e], height_mm) > motion_limit_mm:
                        failures[e] = "Opposed grip or relative vial pose lost during return"
                    elif aligned_samples[e] is None and distance >= plans[e]["measured_return"]["alignment_end"]:
                        i = batch[e][0]
                        margin = projected_margin(sample, contacts.bounds[i], self.depths[SLOTS[i][0]], contacts.shaft_radius)
                        projected_mm = float(1000 * margin) if np.isfinite(margin) else None
                        aligned_samples[e] = dict(sample, projected_full_depth_clearance_mm=projected_mm)
                        if margin <= 0 or sample["tube_base_in_slot_mm"][2] <= 0:
                            failures[e] = "Held shaft projection does not clear the guide above the mouth"
                moving = torch.as_tensor([failures[e] is None for e in lane_ids], device=device)
                release = torch.where(moving[:, None], target, release)
                step(release.contiguous(), s.hz // s.control_hz)
            for e in plans:
                last = carry_trace[e][-1]
                gap = last["tube_base_in_slot_mm"][2] + 1000 * self.depths[SLOTS[batch[e][0]][0]]
                margin = last["immersed_wall_clearance_mm"]
                if not failures[e] and (margin is None or margin <= 0 or abs(gap - 2.) > contacts.radial_play_mm
                                        or min(last["finger_normal_N"]) < MIN_FINGER_NORMAL_N
                                        or endpoint_drift(last, references[e], height_mm) > motion_limit_mm):
                    failures[e] = "Pre-release pose, clearance or grip outside the planned seat"
            release_ok = [failures[e] is None for e in range(len(batch))]
        elif sampled:
            returning = (
                path("return_path", 18, lambda r: r["lift"][:0:-1])
                if early_release
                else up.flip((1,))
            )
            returning = returning + lift_bias[:, None]
            start_index = 0
            for view in rows[0].get("observation_moves", []):
                stop = view["stop"]
                follow(returning[:, start_index : stop + 1])
                step(returning[:, stop].contiguous(), s.hz // 8)
                start_index = stop
            follow(returning[:, start_index:])
            release = returning[:, -1].contiguous() if early_release else contact
        else:
            move(lift, contact, 9)
            release = contact
        if sampled:
            pad.zero_()
        if contacts:
            return_load = contacts(batch, fixture_snapshot(batch))
        phase = None
        withdraw_widths = None
        if capture_widths is not None:
            withdraw_widths = torch.stack(
                [
                    opened[j].expand(len(row["withdrawal"]))
                    if "withdrawal" in row
                    else capture_widths[j, :-1].flip((0,))
                    for j, row in enumerate(rows)
                ]
            )
        release_width = opened if withdraw_widths is None else withdraw_widths[:, 0]
        if guided:
            releasing = torch.as_tensor([release_ok[e] for e in lane_ids], device=device)
            release_width = torch.where(releasing, opened, closed)
        if metered:
            for tick in range(1, 31):
                command_jaw(
                    closed + (release_width - closed) * smooth_fraction(tick / 30)
                )
                step(release, s.hz // 120)
        else:
            command_jaw(release_width)
            step(release, 4 * (s.hz // 30))
        if guided:
            pre = torch.where(releasing[:, None], pre, release)
            parked = release.cpu().numpy()
            withdraw = as_gpu(np.array([plans[e]["withdrawal"] if release_ok[e] else [parked[j]] * (EXIT_SEGMENTS + 2)
                                        for j, e in enumerate(lane_ids)]))
            follow(withdraw)
        elif sampled:
            withdraw = (
                path("withdrawal", 12, lambda r: r["descent"][-2::-1])
                if early_release
                else down.flip((1,))
            )
            if rows[0].get("aligned_extraction"):
                taper = torch.linspace(1, 0, withdraw.shape[1], device=device)
                withdraw = withdraw + lift_bias[:, None] * taper[None, :, None]
            follow(withdraw, withdraw_widths)
        else:
            move(contact, pre, 7)
        if contacts:
            seat_load = []
            seat_clearance = []
            for _ in range(26):
                step(pre, s.hz // 40)
                frames = fixture_snapshot(batch)
                seat_load.append(contacts(batch, frames)[:, 2])
                pos, quat = inventory.get_world_poses(indices=ids)
                feet = (pos - s.origins).cpu().numpy()
                directions = Rotation.from_quat(quat.cpu().numpy(), scalar_first=True).as_matrix()[:, :, 2]
                margins = []
                for e, ((i, _, _), (center, rotation, _)) in enumerate(zip(batch, frames, strict=True)):
                    clearance = immersed_margin(rotation.T @ (feet[e] - center), rotation.T @ directions[e],
                                                self.depths[SLOTS[i][0]], contacts.bounds[i], contacts.profile)
                    margins.append(None if clearance is None else 1000 * clearance)
                seat_clearance.append(margins)
            seat_load = np.asarray(seat_load[-20:])
        else:
            step(pre, round(0.65 * s.hz))
        result = [None] * len(batch)
        for j, e in enumerate(lane_ids):
            dz = float(raised[e, 2] - initial[e, 2])
            mouth, frame, lift_margin = lift_frame[e]
            above = float((tips[e] - mouth) @ frame[:, 2])
            result[e] = {
                "gravity_feedforward": sampled,
                "arm_gravity_control": self.arm_gravity_control,
                "hold_s": self.hold_s,
                "grasp_trajectory_tested": valid[j],
                "lift_mm": 1000 * dz if valid[j] else None,
                "tip_at_close_m": (initial[e] - s.origins[e]).cpu().tolist(),
                "tip_at_lift_m": tips[e].tolist(),
                "finger_bounds_separation_mm": [1000 * v for v in apex_span[j]],
                "bottom_above_actual_divider_mm": 1000 * above,
                "fixture_address_margin_at_close_mm": 1000 * close_frame[e][2],
                "fixture_address_margin_at_lift_mm": 1000 * lift_margin,
                "cleared_mouth": bool(
                    valid[j]
                    and dz > self.depths[rows[j]["rack"]]
                    and above > 0
                    and min(close_frame[e][2], lift_margin) > 0
                    and max(apex_span[j]) <= 0
                ),
                "max_joint_tracking_error_at_lift_rad": float(errors[j])
                if valid[j]
                else None,
            }
            if self.model.padded_jaw:
                result[e]["padded_jaw"] = self.model.padded_jaw.report()
            if metered:
                result[e]["pickup_effort_limit_n"] = rows[j].get(
                    "pickup_effort_limit_n", self.model.padded_jaw.slider_effort_limit_n
                )
            if contacts:
                result[e].update(
                    closed_finger_normal_N=close_load[e, :2].tolist(),
                    lifted_finger_normal_N=lift_load[e, :2].tolist(),
                    return_finger_normal_N=return_load[e, :2].tolist(),
                    final_floor_support_N=seat_load[:, e].tolist(),
                )
            if trace_pickup:
                result[e]["pickup_trace"] = pickup_trace[e]
                result[e]["carry_trace"] = carry_trace[e]
            if contacts:
                result[e]["before_release"] = carry_trace[e][-1]
                result[e]["measured_at_apex"] = next(r for r in reversed(carry_trace[e]) if r["phase"] == "hold")
                result[e]["apex_slot_pose"] = dict(center_m=mouth.tolist(), rotation=frame.tolist())
                result[e]["final_wall_clearance_mm"] = [sample[e] for sample in seat_clearance[-20:]]
                result[e]["command_sha256"] = command_hashes[e].hexdigest()
                result[e]["command_physics_steps"] = step_number
                result[e]["release_commanded"] = release_ok[e]
                margins = [r["immersed_wall_clearance_mm"] for r in carry_trace[e]
                           if r["phase"] == "return" and r["immersed_wall_clearance_mm"] is not None]
                result[e]["minimum_return_wall_clearance_mm"] = min(margins, default=None)
                if guided:
                    result[e]["guided_return"] = dict(aligned=aligned_samples[e], stop_reason=failures[e],
                                                       plan=plans.get(e, {}).get("measured_return"))
                    if release_ok[e]:
                        result[e]["frozen_route"] = dict(plans[e], guided_return=False)
                result[e]["retention"] = retained(
                    carry_trace[e], motion_limit_mm, height_mm,
                )
        return result
