"""Physical jaw-close, lift, return, release and retraction probes in isolated GPU stations."""

import json

import numpy as np
import torch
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
    def __init__(self, station, stage, routes, arm_gravity_control=False, hold_s=0.5):
        from isaacsim.core.prims import RigidPrim
        from motion import Piper

        self.s = station
        self.arm_gravity_control = arm_gravity_control
        self.hold_s = hold_s
        self.model = Piper(stage)
        self.depths = support_depths(stage)
        rows = json.loads(routes.read_text())
        by_address = {(r["rack"], r["slot"]): r for r in rows}
        self.plans = []
        self.routes = by_address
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
        self.arm = station.arms["primary"]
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
                "/World/envs/env_.*/Workstation/Robot/" + finger,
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

    def run(self, batch, inventory, active, fixture_snapshot):
        s = self.s
        arm = self.arm
        axes = s.axes["primary"]
        device = s.device
        ids = torch.as_tensor(active, device=device)

        def as_gpu(x):
            return torch.as_tensor(x, device=device, dtype=torch.float32)

        lane_ids = s.arm_lanes["primary"].cpu().tolist()
        commanded = [batch[i] for i in lane_ids]
        valid = [self.plans[i] is not None for i, _, _ in commanded]
        default = s.initial["primary"][:, axes].cpu().numpy()
        pre, contact, lift = [
            as_gpu(
                np.stack(
                    [
                        self.plans[i][k] if allow else default[j]
                        for j, ((i, _, _), allow) in enumerate(
                            zip(commanded, valid, strict=True)
                        )
                    ]
                )
            )
            for k in range(3)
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
        rows = [self.routes[SLOTS[i][0], SLOTS[i][3]] for i, _, _ in commanded]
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
            arm.set_max_efforts(
                torch.full_like(
                    pre[:, :2], self.model.padded_jaw.slider_effort_limit_n
                ),
                joint_indices=self.jaw[1:],
            )
        sampled = any("descent" in r for r in rows)
        if sampled:
            pad = torch.zeros_like(pre[:, :2])
            driven = (list(axes) if self.arm_gravity_control else []) + self.jaw[:1]
            limits = arm.get_max_efforts(joint_indices=driven)

        def step(target, ticks=None):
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
            return s.step("primary", target, ticks)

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

        def follow(points, widths=None):
            subdivisions = min(8, s.hz // 30) if independent else 1
            if widths is not None:
                points = torch.cat((points, widths[:, :, None]), dim=2)
            for target in travel_samples(points.unbind(1), subdivisions, metered):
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
            set_width_target(
                arm, self.jaw, value[:, None].contiguous(), self.model.padded_jaw
            )

        def move(a, b, ticks):
            for t in range(1, ticks + 1):
                u = t / ticks
                step(a + (b - a) * (u * u * (3 - 2 * u)))

        command_jaw(opened)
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
        if sampled:
            down, up = path("descent", 13), path("lift", 19)
            follow(down, capture_widths)
        else:
            move(pre, contact, 7)
        if metered:
            step(contact, s.hz // 8)
            for tick in range(1, 61):
                command_jaw(at_entry + (closed - at_entry) * smooth_fraction(tick / 60))
                step(contact, s.hz // 120)
        else:
            command_jaw(closed)
        if sampled and not self.model.padded_jaw:
            from v4_sequence import GRASP_EFFORT_N

            pad[:] = as_gpu([-GRASP_EFFORT_N / 2, GRASP_EFFORT_N / 2])
        step(contact, s.hz // 8 if metered else (18 if sampled else 5) * (s.hz // 30))
        initial = inventory.get_world_poses(indices=ids)[0].clone()
        close_frame = fixture_snapshot(batch)
        if sampled:
            follow(up)
        else:
            move(contact, lift, 9)
        step(lift, max(1, round(self.hold_s * s.hz)))
        raised, orientation = inventory.get_world_poses(indices=ids)
        lift_frame = fixture_snapshot(batch)
        raised, orientation = raised.clone(), orientation.clone()
        actual = arm.get_joint_positions(joint_indices=axes).clone()
        actual_jaw = arm.get_joint_positions(joint_indices=self.jaw).cpu().numpy()
        from motion import apply
        from scipy.spatial.transform import Rotation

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
        if sampled:
            returning = (
                path("return_path", 18, lambda r: r["lift"][:0:-1])
                if early_release
                else up.flip((1,))
            )
            start_index = 0
            for view in rows[0].get("observation_moves", []):
                stop = view["stop"]
                follow(returning[:, start_index : stop + 1])
                step(returning[:, stop].contiguous(), s.hz // 8)
                start_index = stop
            follow(returning[:, start_index:])
        else:
            move(lift, contact, 9)
        if sampled:
            pad.zero_()
        release = returning[:, -1].contiguous() if early_release else contact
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
        if metered:
            for tick in range(1, 31):
                command_jaw(
                    closed + (release_width - closed) * smooth_fraction(tick / 30)
                )
                step(release, s.hz // 120)
        else:
            command_jaw(release_width)
            step(release, 4 * (s.hz // 30))
        if sampled:
            withdraw = (
                path("withdrawal", 12, lambda r: r["descent"][-2::-1])
                if early_release
                else down.flip((1,))
            )
            follow(withdraw, withdraw_widths)
        else:
            move(contact, pre, 7)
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
        return result
