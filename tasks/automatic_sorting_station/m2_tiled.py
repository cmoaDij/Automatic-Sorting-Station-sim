"""Acquire live tiled RTX wrist images on CUDA and project registered orders onto them."""

import csv
import json
import math

import cv2
import numpy as np
import torch
from m2_layout import LIGHTS, PROJECT, SLOTS, overview_catalog, vision_geometry
from m2_native import ParallelStation
from m2_observation import TargetObservation, flange_fk
from perception.center_marker import register_center


class WristTiles:
    def __init__(self, paths, scale=1):
        import omni.replicator.core as rep

        self.count = len(paths)
        self.scale = scale
        self.product = rep.create.render_product_tiled(
            cameras=paths, tile_resolution=(640 * scale, 480 * scale)
        )
        self.color = rep.AnnotatorRegistry.get_annotator(
            "rgb", device="cuda:0", do_array_copy=False
        )
        self.color.attach([self.product.path])

    def get(self, world):
        import warp as wp

        cols = math.ceil(math.sqrt(self.count))
        for _ in range(48):
            world.render()
            data = self.color.get_data()
            if isinstance(data, dict):
                data = data["data"]
            if isinstance(data, wp.array) and data.size:
                rgba = wp.to_torch(data)
                if rgba.device.type != "cuda":
                    raise RuntimeError("Tiled RGB left the GPU")
                h, w = 480 * self.scale, 640 * self.scale
                frames = (
                    rgba.view(-1, h, cols, w, 4)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(-1, h, w, 4)[: self.count, :, :, :3]
                )
                if self.scale == 2:
                    # Accumulate the four source pixels in integer precision on the GPU.
                    frames = (
                        frames.reshape(self.count, 480, 2, 640, 2, 3)
                        .sum((2, 4), dtype=torch.int32)
                        .add_(2)
                        .div_(4, rounding_mode="floor")
                        .byte()
                    )
                return frames
        raise RuntimeError("No CUDA tiled RGB buffer")

    def close(self):
        self.color.detach([self.product.path])
        self.product.destroy()


class StationWrist:
    """Live downward wrist stream. Each observation uses the current measured encoders."""

    def __init__(self, station, scale=2):
        from m1_camera import GaussianField
        from motion import WRIST, Piper
        from perception.vision import WristVision
        from pxr import Usd

        stage = Usd.Stage.Open(station.scene)
        self.station = station
        self.model = Piper(stage)
        self.vision = WristVision(vision_geometry(stage))
        self.target = TargetObservation(
            self.vision.K, self.vision.flange_from_camera, station.count, station.device
        )
        # The door visibility check follows the rendered camera calibration.
        self.render_eye = self.target.eye
        self.survey_valid = torch.zeros_like(self.target.registered)
        self.survey_rack = torch.eye(4, device=station.device).repeat(
            station.count, 1, 1
        )
        self.door = GaussianField(
            stage.GetAttributeAtPath("/World/SDGS.station:gaussianSource")
            .Get()
            .resolvedPath
        ).means
        self.tiles = WristTiles(
            [
                p.partition("/Workstation/")[0] + WRIST.removeprefix("/World")
                for p in station.arms["primary"]._physics_view.prim_paths
            ],
            scale,
        )

    def frame(self):
        arm = self.station.arms["primary"]
        fk = flange_fk(
            self.model,
            arm.get_joint_positions(joint_indices=self.station.axes["primary"]),
        )
        camera = fk @ self.render_eye
        local = (self.door[None] - camera[:, :3, 3][:, None, :]) @ camera[:, :3, :3]
        pix = local @ self.target.K.T
        uv = pix[:, :, :2] / pix[:, :, 2:]
        if (
            (local[:, :, 2] > 0)
            & (uv[:, :, 0] > -32)
            & (uv[:, :, 0] < 672)
            & (uv[:, :, 1] > -32)
            & (uv[:, :, 1] < 512)
        ).any():
            raise ValueError(
                "This wrist pose includes door hardware. Use the full M1 composite sensor for this view."
            )
        return self.tiles.get(self.station.world), fk

    def register(self, survey, fk, lanes=None):
        """Register each lane using only its wrist image and measured encoder pose."""
        from perception.vision import MotionError

        records = []
        if lanes is None:
            lanes = range(self.station.count)
        for lane in lanes:
            self.target.invalidate(lane)
            self.survey_valid[lane] = False
            rgb = survey[lane].cpu().numpy()
            flange = fk[lane].cpu().numpy()
            try:
                rack, rms = register_center(self.vision, rgb[:, :, ::-1].copy(), flange)
                passed = rms <= 1.0
                reason = None if passed else "Center reprojection exceeded 1 px"
            except MotionError as exc:
                rms, passed, reason = None, False, str(exc)
            if passed:
                self.survey_rack[lane] = torch.as_tensor(
                    rack, device=self.station.device, dtype=torch.float32
                )
                self.survey_valid[lane] = True
            records.append(
                {
                    "lane": lane,
                    "rms_px": rms,
                    "passed": passed,
                    "reason": reason,
                    "marker": "center",
                }
            )
        return records

    def set_orders(self, ids, points_in_rack, teach_pixels, bias_m, *, planes, cameras):
        """Select the training perturbation at reset. Keep CAD out of the actor and visual fitter.

        planes contains the physical centers/axes of the selected slots. cameras contains
        all planned close views for these lanes. A changed fixture requires registration again.
        """
        from m2_target_check import constrain_bias

        if not self.survey_valid[ids].all():
            raise ValueError("A valid RGB survey is required for the selected lanes")
        transforms = self.survey_rack[ids].cpu().numpy()
        estimate = (transforms[:, :3, :3] @ points_in_rack.cpu().numpy()[..., None])[
            ..., 0
        ] + transforms[:, :3, 3]
        selected, ok = constrain_bias(
            self.vision.K,
            cameras,
            *planes,
            self.vision.rack["clear_width_m"],
            estimate,
            transforms[:, :3, :2],
            bias_m.cpu().numpy(),
        )
        bias_m = torch.as_tensor(
            selected, dtype=points_in_rack.dtype, device=self.station.device
        )
        valid = torch.as_tensor(ok, device=self.station.device)
        self.target.reset(
            ids, self.survey_rack[ids], points_in_rack, teach_pixels, bias_m
        )
        self.target.invalidate(ids[~valid])
        return bias_m, valid

    def observe(self):
        return self.target.observe(*self.frame())


def run(args):
    import omni.usd
    from m2_target_check import SlotCheck
    from perception.vision import slot_center
    from pxr import Sdf, UsdGeom
    from v4_sequence import OBSERVATION_1

    station = ParallelStation(
        args.scene, args.envs, fixed_optical_stock=args.fixed_optical_stock,
        dense_optical_stock=args.both_slot_modes,
    )
    stock = "dynamic inventory"
    if args.both_slot_modes:
        stock = "200 visual tubes with the placement target vacated per lane"
    elif args.fixed_optical_stock:
        stock = "authored fixed visual inventory"
    (args.output / "capture.json").write_text(
        json.dumps(
            {
                "lanes": args.envs,
                "render_scale": args.render_scale,
                "stock": stock,
                "both_slot_modes": args.both_slot_modes,
            },
            indent=2,
        )
        + "\n"
    )
    wrist = StationWrist(station, args.render_scale)
    model, vision, obs = wrist.model, wrist.vision, wrist.target
    evaluator = SlotCheck(station, vision.K, vision.flange_from_camera)
    arm = station.arms["primary"]
    axes = station.axes["primary"]
    n = args.envs
    device = station.device
    tensor = lambda a: torch.as_tensor(a, device=device, dtype=torch.float32)

    def move(q):
        # Each prescreen snapshot starts from the same stock. A camera-pose teleport
        # from the previous cell can otherwise scatter vials before the next survey.
        station.reset(torch.arange(n, device=device))
        arm.set_joint_positions(q, joint_indices=axes)
        arm.set_joint_position_targets(q, joint_indices=axes)
        arm.set_joint_velocities(torch.zeros_like(q), joint_indices=axes)
        station.world.step(render=False)
        for _ in range(5):
            station.world.render()
        return wrist.frame()

    runtime = omni.usd.get_context().get_stage()
    env_paths = [
        path.partition("/Workstation/")[0] for path in arm._physics_view.prim_paths
    ]
    hidden_targets = []

    def configure_stock(cases, pick):
        paths = [
            f"{env}/Tubes/Rack_{rack}_R{row + 1:02d}_C{col + 1:02d}"
            for env, (rack, row, col, _) in zip(env_paths, cases, strict=True)
        ]
        targets = [UsdGeom.Imageable(runtime.GetPrimAtPath(p)) for p in paths]
        # The clone prims inherit env_0. Override that tube's visibility in the
        # other lanes before hiding it in env_0 for its own placement case.
        source_lane = env_paths.index("/World/envs/env_0")
        source_tube = paths[source_lane].split("/Tubes/", 1)[1]
        with Sdf.ChangeBlock():
            for attr in hidden_targets:
                attr.Set(UsdGeom.Tokens.inherited)
            hidden_targets.clear()
            if not pick[source_lane]:
                for env in env_paths:
                    if env != env_paths[source_lane]:
                        UsdGeom.Imageable(
                            runtime.GetPrimAtPath(f"{env}/Tubes/{source_tube}")
                        ).CreateVisibilityAttr(UsdGeom.Tokens.inherited)
            for target, loaded in zip(targets, pick, strict=True):
                if not loaded:
                    hidden_targets.append(
                        target.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                    )
        for target, loaded in zip(targets, pick, strict=True):
            if (target.ComputeVisibility() == UsdGeom.Tokens.inherited) != loaded:
                raise RuntimeError(f"Wrong optical target stock at {target.GetPath()}")

    light_root = "/World/envs/env_0/Lighting/SideLamp/Head/"
    light_attrs = [
        runtime.GetAttributeAtPath(light_root + x + ".inputs:intensity")
        for x in ("Emitter", "RackBounce")
    ]
    light_attrs.append(
        runtime.GetAttributeAtPath(
            "/World/envs/env_0/Materials/LampDiffuser/Preview.inputs:emissiveColor"
        )
    )
    light_reference = [attr.Get() for attr in light_attrs]
    survey_q = OBSERVATION_1
    if args.survey_joints and args.overview_catalog:
        raise ValueError(
            "Choose either a qualified overview catalog or an individual diagnostic pose"
        )
    approved_views = (
        None
        if args.survey_joints
        else overview_catalog(args.scene, args.overview_catalog)
    )
    if args.survey_joints:
        samples = json.loads(args.survey_joints.read_text())
        survey_q = next(
            row["q"]
            for row in samples
            if row["pose"] == "recentered_pair" and row["light"] == "reference"
        )

    def aim(q, world_points, reference):
        # Pointing-only review seeded by the existing wrist poses. Collision and manipulation
        # are reviewed separately; the order and the measured registration define the target.
        def project(q, points):
            camera = flange_fk(model, q) @ obs.eye
            xyz = (
                camera[:, :3, :3].transpose(1, 2)
                @ (points - camera[:, :3, 3])[:, :, None]
            ).squeeze(2)
            pix = xyz @ obs.K.T
            return pix[:, :2] / pix[:, 2:3]

        basis = torch.eye(6, device=device) * 0.0005
        lower, upper = tensor(model.limits.T)
        for _ in range(5):
            uv = project(q, world_points)
            jac = (
                project(
                    (q[:, None] + basis).reshape(-1, 6),
                    world_points.repeat_interleave(6, 0),
                ).view(n, 6, 2)
                - uv[:, None]
            ).transpose(1, 2) / 0.0005
            delta = jac.transpose(1, 2) @ torch.linalg.solve(
                jac @ jac.transpose(1, 2) + torch.eye(2, device=device) * 25,
                (reference - uv)[:, :, None],
            )
            q = (q + delta.squeeze(-1).clamp(-0.08, 0.08)).clamp(lower, upper)
        return q

    try:
        rows = list(
            csv.DictReader((PROJECT / "MyResults/Wrist_Results/frames.csv").open())
        )
        seeds = {
            (r["rack"][-1], r["address"]): json.loads(r["joints_rad"])
            for r in rows
            if r["view"] == "wrist"
        }
        for light, gain in LIGHTS.items():
            folder = args.output / light
            folder.mkdir()
            for attr, value in zip(light_attrs, light_reference, strict=True):
                attr.Set(value * gain)
            if approved_views is not None:
                eligible = [
                    r
                    for r in approved_views
                    if r["light"] == light and r["passed"] and r["visible_slots"] == 200
                ]
                if not eligible:
                    raise ValueError(f"No fully visible overview at {light}")
                # Stratify the prescreen across the accepted height and lateral positions.
                choices = [
                    eligible[(lane + list(LIGHTS).index(light)) % len(eligible)]
                    for lane in range(n)
                ]
                survey_commands = tensor([r["q"] for r in choices])
            else:
                survey_commands = tensor(survey_q).repeat(n, 1)
            survey, fk = move(survey_commands)
            regs = wrist.register(survey, fk)
            cv2.imwrite(
                str(folder / "survey_lane0.png"), survey[0].cpu().numpy()[:, :, ::-1]
            )
            for row in regs:
                if approved_views is not None:
                    row["certified_overview"] = choices[row["lane"]]["pose"]
                row["first_view_pass"] = row["passed"]
                row["survey_j6_delta_rad"] = 0.0
            retries = (
                ([0.0] * (len(eligible) - 1))
                if approved_views is not None
                else (-0.035, 0.035, -0.075, 0.075)
            )
            for attempt, angle in enumerate(retries):
                missing = [i for i, row in enumerate(regs) if not row["passed"]]
                if not missing:
                    break
                if attempt == 0:
                    cv2.imwrite(
                        str(folder / "first_rejected.png"),
                        survey[missing[0]].cpu().numpy()[:, :, ::-1],
                    )
                if approved_views is not None:
                    retry_q = survey_commands.clone()
                    for lane in missing:
                        choices[lane] = eligible[
                            (eligible.index(choices[lane]) + 1) % len(eligible)
                        ]
                        retry_q[lane] = tensor(choices[lane]["q"])
                else:
                    retry_q = tensor(survey_q).repeat(n, 1)
                    retry_q[missing, 5] += angle
                retry_rgb, retry_fk = move(retry_q)
                for row in wrist.register(retry_rgb, retry_fk, missing):
                    row["first_view_pass"] = False
                    row["survey_j6_delta_rad"] = (
                        angle if approved_views is None else 0.0
                    )
                    if approved_views is not None:
                        row["certified_overview"] = choices[row["lane"]]["pose"]
                    regs[row["lane"]] = row
            (folder / "registration.json").write_text(json.dumps(regs, indent=2) + "\n")
            passed = [j for j, row in enumerate(regs) if row["passed"]]
            if not passed:
                (folder / "heatmaps.json").write_text("[]\n")
                continue
            racks = wrist.survey_rack
            records = []
            orders = (
                [(case, loaded) for loaded in (True, False) for case in SLOTS]
                if args.both_slot_modes
                else [(case, case[0] == "A") for case in SLOTS]
            )
            for start in range(0, len(orders), len(passed)):
                batch = [orders[0]] * n
                for j, lane in enumerate(passed):
                    batch[lane] = orders[(start + j) % len(orders)]
                cases, modes = zip(*batch)
                pick = np.array(modes)
                if args.both_slot_modes:
                    configure_stock(cases, pick)
                seed_q = tensor([seeds[r, l] for r, _, _, l in cases])
                pts = np.array(
                    [slot_center(vision.rack, "Rack_" + r, l) for r, _, _, l in cases]
                )
                pts[pick, 2] += vision.rack["tube_top_m"]
                teach = tensor(
                    np.where(pick[:, None], [[339.0, 336.0]], [[338.0, 317.0]])
                )
                points = tensor(pts)
                ids = torch.tensor(passed, device=device)
                used = passed[: min(len(passed), len(orders) - start)]
                recovery = {j: [] for j in used}
                attempts = len(eligible) if approved_views is not None else 1
                initial_views = choices.copy() if approved_views is not None else None
                for attempt in range(attempts):
                    q = aim(
                        seed_q,
                        (racks[:, :3, :3] @ points[:, :, None]).squeeze(2)
                        + racks[:, :3, 3],
                        teach,
                    )
                    rgb, flange = move(q)
                    measured_q = (
                        arm.get_joint_positions(joint_indices=axes).cpu().numpy()
                    )
                    centers, axes_true = evaluator.target_planes(cases, vision.rack, pick)
                    camera_np = (flange.cpu().numpy() @ vision.flange_from_camera)[None]
                    wrist.set_orders(
                        ids,
                        points[ids],
                        teach[ids],
                        torch.zeros((len(ids), 2), device=device),
                        planes=(centers[passed], axes_true[passed]),
                        cameras=camera_np[:, passed],
                    )
                    channels, uv, mask = obs.observe(rgb, flange)
                    missing = [j for j in used if not bool(mask[j])]
                    if not missing or attempt + 1 == attempts:
                        break
                    # An in-frame pixel can still straddle a divider after an
                    # imprecise registration. Retain the order and observe the
                    # central tag from another previously certified wrist pose.
                    alternate = survey_commands.clone()
                    before = wrist.survey_rack[missing].clone()
                    candidates = {}
                    for j in missing:
                        idx = (eligible.index(initial_views[j]) + attempt + 1) % len(
                            eligible
                        )
                        candidates[j] = eligible[idx]
                        alternate[j] = tensor(eligible[idx]["q"])
                    survey, survey_fk = move(alternate)
                    for k, reg in enumerate(wrist.register(survey, survey_fk, missing)):
                        j = reg["lane"]
                        recovery[j].append(
                            {
                                "rejected_baseline": choices[j]["pose"],
                                "alternate": candidates[j]["pose"],
                                "marker_rms_px": reg["rms_px"],
                                "registered": reg["passed"],
                            }
                        )
                        if reg["passed"]:
                            choices[j] = candidates[j]
                        else:
                            wrist.survey_rack[j] = before[k]
                            wrist.survey_valid[j] = True
                checks = evaluator.measure(
                    cases, flange.cpu().numpy(), uv.cpu().numpy(), vision.rack, pick
                )
                for j in used:
                    r, _, _, l = cases[j]
                    records.append(
                        {
                            "rack": r,
                            "slot": l,
                            "target_mode": "pick" if pick[j] else "place",
                            "lane": j,
                            "uv": uv[j].tolist(),
                            "in_crop": bool(mask[j]),
                            "q_rad": q[j].tolist(),
                            "measured_q_rad": measured_q[j].tolist(),
                            "overview_recovery": recovery[j],
                            "used_overview": choices[j]["pose"]
                            if approved_views is not None
                            else None,
                            **checks[j],
                        }
                    )
                    if l in ("D8", "F5") or (r, l) == ("A", "A1"):
                        prefix = records[-1]["target_mode"] + "_" if args.both_slot_modes else ""
                        crop = channels[j, 4:7].permute(1, 2, 0).cpu().numpy()
                        heat = channels[j, 7].cpu().numpy()
                        cv2.imwrite(
                            str(folder / f"{prefix}{r}_{l}_rgb.png"),
                            (crop[:, :, ::-1] * 255).astype("uint8"),
                        )
                        crop[:, :, 0] = np.maximum(crop[:, :, 0], heat)
                        cv2.imwrite(
                            str(folder / f"{prefix}{r}_{l}.png"),
                            (crop[:, :, ::-1] * 255).astype("uint8"),
                        )
                for axis in range(2):
                    for mm in (-5.0, -3.0, 3.0, 5.0):
                        bias = torch.zeros((n, 2), device=device)
                        bias[:, axis] = mm / 1000
                        selected, ok = wrist.set_orders(
                            ids,
                            points[ids],
                            teach[ids],
                            bias[ids],
                            planes=(centers[passed], axes_true[passed]),
                            cameras=camera_np[:, passed],
                        )
                        applied = np.zeros((n, 2))
                        applied[passed] = selected.cpu().numpy()
                        admitted = np.zeros(n, dtype=bool)
                        admitted[passed] = ok.cpu().numpy()
                        _, shift, visible = obs.observe(rgb, flange)
                        shifted_checks = evaluator.measure(
                            cases,
                            flange.cpu().numpy(),
                            shift.cpu().numpy(),
                            vision.rack,
                            pick,
                        )
                        for ix, j in enumerate(used):
                            records[start + ix].setdefault("bias_tests", []).append(
                                {
                                    "axis": "xy"[axis],
                                    "mm": mm,
                                    "applied_mm": float(applied[j, axis] * 1000),
                                    "baseline_admitted": bool(admitted[j]),
                                    "inside_opening": shifted_checks[j][
                                        "inside_opening"
                                    ],
                                    "shift_px": (shift[j] - uv[j]).tolist(),
                                    "in_crop": bool(visible[j]),
                                    "correct_address": shifted_checks[j][
                                        "correct_address"
                                    ],
                                }
                            )
                print(
                    light,
                    "tiled projected addresses",
                    len(records),
                    list(channels.shape),
                    flush=True,
                )
            (folder / "heatmaps.json").write_text(json.dumps(records, indent=2) + "\n")
            if args.both_slot_modes:
                for attr in hidden_targets:
                    attr.Set(UsdGeom.Tokens.inherited)
                hidden_targets.clear()
    finally:
        wrist.tiles.close()


if __name__ == "__main__":
    from m2_run import execute

    execute(run, tiled=True)
