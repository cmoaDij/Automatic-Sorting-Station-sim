"""Apply frozen visual residuals to the local motions in a continuous sort."""

import hashlib
import json

import numpy as np
import torch
from m2_layout import overview_catalog, vision_geometry
from m2_observation import flange_fk
from m2_tiled import WristTiles
from m4_live import CONTROL_TICKS_PER_ACTION
from m4_observation import ActorObservation
from m4_residual import FILTER_ALPHA, PickupResidual
from motion import WRIST, MotionError
from perception.center_marker import register_center
from perception.vision import WristVision, slot_center


class SortResidual:
    def __init__(self, world, arm, axes, jaws, model, stage, stage_path, scene_path, options, output, render_scale,
                 *, jaw_bounds, overview_path=None, light="reference"):
        self.world, self.arm = world, arm
        self.axes, self.jaws, self.model = axes, jaws[1:], model
        self.device = arm.get_joint_positions().device
        self.vision = WristVision(vision_geometry(stage))
        self.encoder = ActorObservation(self.vision.K, self.vision.flange_from_camera, 1, self.device)
        self.ids = torch.zeros(1, dtype=torch.long, device=self.device)
        self.residual = PickupResidual(model, self.device, 1)
        self.jaw_bounds = jaw_bounds
        self.bias = self.tensor(options.m4_heatmap_bias_mm)[None] / 1000
        self.trace = output / "m4_actions.jsonl"
        self.capture = output / "wrist" if options.m4_record_observations else None
        if self.capture:
            self.capture.mkdir()
        self.actors, self.actor_hashes = {}, {}
        for phase, path in (("pick", options.m4_pick_actor), ("place", options.m4_place_actor)):
            self.actors[phase] = torch.jit.load(path, map_location=self.device).eval() if path else None
            self.actor_hashes[phase] = hashlib.sha256(path.read_bytes()).hexdigest() if path else None
        self.training = None
        selected = getattr(options, "m4_train_chain", None)
        if selected:
            from m4_chain_train import ChainTraining

            checkpoints = {"pick": options.m4_pick_checkpoint, "place": options.m4_place_checkpoint}
            skills = ("pick", "place") if selected == "both" else (selected,)
            self.training = ChainTraining(
                skills, checkpoints, self.device, options.m4_training_seed,
                adapt_place_heatmap=options.m4_adapt_place_heatmap,
            )
        pose = getattr(options, "m4_survey_pose", None)
        views = [
            view for view in overview_catalog(scene_path, overview_path)
            if view["light"] == light and view["passed"] and view["visible_slots"] == 200
            and (pose is None or view["pose"] == pose)
        ]
        self.overviews = [np.asarray(view["q"]) for view in views]
        if not views:
            raise ValueError(f"No measured overview sees all 200 slots under {light} light for {scene_path}")
        view = views[0]
        self.overview_record = {"light": light, "scene": str(scene_path.resolve()), "pose": view["pose"],
                                "visible_slots": view["visible_slots"], "marker_rms_px": view["marker_rms_px"],
                                "q_rad": view["q"]}
        if overview_path is not None:
            self.overview_record.update(catalog=str(overview_path.resolve()),
                                        catalog_sha256=hashlib.sha256(overview_path.read_bytes()).hexdigest())
        # Keep the tiled product active across scanner acquisition so the
        # resumed wrist does not lose its CUDA color buffer in Isaac Sim 5.1.
        self.wrist = WristTiles([stage_path(WRIST)], render_scale)

    def tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def register(self):
        q = self.arm.get_joint_positions(joint_indices=self.axes)
        flange = flange_fk(self.model, q)[0].cpu().numpy()
        rgb = self.wrist.get(self.world)[0].cpu().numpy()
        if self.capture:
            np.savez(self.capture / "survey.npz", rgb=rgb, q_rad=q[0].cpu().numpy(),
                     physics_step=self.world.current_time_step_index)
        registration, rms = register_center(self.vision, rgb[:, :, ::-1].copy(), flange)
        if rms > 1.0:
            raise MotionError(f"M4 center marker reprojection RMS {rms:.3f} px exceeds 1 px.")
        self.rack = self.tensor(registration)[None]
        return {"reprojection_rms_px": rms, "joint_positions_rad": q[0].cpu().tolist()}

    def begin(self, skill, address, previous, decision_measure=None):
        self.skill = skill
        self.trains_skill = self.training is not None and self.training.active(skill)
        self.decision_measure = decision_measure
        self.previous = self.tensor(previous)[None]
        self.tick = 0
        self.residual.reset(self.ids)
        rack, _, _, slot = address
        self.order = f"{rack}/{slot}"
        point = slot_center(self.vision.rack, "Rack_" + rack, slot)
        if skill == "pick":
            point[2] += self.vision.rack["tube_top_m"]
        teach = (339.0, 336.0) if skill == "pick" else (338.0, 317.0)
        self.encoder.set_orders(self.ids, self.rack, self.tensor(point)[None], self.tensor(teach)[None], self.bias)

    def close(self):
        self.wrist.close()

    @torch.no_grad()
    def command(self, q_nominal, width, *, refine, adjust_jaw, check):
        nominal = np.r_[q_nominal, width]
        decision = refine and self.tick % CONTROL_TICKS_PER_ACTION == 0
        self.tick += 1
        action = None
        if decision:
            q = self.arm.get_joint_positions(joint_indices=self.axes)
            dq = self.arm.get_joint_velocities(joint_indices=self.axes)
            slides = self.arm.get_joint_positions(joint_indices=self.jaws)
            flange = flange_fk(self.model, q)
            goal = flange_fk(self.model, self.previous)
            lag = goal[:, :2, 3] - flange[:, :2, 3]
            aperture = slides[:, 0] - slides[:, 1] + self.model.closed_gap
            rgb = self.wrist.get(self.world)
            observation = self.encoder.observe(rgb, flange, q, dq, self.previous, lag, aperture)
            if self.capture:
                step = self.world.current_time_step_index
                np.savez(self.capture / f"frame_{step:09d}.npz", physics_step=step, phase=self.skill,
                         address=self.order, bias_m=self.bias[0].cpu().numpy(), rgb=rgb[0].cpu().numpy(),
                         q_rad=q[0].cpu().numpy(), dq_rad_s=dq[0].cpu().numpy(),
                         previous_target_rad=self.previous[0].cpu().numpy(), aperture_m=aperture[0].item(),
                         nominal_rad_m=nominal, jaw_bounds_m=self.jaw_bounds, adjust_jaw=adjust_jaw)
            visible = bool(self.encoder.visible[0])
            actor = self.actors[self.skill]
            zero = self.residual.offset.new_zeros((1, 5))
            if self.trains_skill:
                features, potential = self.decision_measure(q_nominal)
                requested = self.training.decide(self.skill, observation, features, potential)
            else:
                requested = actor(*observation) if actor is not None and visible else zero
            if requested.shape != (1, 5) or not (requested.abs() <= 1.0).all():
                raise RuntimeError(f"Invalid M4 action at step {self.world.current_time_step_index}.")
            action = requested if visible else zero
            self.residual.offset.lerp_(action * self.residual.scale, FILTER_ALPHA)

        guard_result = None
        if self.actors[self.skill] is None and not self.trains_skill:
            candidate, width = q_nominal, float(width)
        else:
            jaw_adjustment = torch.full_like(self.ids, adjust_jaw, dtype=torch.bool)
            q_target, width_target = self.residual.targets(self.tensor(nominal)[None], before_close=jaw_adjustment)
            candidate = q_target[0].cpu().numpy()
            width = float(width_target[0].clamp(*self.jaw_bounds))
            if guard_result := check(candidate, width):
                candidate, width = q_nominal, float(nominal[-1])
        self.previous = self.tensor(candidate)[None]
        if decision:
            with self.trace.open("a") as stream:
                stream.write(json.dumps({
                    "phase": self.skill, "physics_step": self.world.current_time_step_index,
                    "visible": visible, "requested_action": requested[0].cpu().tolist(),
                    "gated_action": action[0].cpu().tolist(),
                    "filtered_offset_m_rad": self.residual.offset[0].cpu().tolist(),
                    "q_nominal_rad": nominal[:6].tolist(), "q_sent_rad": candidate.tolist(),
                    "jaw_sent_m": width, "guard_rejection": guard_result,
                }, allow_nan=False) + "\n")
        return candidate, width
