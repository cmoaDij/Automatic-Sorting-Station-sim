"""Collect local on-policy decisions inside one uninterrupted scanner sort."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from m4_ppo import PolicyInput, PPOBatch, PPOTrainer, Rollout, squashed_log_prob
from torch import Tensor

PRIVILEGED_DIM = 12


def clearance_training_profile(args, options):
    """Recover a stock-specific release displacement from one verified open trial."""
    from m2_layout import ROOT
    from m4_campaign import file_sha256, read_results, read_schedule, scheduled_case
    from m4_stock_grid import is_stock_case, verify_results
    from motion import pose
    from pxr import Usd

    plan, receipt = options.m4_place_clearance_from
    schedule = read_schedule(plan)
    if schedule["split"] != "development" or schedule["kind"] != "evaluation":
        raise ValueError("Placement training requires a development stock qualification")
    [outcome], _ = read_results([receipt], schedule)
    case = scheduled_case(schedule, outcome["case_id"])
    if not is_stock_case(case) or not outcome["success"]:
        raise ValueError("The training fixture needs a verified placement with the selected stock")
    binding = case["qualification"]
    if (args.scene.resolve() != Path(binding["scene"]) or args.grip_routes.resolve() != Path(binding["route"])
            or case["source"] != f"{args.contact_rack}/{args.contact_slot}"
            or case["destination"] != options.destination or options.m4_placement_stock != binding["mode"]
            or options.m4_side_light != case["light"] or file_sha256(options.m4_pick_actor) != case["actor_sha256"]["pick"]
            or (args.overview_catalog and args.overview_catalog.resolve() != Path(binding["survey"]))
            or any(options.m4_heatmap_bias_mm) or options.scan_offset is not None or options.scan_frames != 24
            or args.max_velocity_iterations is not None or args.hold_seconds != 0.5 or args.render_scale != 1 or args.envs != 1):
        raise ValueError("The clearance training launch differs from the verified continuous placement setup")
    verify_results(schedule, [receipt], [outcome], file_sha256(plan))
    report = json.loads((receipt.parent / "report.json").read_bytes())
    stage = Usd.Stage.Open(report["scene"])
    rotation = pose(stage, f"{ROOT}/Box_{case['destination'][0]}")[:3, :3]
    phases = {p["phase"]: p for p in report["phases"]}

    def relative(name):
        sample = phases[name]["sample"]
        return np.asarray(sample["tube_world_xyz_m"]) - sample["destination_box_world_xyz_m"]

    # Only translations were measured at both archived phases. Resolve the
    # difference in the authored box frame and keep it private to the reward.
    drift = rotation.T @ (relative("withdrawn") - relative("release"))
    args.overview_catalog = Path(binding["survey"])
    options.m4_survey_pose = binding["pose"]
    return {"development_receipt_sha256": file_sha256(receipt), "development_schedule_sha256": file_sha256(plan),
            "route_sha256": binding["route_sha256"], "observed_release_drift_box_xy_m": drift[:2].tolist()}


def clearance_potential(foot, axis, lower, upper, radius, drift):
    """Score the smaller wall clearance before opening and after the observed shift."""
    slope = axis[:2] / axis[2]
    mouth = foot[:2] - foot[2] * slope
    extent = radius * np.sqrt(1 + slope * slope)
    low = np.minimum(foot[:2], mouth) + np.minimum(drift, 0) - extent
    high = np.maximum(foot[:2], mouth) + np.maximum(drift, 0) + extent
    margin = np.minimum(low - lower, upper - high).min()
    centered = ((upper - lower) / 2).min() - radius
    return np.tanh(margin / centered)


class Decision(NamedTuple):
    batch: PPOBatch
    latent: Tensor
    log_prob: Tensor
    value: Tensor
    potential: Tensor


class ChainTraining:
    def __init__(self, skills, checkpoints, device, seed, *, adapt_place_heatmap=False):
        self.trainers = {}
        self.records = {}
        self.place_y_only = False
        for index, skill in enumerate(skills):
            checkpoint = checkpoints[skill]
            trainer = (PPOTrainer.load(checkpoint, device) if checkpoint else
                       PPOTrainer(PRIVILEGED_DIM, device, seed=seed + index))
            if trainer.privileged_dim != PRIVILEGED_DIM:
                raise ValueError(f"The {skill} checkpoint has an incompatible continuous-sort critic.")
            if skill == "place" and adapt_place_heatmap:
                trainer.enable_heatmap_readout_only()
            self.trainers[skill] = trainer
            self.records[skill] = []

    def adapt_placement_y(self):
        """Train the flange Y output without moving the learned switch readout."""
        trainer = self.trainers["place"]
        trainer.actor.requires_grad_(False)
        trainer.policy.log_std.requires_grad_(False)
        for parameter in trainer.actor.head[-1].parameters():
            parameter.requires_grad_(True)
            mask = torch.zeros_like(parameter)
            mask[1] = 1
            parameter.register_hook(lambda grad, mask=mask: grad * mask)
            # The checkpoint has Adam momentum in other rows. A zero gradient
            # alone would still let those rows move on every optimizer step.
            state = trainer.optimizer.state[parameter]
            if state:
                state["exp_avg"].mul_(mask)
        self.place_y_only = True

    def active(self, skill):
        return skill in self.trainers

    @torch.no_grad()
    def decide(self, skill, observation, features, potential, *, exploration=None):
        trainer = self.trainers[skill]
        mean, log_std = trainer.policy.distribution(observation)
        latent = trainer.sample(mean, log_std) if exploration is None else mean + exploration * log_std.exp()
        batch = PPOBatch(PolicyInput(observation.images.half(), observation.history, observation.pixel_error), features)
        value = trainer.policy.value(batch)
        log_prob = squashed_log_prob(latent, mean, log_std)
        if not torch.isfinite(torch.stack((log_prob, value, potential))).all():
            raise RuntimeError(f"Nonfinite M4 {skill} value, potential or log probability in continuous sorting.")
        self.records[skill].append(Decision(batch, latent, log_prob, value, potential))
        return latent.tanh()

    def has_decisions(self):
        return any(self.records.values())

    def finish(self, placed, output):
        result = {}
        for skill, records in self.records.items():
            if not records:
                result[skill] = {"decisions": 0}
                continue
            trainer = self.trainers[skill]
            rollout = episode(records, placed)
            trainer.transitions += len(records)
            metrics = trainer.update(rollout)
            checkpoint = f"m4_{skill}_checkpoint.pt"
            candidate = f"m4_{skill}_candidate.pt"
            trainer.save(output / checkpoint)
            trainer.export_actor(output / candidate)
            y_only = skill == "place" and self.place_y_only
            result[skill] = {"decisions": len(records), "checkpoint": checkpoint,
                             "candidate_actor": candidate, "optimization": metrics,
                             "heatmap_readout_only": trainer.actor.heatmap_readout is not None and not y_only}
            if y_only:
                result[skill]["updated_actor_output"] = "flange_y"
        return result


def episode(records, placed):
    """Use successive observations within a skill, ending at the verified sort result."""
    observation = PolicyInput(*(torch.stack(items) for items in zip(*(row.batch.observation for row in records), strict=True)))
    privileged = torch.stack([row.batch.privileged for row in records])
    latent = torch.stack([row.latent for row in records])
    log_prob = torch.stack([row.log_prob for row in records])
    values = torch.stack([row.value for row in records])
    potentials = torch.stack([row.potential for row in records])
    terminal = torch.zeros_like(values, dtype=torch.bool)
    terminal[-1] = True
    next_value = torch.cat((values[1:], torch.zeros_like(values[-1:])))
    reward = torch.zeros_like(values)
    reward[:-1] = potentials[1:] - potentials[:-1]
    reward[-1] = 1.0 if placed else -1.0
    return Rollout(PPOBatch(observation, privileged), latent, log_prob, reward, values, next_value,
                   terminal, torch.zeros_like(terminal))
