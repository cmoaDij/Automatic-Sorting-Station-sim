"""Isaac Sim camera adapter and recorder for the vision-and-torque residual."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from box_vision import BoxVision
from ppo_residual import PPOResidualPolicy
from side_d455 import OpticalCamera
from station_geometry import apply
from vision_torque_residual import (
    ACTION_MM,
    MAX_AGE_S,
    ClosureCommand,
    FeatureTracker,
    SensorSample,
    VisionTorquePolicy,
    visible_box_pose,
    visual_signal,
)


class IsaacVisionTorque:
    def __init__(self, output, report, profile, wrist_visions, side_calibration, *, policy=None, record=False,
                 markerless=None, record_transitions=False, exploration_seed=None, ppo_seed=None,
                 dqn_seed=None, dqn_epsilon=None, continue_on_slip=False):
        self.markerless = markerless
        self.continue_on_slip = continue_on_slip
        if markerless is None:
            side_camera = OpticalCamera(np.asarray(side_calibration["intrinsics_px"]), np.eye(4))
            side_vision = BoxVision.from_profile(side_camera, profile, horizontal_m=.004, vertical_m=.003, rotation_deg=3.)
            self.vision = (*wrist_visions, side_vision)
        self.features = FeatureTracker(continue_on_slip=continue_on_slip)
        self.command = ClosureCommand()
        self.policy = None
        if policy is not None:
            content = Path(policy).read_bytes()
            checkpoint = json.loads(content)
            digest = sha256(content).hexdigest()
            self.policy = (PPOResidualPolicy(checkpoint, digest) if checkpoint.get("algorithm") == "PPO"
                           else VisionTorquePolicy.from_document(checkpoint))
        if ppo_seed is not None and (not isinstance(self.policy, PPOResidualPolicy) or not record_transitions):
            raise ValueError("PPO sampling requires its frozen checkpoint and the native transition recorder.")
        self.ppo_rng = np.random.default_rng(ppo_seed) if ppo_seed is not None else None
        dqn_sampling = dqn_seed is not None or dqn_epsilon is not None
        if dqn_sampling and (not isinstance(self.policy, VisionTorquePolicy) or not record_transitions
                             or dqn_seed is None or dqn_seed < 0 or dqn_epsilon is None or not 0. <= dqn_epsilon <= 1.
                             or exploration_seed is not None or ppo_seed is not None):
            raise ValueError("DQN exploration needs a frozen Q policy, native recorder, seed and epsilon in [0, 1].")
        self.dqn_rng = np.random.default_rng(dqn_seed) if dqn_seed is not None else None
        self.dqn_epsilon = 0. if dqn_epsilon is None else dqn_epsilon
        self.explore = None
        self.rng = np.random.default_rng(exploration_seed) if exploration_seed is not None else None
        self.record_frames = record
        self.record_transitions = record_transitions
        self.directory = Path(output) / "vision_torque" if record or record_transitions else None
        if self.directory is not None:
            self.directory.mkdir()
        self.report = report["vision_torque_residual"] = {
            "policy": None if policy is None else str(policy),
            "action": "additional opposed infeed per arm, in meters",
            "joint_torque_source": "six measured rotational joint efforts per arm",
            "visual_pose_source": "surface geometry" if markerless is not None else "printed markers",
            "samples": 0, "view_detections": [0, 0, 0], "update_count": 0, "max_offset_mm": 0.,
        }
        if self.record_transitions:
            self.report["dataset_schema"] = 2
            self.report["executed_actions"] = 0
            self.report["continue_on_slip"] = continue_on_slip
        if exploration_seed is not None:
            self.report["exploration_seed"] = exploration_seed
        if self.policy is not None:
            self.report["training_visual_pose_source"] = self.policy.visual_pose_source
            self.report["visual_pose_source_matches_training"] = (
                self.report["visual_pose_source"] == self.policy.visual_pose_source)
        if isinstance(self.policy, PPOResidualPolicy):
            if self.report["visual_pose_source"] != self.policy.visual_pose_source:
                raise ValueError("The PPO checkpoint requires the matching visual pose estimator.")
            self.report["ppo"] = {"policy_sha256": self.policy.digest, "sampling_seed": ppo_seed}
        if isinstance(self.policy, VisionTorquePolicy):
            if dqn_seed is not None and not self.report["visual_pose_source_matches_training"]:
                raise ValueError("Online DQN requires the offline checkpoint's visual pose estimator.")
            self.report["dqn"] = {"policy_sha256": digest, "sampling_seed": dqn_seed, "epsilon": self.dqn_epsilon}
        self.reset()

    def reset(self):
        self.features.reset()
        self.command.mm = 0.
        self.time = None
        self.box = None
        self.truth_reference = None
        self.saved_frame_at = None
        self.executed_at = None
        self.explore_until = -np.inf
        self.explore_mm = 0.

    def observe(self, box, frames, points, torques, now, phase, *, anchor, active, witness=None, body_seed=None):
        if self.box != box:
            self.reset()
            self.box = box
        if self.time is not None and now <= self.time:
            return
        started = perf_counter_ns()
        if self.markerless is None:
            center = np.mean(points, axis=0)
            poses = tuple(visible_box_pose(vision, box, frame, closed_lid=i == 2, center_world=center)
                          for i, (vision, frame) in enumerate(zip(self.vision, frames, strict=True)))
        else:
            poses = tuple(self.markerless.estimate_body(box, (frame,), seed=body_seed) if frame is not None else None
                          for frame in frames)
        after_vision = perf_counter_ns()
        view_times = tuple(None if frame is None else frame.captured_at for frame in frames)
        sample = SensorSample(now, view_times, poses, points, torques, now)
        if anchor and self.features.fresh(sample):
            self.features.anchor(sample)
            self.truth_reference = None if witness is None else apply(np.linalg.inv(witness), points)
        state = self.features.features(sample, self.command.mm)
        requested_mm = 0.
        self.log_probability = None
        dt = .05 if self.time is None else now - self.time
        if active and state is not None:
            if isinstance(self.policy, PPOResidualPolicy):
                if self.continue_on_slip or 0. < dt <= MAX_AGE_S:
                    choice, self.log_probability = self.policy.decide(state, self.ppo_rng, continue_on_slip=self.continue_on_slip)
                    requested_mm = ACTION_MM[choice]
            elif self.policy is not None:
                if self.continue_on_slip or 0. < dt <= MAX_AGE_S:
                    requested_mm = self.policy.action_mm(state, rng=self.dqn_rng, epsilon=self.dqn_epsilon,
                                                         continue_on_slip=self.continue_on_slip)
            elif self.rng is not None:
                signal = visual_signal(state)
                if self.continue_on_slip or (signal is not None and abs(signal[0]) < 2.):
                    if now >= self.explore_until:
                        self.explore_mm = float(self.rng.choice(ACTION_MM))
                        self.explore_until = now + .25
                    requested_mm = self.explore_mm
            elif self.explore is not None:
                requested_mm = self.explore(state, now)
        after_inference = perf_counter_ns()
        if active and self.continue_on_slip:
            self.command.mm = requested_mm
        elif active:
            self.command.step(requested_mm, dt)
        else:
            self.command.mm = 0.
        self.time = now
        self.requested_mm = requested_mm
        self.active = active
        self.report["samples"] += 1
        for i, pose in enumerate(poses):
            self.report["view_detections"][i] += int(pose is not None)
        self.report["update_count"] += int(self.command.mm > 0.)
        self.report["max_offset_mm"] = max(self.report["max_offset_mm"], self.command.mm)
        if self.directory is None:
            return
        true_down = None
        if witness is not None and self.truth_reference is not None and np.isfinite(points).all():
            true_down = 1000. * float(np.mean((points - apply(witness, self.truth_reference))[:, 2]))
        filename = None
        if self.record_frames and (self.saved_frame_at is None or now - self.saved_frame_at >= .65):
            self.saved_frame_at = now
            filename = f"{self.report['samples']:05d}.npz"
            arrays = {}
            for i, frame in enumerate(frames):
                if frame is not None:
                    arrays[f"{i}_bgr"] = frame.bgr
                    arrays[f"{i}_depth_m"] = frame.depth_m
                    arrays[f"{i}_world_from_flange"] = frame.world_from_flange
            stamps = [np.nan if stamp is None else stamp for stamp in view_times]
            np.savez_compressed(self.directory / filename, **arrays, timestamps=stamps)
        row = {
            "t_s": now, "box": box, "phase": phase, "active": active, "anchor": anchor,
            "state": None if state is None else state.tolist(),
            "observed_poses": [None if value is None else value.tolist() for value in poses],
            "joint_torques_nm": torques.tolist() if np.isfinite(torques).all() else None,
            "world_contacts_m": points.tolist() if np.isfinite(points).all() else None,
            "requested_mm": requested_mm, "applied_mm": self.command.mm, "frames_file": filename,
            "vision_ms": (after_vision - started) / 1e6, "policy_ms": (after_inference - after_vision) / 1e6,
        }
        if not self.record_transitions:
            row["true_down_mm_reward_only"] = true_down
        with (self.directory / "samples.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def record_action(self, now, offset_m):
        if (not self.record_transitions or self.time is None or not self.active or self.executed_at == self.time
                or not 0. <= now - self.time <= MAX_AGE_S):
            return
        command = {"observation_t_s": self.time, "command_t_s": now,
                   "requested_mm": self.requested_mm, "offset_mm": 1000. * offset_m}
        if "ppo" in self.report:
            command["ppo_log_probability"] = self.log_probability
        with (self.directory / "executed_actions.jsonl").open("a") as stream:
            stream.write(json.dumps(command, allow_nan=False) + "\n")
        self.executed_at = self.time
        self.report["executed_actions"] += 1

    def finish(self, status, phase, now, *, reason=None):
        if not self.record_transitions or "outcome" in self.report:
            return
        result = {"schema": 2, "box": "GreenBox", "status": status, "phase": phase,
                  "simulation_s": now, "reason": reason, "samples": self.report["samples"],
                  "executed_actions": self.report["executed_actions"],
                  "visual_pose_source": self.report["visual_pose_source"]}
        if self.continue_on_slip:
            result["continue_on_slip"] = True
        if "ppo" in self.report:
            result["ppo"] = self.report["ppo"]
        if "dqn" in self.report:
            result["dqn"] = self.report["dqn"]
        target = self.directory / "outcome.json"
        pending = target.with_suffix(".pending")
        pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        pending.replace(target)
        self.report["outcome"] = result

    def offset_m(self, now):
        return (self.command.mm / 1000.
                if self.time is not None and 0. <= now - self.time <= MAX_AGE_S else 0.)


def save_side_view(output, frame):
    if not cv2.imwrite(str(Path(output) / "side_d455.png"), frame.bgr):
        raise RuntimeError("The D455 overview image could not be saved.")
