"""Reconstruct M4 wrist observations and policy residuals on CPU without the simulator."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from m2_observation import flange_fk
from m4_observation import ActorObservation
from m4_residual import PickupResidual
from perception.center_marker import register_center
from perception.vision import WristVision, slot_center


def _vector(value, count, name):
    if value.shape != (count,) or not np.isfinite(value).all():
        raise ValueError(f"Expected {count} finite values for {name}")
    return torch.as_tensor(value, dtype=torch.float32)[None]


def _rgb(image, resolution):
    width, height = resolution
    if image.shape != (height, width, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a calibrated uint8 RGB wrist frame")
    return image


class WristReplay:
    """Read synchronized public inputs. No scene state, critic, motion planning or hardware I/O."""

    def __init__(self, package):
        manifest = json.loads((package / "manifest.json").read_bytes())
        files = manifest["review_file_sha256" if manifest["status"] == "development_review_only" else "frozen_file_sha256"]
        for name, expected in files.items():
            if hashlib.sha256((package / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Package file changed: {name}")
        calibration = json.loads((package / "calibration.json").read_bytes())
        self.control = json.loads((package / "control.json").read_bytes())
        kinematics = calibration["kinematics"]
        self.model = SimpleNamespace(**(kinematics | {"arm": [SimpleNamespace(**j) for j in kinematics["arm"]]}),
                                     limits=calibration["joint_limits_rad"])
        self.vision = WristVision(calibration)
        self.rms_limit = calibration["registration"]["max_reprojection_rms_px"]
        self.encoder = ActorObservation(self.vision.K, self.vision.flange_from_camera, 1, "cpu")
        self.ids = torch.zeros(1, dtype=torch.long)
        self.residual = PickupResidual(self.model, "cpu", 1)
        if self.residual.scale.tolist() != self.control["action"]["limits"]:
            raise ValueError("Recorded action limits differ from the packaged controller")
        self.actors = {s: torch.jit.load(package / f"{s}_actor.pt", map_location="cpu").eval()
                       for s in ("pick", "place")}
        self.candidate = manifest["candidate"]

    def register(self, frame):
        flange = flange_fk(self.model, _vector(frame["q_rad"], 6, "q_rad"))[0].numpy()
        rgb = _rgb(frame["rgb"], self.vision.resolution)
        rack, rms = register_center(self.vision, rgb[:, :, ::-1].copy(), flange)
        if not np.isfinite(rms) or rms > self.rms_limit:
            raise ValueError(f"Center registration RMS {rms} px exceeds the calibrated limit")
        self.rack = torch.tensor(rack, dtype=torch.float32)[None]
        self.phase = None
        self.with_commands = None
        self.last_step = int(frame["physics_step"])
        return rms

    def _preview(self, frame):
        """Apply the live kinematic limits. The station's collision supervisor runs after this step."""
        nominal = _vector(frame["nominal_rad_m"], 7, "nominal_rad_m")
        limits = self.residual.limits
        if not ((nominal[0, :6] >= limits[:, 0]) & (nominal[0, :6] <= limits[:, 1])).all():
            raise ValueError("Nominal motion exceeds the calibrated joint limits")
        lower, upper = _vector(frame["jaw_bounds_m"], 2, "jaw_bounds_m")[0]
        adjust = frame["adjust_jaw"]
        if not 0 <= lower <= nominal[0, 6] <= upper or adjust.shape != () or adjust.dtype != np.bool_:
            raise ValueError("Invalid nominal jaw command or adjustment phase")
        if self.phase != "pick" and adjust:
            raise ValueError("Jaw adjustment is only valid during pickup approach")
        q, jaw = self.residual.targets(nominal, before_close=torch.tensor([bool(adjust)]))
        return {"q_rad": q[0].tolist(), "jaw_m": jaw[0].clamp(lower, upper).item()}

    @torch.inference_mode()
    def step(self, frame):
        step = int(frame["physics_step"])
        skill, address = str(frame["phase"]), str(frame["address"])
        bias = _vector(frame["bias_m"], 2, "bias_m")
        if step <= self.last_step:
            raise ValueError("Observation ticks must increase")
        fields = {"nominal_rad_m", "jaw_bounds_m", "adjust_jaw"}
        present = fields.intersection(frame.keys())
        if (present and present != fields) or (self.with_commands is not None and bool(present) != self.with_commands):
            raise ValueError("The same nominal command fields are required on every decision")
        self.with_commands = bool(present)
        if skill != self.phase:
            if (self.phase, skill) not in ((None, "pick"), ("pick", "place")):
                raise ValueError("A new capture must begin with pickup and progress to placement")
            rack, slot = address.split("/")
            if rack not in ("A", "B"):
                raise ValueError(f"Unknown rack {rack}")
            target = slot_center(self.vision.rack, "Rack_" + rack, slot)
            if skill == "pick":
                target[2] += self.vision.rack["tube_top_m"]
            teach = self.control["inputs"]["images"]["teach_pixel_uv"][skill]
            self.encoder.set_orders(self.ids, self.rack, torch.tensor(target, dtype=torch.float32)[None],
                                    torch.tensor([teach], dtype=torch.float32), bias)
            self.residual.reset(self.ids)
            self.phase, self.address, self.bias = skill, address, bias
        else:
            ticks = self.control["simulation_physics_hz"] // self.control["actor_hz"]
            if step - self.last_step != ticks or address != self.address or not torch.equal(self.bias, bias):
                raise ValueError("Missing decision or changed order within a local motion")
        self.last_step = step
        q = _vector(frame["q_rad"], 6, "q_rad")
        dq = _vector(frame["dq_rad_s"], 6, "dq_rad_s")
        previous = _vector(frame["previous_target_rad"], 6, "previous_target_rad")
        aperture = _vector(frame["aperture_m"].reshape(1), 1, "aperture_m")
        flange = flange_fk(self.model, q)
        lag = flange_fk(self.model, previous)[:, :2, 3] - flange[:, :2, 3]
        rgb = torch.from_numpy(_rgb(frame["rgb"], self.vision.resolution))[None]
        observation = self.encoder.observe(rgb, flange, q, dq, previous, lag, aperture)
        visible = self.encoder.visible[0].item()
        action = self.actors[skill](*observation) if visible else torch.zeros(1, 5)
        if action.shape != (1, 5) or not (action.abs() <= 1.0).all():
            raise ValueError(f"Invalid M4 action at step {step}")
        self.residual.offset.lerp_(action * self.residual.scale, self.control["action"]["filter_alpha"])
        output = {"physics_step": step, "phase": skill, "address": address, "visible": visible,
                  "gated_action": action[0].tolist(), "filtered_offset_m_rad": self.residual.offset[0].tolist()}
        if self.with_commands:
            output["before_collision_check"] = self._preview(frame)
        return output


def replay(package, capture):
    policy = WristReplay(package)
    with np.load(capture / "survey.npz") as survey:
        rms = policy.register(survey)
    actions = []
    for path in sorted(capture.glob("frame_*.npz")):
        with np.load(path) as frame:
            actions.append(policy.step(frame))
    if not actions:
        raise ValueError("No wrist decisions in capture")
    return {"scope": "offline observation replay", "candidate": policy.candidate,
            "reprojection_rms_px": rms, "actions": actions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = replay(Path(__file__).resolve().parent, args.capture)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
