"""Choose a checked midpoint pickup bridge from the visual actor's lateral action."""

import hashlib
from pathlib import Path
from typing import NamedTuple

import torch
from m4_curriculum import digest
from m4_observation import ActorObservation
from m4_ppo import PolicyInput
from perception.vision import slot_center

MAX_BRIDGE_TRANSLATION_STEP_M = 0.002
MAX_BRIDGE_JOINT_STEP_RAD = 0.35
MAX_BRIDGE_JACOBIAN_CONDITION = 30.0


def choose_bridge(action, measured_flange, plan):
    """Use a uniquely forward action along one of the two checked lateral directions."""
    if action.shape != (5,) or measured_flange.shape != (4, 4):
        raise ValueError(
            "Expected one five-component action and its measured flange transform"
        )
    if not torch.isfinite(measured_flange).all() or not (action.abs() <= 1.0).all():
        raise ValueError(
            "Bridge selection requires finite feedback and bounded actions"
        )

    addresses = plan["pair"]
    directions = action.new_tensor(
        [plan["branches"][address]["direction_world_xy"] for address in addresses]
    )
    world_delta = measured_flange[:2, :3] @ action[:3]
    scores = (directions @ world_delta).tolist()
    left, right = scores
    if left > max(right, 0.0):
        return addresses[0]
    if right > max(left, 0.0):
        return addresses[1]
    return None


def tensor_sha256(*values):
    """Fingerprint sampled tensor values together with their layouts."""
    sha = hashlib.sha256()
    for value in values:
        value = value.detach().cpu().contiguous().numpy()
        sha.update(digest([value.shape, str(value.dtype)]).encode())
        sha.update(value.tobytes())
    return sha.hexdigest()


class PairObservation(NamedTuple):
    inputs: PolicyInput
    flange: torch.Tensor
    initial_state_sha256: str
    approach_sha256: str
    initial_public_without_heatmap_sha256: str
    initial_heatmap_sha256: tuple[str, str]


class MidpointSwitch:
    """Acquire one live wrist frame and change only the requested heatmap channel."""

    def __init__(self, sensor, plan):
        self.sensor = sensor
        self.plan = plan
        scene = Path(sensor.wrist.station.scene)
        if plan["status"] != "geometric_midpoint_paths_verified" or (
            hashlib.sha256(scene.read_bytes()).hexdigest() != plan["scene_sha256"]
        ):
            raise ValueError(
                "The pickup switch requires a midpoint plan checked on this scene"
            )
        if len(set(plan["pair"])) != 2 or set(plan["pair"]) != plan["branches"].keys():
            raise ValueError(
                "The checked midpoint must branch to exactly two addressed slots"
            )
        for address, bridge in plan["branches"].items():
            if (
                bridge["joints_rad"][0] != plan["midpoint"]["joints_rad"]
                or not 0
                < bridge["max_translation_step_m"]
                <= MAX_BRIDGE_TRANSLATION_STEP_M
                or not 0 < bridge["max_joint_step_rad"] <= MAX_BRIDGE_JOINT_STEP_RAD
                or not 0
                < bridge["max_jacobian_condition"]
                <= MAX_BRIDGE_JACOBIAN_CONDITION
            ):
                raise ValueError(
                    f"The bridge for {address} exceeds its checked midpoint envelope"
                )

        self.encoder = ActorObservation(
            sensor.vision.K,
            sensor.vision.flange_from_camera,
            2,
            sensor.wrist.station.device,
        )
        self.pending = None

    @torch.no_grad()
    def capture(
        self, q, dq, q_target, lag_xy, aperture, *, physical_start, approach_joints_rad
    ):
        """Capture at the settled common pose. The caller supplies its live physical state and approach trace."""
        self.pending = None
        if q.shape != (1, 6) or not bool(self.sensor.wrist.survey_valid[0]):
            raise ValueError("The midpoint switch needs one registered live wrist")
        midpoint = self.plan["midpoint"]
        expected_q = q.new_tensor(midpoint["joints_rad"])
        if not torch.equal(q_target[0], expected_q) or not torch.equal(
            q.new_tensor(approach_joints_rad[-1]), expected_q
        ):
            raise ValueError("The common approach must command the checked midpoint")
        rgb, flange = self.sensor.wrist.frame()
        flange = flange[0]
        translation_error = (
            flange[:3, 3] - flange.new_tensor(midpoint["world_from_flange"])[:3, 3]
        )
        if not (
            (q[0] - expected_q).abs().max() <= MAX_BRIDGE_JOINT_STEP_RAD
            and translation_error.norm() <= MAX_BRIDGE_TRANSLATION_STEP_M
        ):
            raise ValueError(
                "Measured wrist is outside the checked midpoint start envelope"
            )

        geometry = self.sensor.vision.rack
        points = []
        for address in self.plan["pair"]:
            rack, slot = address.split("/")
            point = slot_center(geometry, "Rack_" + rack, slot)
            point[2] += geometry["tube_top_m"]
            points.append(point.tolist())
        ids = torch.arange(2, device=q.device)
        self.encoder.set_orders(
            ids,
            self.sensor.survey_rack[:1].expand(2, -1, -1),
            q.new_tensor(points),
            q.new_tensor([[339.0, 336.0]]).expand(2, -1),
            q.new_zeros((2, 2)),
        )
        stacked = self.encoder.observe(
            rgb.expand(2, -1, -1, -1),
            flange[None].expand(2, -1, -1),
            q.expand(2, -1),
            dq.expand(2, -1),
            q_target.expand(2, -1),
            lag_xy.expand(2, -1),
            aperture.reshape(1).expand(2),
        )
        if not self.encoder.visible.all():
            raise ValueError(
                "Both target heatmaps must be visible from the common midpoint"
            )

        # Fix the auxiliary pixel offset at the common projection. This test varies only
        # the two heatmap channels and leaves the remaining actor input byte-identical.
        pixel_error = stacked.pixel_error.mean(dim=0, keepdim=True).expand(2, -1)
        inputs = PolicyInput(stacked.images, stacked.history, pixel_error)
        public = [
            tensor_sha256(
                inputs.images[lane, [0, 1, 2, 4, 5, 6]],
                inputs.history[lane],
                pixel_error[lane],
            )
            for lane in range(2)
        ]
        heatmaps = tuple(
            tensor_sha256(inputs.images[lane, [3, 7]]) for lane in range(2)
        )
        if public[0] != public[1] or heatmaps[0] == heatmaps[1]:
            raise RuntimeError(
                "The switch sample must differ only in the target heatmaps"
            )
        self.pending = PairObservation(
            inputs,
            flange,
            digest([physical_start, tensor_sha256(q, dq, q_target, aperture)]),
            digest(approach_joints_rad),
            public[0],
            heatmaps,
        )
        return self.pending

    def use_common_observation(self, sample, common_inputs):
        """Score a live settled start on the other order's independently acquired frame."""
        if sample is not self.pending:
            raise ValueError("Capture the current physical midpoint before sharing the common frame")
        common = PolicyInput(*(value.to(sample.flange.device) for value in common_inputs))
        if (not torch.equal(common.images[:, [3, 7]], sample.inputs.images[:, [3, 7]])
                or not torch.equal(common.history, sample.inputs.history)
                or not torch.equal(common.pixel_error, sample.inputs.pixel_error)):
            raise ValueError("The common frame changed the measured heatmaps or encoder feedback")
        public = tensor_sha256(common.images[0, [0, 1, 2, 4, 5, 6]], common.history[0], common.pixel_error[0])
        if public != tensor_sha256(common.images[1, [0, 1, 2, 4, 5, 6]], common.history[1], common.pixel_error[1]):
            raise ValueError("The two orders in the common frame differ outside the target heatmaps")
        self.pending = sample._replace(inputs=common, initial_public_without_heatmap_sha256=public)
        return self.pending

    @torch.no_grad()
    def run(self, actor, requested_address, sample, execute_bridge):
        """Evaluate one side and hand the selected checked trajectory to the live controller."""
        if sample is not self.pending or sample is None:
            raise ValueError(
                "Capture a fresh physical midpoint for each executed switch case"
            )
        self.pending = None
        lane = self.plan["pair"].index(requested_address)
        action = actor(*(value[lane : lane + 1] for value in sample.inputs))
        if action.shape != (1, 5):
            raise ValueError(
                "The midpoint actor must produce one five-component action"
            )
        branch = choose_bridge(action[0], sample.flange, self.plan)
        measured = (
            execute_bridge(branch, self.plan["branches"][branch])
            if branch is not None
            else {
                "selected_address": None,
                "success": False,
                "reason": "No forward lateral branch",
            }
        )
        selected = measured["selected_address"]
        if type(measured["success"]) is not bool:
            raise ValueError(
                "The live bridge and pickup must return a physical verdict"
            )
        success = measured["success"] and selected == branch == requested_address
        reason = (
            "Held vial differs from the ordered slot"
            if measured["success"] and not success
            else measured["reason"]
        )
        return {
            **measured,
            "success": success,
            "phase": "pickup",
            "reason": reason,
            "address": requested_address,
            "branch_address": branch,
            "action": action[0].tolist(),
            "initial_state_sha256": sample.initial_state_sha256,
            "approach_sha256": sample.approach_sha256,
            "initial_public_without_heatmap_sha256": sample.initial_public_without_heatmap_sha256,
            "initial_heatmap_sha256": sample.initial_heatmap_sha256[lane],
        }
