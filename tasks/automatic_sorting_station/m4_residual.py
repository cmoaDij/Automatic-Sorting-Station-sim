"""Shared flange-to-joint correction for the live policy and offline operator rehearsal."""

import numpy as np
import torch
from m2_observation import flange_fk

MAX_JACOBIAN_CONDITION = 30.0
MAX_JOINT_DELTA_RAD = 0.35
FILTER_ALPHA = 0.5


class PickupResidual:
    """Apply a filtered flange-frame correction within the local pickup envelope."""

    def __init__(self, model, device, count):
        self.model = model
        self.offset = torch.zeros((count, 5), device=device)
        self.limits = self.offset.new_tensor(model.limits)
        self.scale = self.offset.new_tensor([0.0005, 0.0005, 0.00025, np.deg2rad(0.5), 0.0001])

    def reset(self, ids):
        self.offset[ids] = 0.0

    def targets(self, nominal, *, before_close):
        flange, jacobian = flange_fk(self.model, nominal[:, :6], with_jacobian=True)
        rotate = flange[:, :3, :3]
        linear = (rotate @ self.offset[:, :3, None]).squeeze(-1)
        angular = rotate[:, :, 2] * self.offset[:, 3, None]
        delta = torch.linalg.solve(jacobian, torch.cat((linear, angular), dim=1))
        q = nominal[:, :6] + delta
        within_limits = ((q >= self.limits[:, 0]) & (q <= self.limits[:, 1])).all(1)
        conditioned = torch.linalg.cond(jacobian) <= MAX_JACOBIAN_CONDITION
        bounded = delta.abs().amax(1) <= MAX_JOINT_DELTA_RAD
        q = torch.where((within_limits & conditioned & bounded)[:, None], q, nominal[:, :6])
        # After the squeeze, hold the registered close command and force limit.
        jaw = nominal[:, 6] + torch.where(before_close, self.offset[:, 4], 0.0)
        return q, jaw
