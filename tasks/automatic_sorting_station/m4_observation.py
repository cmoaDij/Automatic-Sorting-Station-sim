"""M4 policy inputs from rendered wrist RGB, survey registration and encoder feedback."""

from typing import NamedTuple

import torch
from torch import Tensor

from m2_observation import TargetObservation


class PolicyInput(NamedTuple):
    images: Tensor  # [lane, 8, height, width], RGB and heatmap for two frames
    history: Tensor  # [lane, 4, 21], q, dq, q error, XY lag, aperture
    pixel_error: Tensor  # [lane, 2], target error normalized by crop size


class ActorObservation(TargetObservation):
    """The same projection and history encoder for simulation and deployment."""

    def __init__(
        self, intrinsics, flange_from_optical, count, device, side=160, sigma_px=10.0
    ):
        super().__init__(intrinsics, flange_from_optical, count, device, side, sigma_px)
        self.teach = torch.zeros((count, 2), device=device)
        self.feedback = torch.zeros((count, 4, 21), device=device)
        self.visible = torch.zeros(count, device=device, dtype=torch.bool)

    def set_orders(
        self, ids, world_from_rack_estimate, points_in_rack, teach_pixels, bias_m
    ):
        self.reset(ids, world_from_rack_estimate, points_in_rack, teach_pixels, bias_m)
        self.teach[ids] = teach_pixels
        self.visible[ids] = False

    def reset_history(self, ids):
        self.fresh[ids] = True
        self.visible[ids] = False

    def invalidate(self, ids):
        super().invalidate(ids)
        self.visible[ids] = False

    @torch.no_grad()
    def observe(
        self,
        rgb,
        world_from_flange_measured,
        q,
        dq,
        q_target,
        lag_xy,
        aperture,
        *,
        ids=None,
    ):
        """Inputs are sampled together. If ids are supplied, each input contains only those lanes."""
        lanes = slice(None) if ids is None else ids
        fresh = self.fresh[lanes].clone()
        images, pixels, visible = super().observe(
            rgb, world_from_flange_measured, ids=ids
        )
        current = torch.cat(
            (q, dq, q_target - q, lag_xy, aperture.reshape(-1, 1)), dim=1
        )
        history = torch.cat((self.feedback[lanes, 1:], current[:, None]), dim=1)
        history = torch.where(fresh[:, None, None], current[:, None], history)
        self.feedback[lanes] = history
        self.visible[lanes] = visible
        relative = (pixels - self.teach[lanes]) / self.side
        pixel_error = torch.where(visible[:, None], relative, 0.0)
        return PolicyInput(images, history, pixel_error)


class M4Wrist:
    """Live tiled wrist with image-only rack registration and policy histories."""

    def __init__(self, station, scale=1, *, estimator_flange_from_optical=None):
        from m2_tiled import StationWrist

        self.wrist = StationWrist(station, scale)
        self.model, self.vision = self.wrist.model, self.wrist.vision
        if estimator_flange_from_optical is not None:
            import numpy as np

            self.vision.flange_from_camera = np.asarray(estimator_flange_from_optical)
        self.actor = ActorObservation(
            self.vision.K, self.vision.flange_from_camera, station.count, station.device
        )
        self.wrist.target = self.actor

    @property
    def visible(self):
        return self.actor.visible

    @property
    def survey_rack(self):
        return self.wrist.survey_rack

    def register(self, survey=None, fk=None, lanes=None):
        if survey is None:
            survey, fk = self.wrist.frame()
        return self.wrist.register(survey, fk, lanes)

    def set_orders(self, ids, points_in_rack, teach_pixels, bias_m):
        if not self.wrist.survey_valid[ids].all():
            raise ValueError("A valid RGB survey is required for each selected lane")
        self.actor.set_orders(
            ids, self.survey_rack[ids], points_in_rack, teach_pixels, bias_m
        )

    def reset_history(self, ids):
        self.actor.reset_history(ids)

    def observe(self, q, dq, q_target, lag_xy, aperture, *, ids=None):
        rgb, measured_flange = self.wrist.frame()
        lanes = slice(None) if ids is None else ids
        return self.actor.observe(
            rgb[lanes],
            measured_flange[lanes],
            q[lanes],
            dq[lanes],
            q_target[lanes],
            lag_xy[lanes],
            aperture[lanes],
            ids=ids,
        )

    def close(self):
        self.wrist.tiles.close()
