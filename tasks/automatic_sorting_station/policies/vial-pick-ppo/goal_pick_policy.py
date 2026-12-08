"""A phase-free actor for a marked wrist image and measured gripper state."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal


# Horizontal commands are displacements in the level workstation frame. The
# height options are relative to the optically registered fingertip engagement
# height. Every aperture and height combination is available on every decision.
XY_SCALE_M = .012545
HEIGHT_M = (0., .014, .052)
GAP_M = (.0059, .0072, .0078, .013)
PUBLIC_DIM = 9
JUDGE_DIM = 6
FORMAT = "marked_vial_ppo_v1"
FREE_FORMAT = "marked_vial_free_attitude_ppo_v1"
IMAGE_FORMAT = "rgb_history_vial_ppo_v1"
FREE_IMAGE_FORMAT = "rgb_history_vial_free_ppo_v1"


class GraspPolicy(nn.Module):
    public_dim = PUBLIC_DIM
    checkpoint_format = FORMAT
    image_only = False

    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(3, 8, 5, stride=3), nn.Tanh(),
            nn.Conv2d(8, 12, 3, stride=2), nn.Tanh(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(),
        )
        self.actor = nn.Sequential(nn.Linear(48 + PUBLIC_DIM, 48), nn.Tanh(),
                                   nn.Linear(48, 32), nn.Tanh())
        self.xy = nn.Linear(32, 2)
        self.height = nn.Linear(32, len(HEIGHT_M))
        self.gap = nn.Linear(32, len(GAP_M))
        self.local_logits = nn.Linear(5, len(HEIGHT_M) + len(GAP_M), bias=False)
        nn.init.zeros_(self.local_logits.weight)
        self.log_std = nn.Parameter(torch.full((2,), -3.9))
        self.critic = nn.Sequential(nn.Linear(PUBLIC_DIM + JUDGE_DIM, 48), nn.Tanh(),
                                    nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 1))
        for head in (self.xy, self.height, self.gap):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def encode(self, rgb, state):
        pixels = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1.
        return self.actor(torch.cat((self.vision(pixels), state[:, :PUBLIC_DIM]), dim=1))

    def outputs(self, rgb, state):
        encoded = self.encode(rgb, state)
        # Center the lateral action coordinates at the observed mark. Store the
        # sampled displacement before the SDK travel bound for likelihood replay.
        # Smooth public distance/contact features help small on-policy batches
        # distinguish the immediate contact region. They prescribe no action.
        centered = torch.exp(-((state[:, :2] * XY_SCALE_M / .003) ** 2).sum(1))
        low = torch.exp(-(state[:, 2] * .052 / .004) ** 2)
        loaded = (state[:, 4] / .12).clamp(0., 1.)
        local = torch.stack((1. - centered, centered, low, low * centered, loaded), 1)
        z, w = self.local_logits(local).split((len(HEIGHT_M), len(GAP_M)), dim=1)
        return state[:, :2] + self.xy(encoded), self.height(encoded) + z, self.gap(encoded) + w

    def distributions(self, rgb, state, noise_scale=1.):
        xy, height, gap = self.outputs(rgb, state)
        return Normal(xy, self.log_std.exp() * noise_scale), Categorical(logits=height), Categorical(logits=gap)

    def forward(self, rgb, state):
        xy, height, gap = self.outputs(rgb, state)
        return torch.cat((xy, height.argmax(1, keepdim=True), gap.argmax(1, keepdim=True)), dim=1)

    def value(self, state, judge):
        return self.critic(torch.cat((state, judge), dim=1)).squeeze(1)

    def action(self, rgb, state, deterministic, noise_scale=1.):
        xy, height, gap = self.distributions(rgb, state, noise_scale)
        if deterministic:
            lateral, z, w = xy.mean, height.logits.argmax(1), gap.logits.argmax(1)
        else:
            lateral, z, w = xy.sample(), height.sample(), gap.sample()
        action = torch.cat((lateral, z[:, None], w[:, None]), dim=1)
        logp = xy.log_prob(lateral).sum(1) + height.log_prob(z) + gap.log_prob(w)
        return action, logp

    def replay(self, rgb, state, action, noise_scale=1.):
        xy, height, gap = self.distributions(rgb, state, noise_scale)
        logp = xy.log_prob(action[:, :2]).sum(1)
        logp = logp + height.log_prob(action[:, 2].long()) + gap.log_prob(action[:, 3].long())
        return logp, height.entropy() + gap.entropy()


class FreeGraspPolicy(GraspPolicy):
    """The shared grasp policy with three independent local rotation actions."""

    public_dim = PUBLIC_DIM + 3
    checkpoint_format = FREE_FORMAT

    def __init__(self):
        super().__init__()
        self.orientation_input = nn.Linear(3, 32, bias=False)
        self.rotation = nn.Linear(32, 3)
        self.rotation_value = nn.Linear(3, 1, bias=False)
        self.log_angular_std = nn.Parameter(torch.full((3,), float(np.log(np.deg2rad(3.)))))
        for layer in (self.orientation_input, self.rotation, self.rotation_value):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.rotation.bias)

    def encode(self, rgb, state):
        return super().encode(rgb, state) + self.orientation_input(state[:, PUBLIC_DIM:])

    def value(self, state, judge):
        return super().value(state[:, :PUBLIC_DIM], judge) + self.rotation_value(state[:, PUBLIC_DIM:]).squeeze(1)

    def angular(self, rgb, state, noise_scale=1.):
        return Normal(self.rotation(self.encode(rgb, state)), self.log_angular_std.exp() * noise_scale)

    def forward(self, rgb, state):
        return torch.cat((super().forward(rgb, state), self.rotation(self.encode(rgb, state))), dim=1)

    def action(self, rgb, state, deterministic, noise_scale=1.):
        action, logp = super().action(rgb, state, deterministic, noise_scale)
        dist = self.angular(rgb, state, noise_scale)
        rotation = dist.mean if deterministic else dist.sample()
        return torch.cat((action, rotation), dim=1), logp + dist.log_prob(rotation).sum(1)

    def replay(self, rgb, state, action, noise_scale=1.):
        logp, entropy = super().replay(rgb, state, action[:, :4], noise_scale)
        dist = self.angular(rgb, state, noise_scale)
        return logp + dist.log_prob(action[:, 4:]).sum(1), entropy + dist.entropy().sum(1)


class ColorFeatures:
    """Optical quantities computed inside the actor from two successive marked RGB images."""

    image_only = True

    def color_features(self, rgb):
        current = rgb[:, :, 80:, :].float()
        r, g, b = current.unbind(-1)
        green = (g - torch.maximum(r, b) - 4.).clamp_min(0.)
        mass = green.sum((1, 2))
        norm = mass.clamp_min(1.)
        x = torch.arange(80, device=rgb.device).float()[None, None, :]
        y = torch.arange(60, device=rgb.device).float()[None, :, None]
        u = (green * x).sum((1, 2)) / norm
        v = (green * y).sum((1, 2)) / norm
        radius = (((x - u[:, None, None]).square() * green).sum((1, 2)) / norm).sqrt()
        visible = (mass / 40.).clamp(0., 1.)
        history = (rgb[:, :, :80].float().mean((1, 2, 3)) / 8.).clamp(0., 1.)
        # The fixed wrist perspective puts the engagement region at the imaged
        # fingertip. This is a smooth image feature, independent of the chosen action.
        close = torch.sigmoid((v - 49.5) / 1.4) * visible
        tool = current[:, 35:47, 40:45]
        shade = tool.mean((1, 2, 3)) / 255.
        chroma = (tool.amax(-1) - tool.amin(-1)).mean((1, 2)) / 255.
        hidden = 1. - visible
        features = torch.stack((u / 40. - 1., v / 30. - 1., radius / 4., visible,
                                history, close, shade, chroma, hidden), 1)
        local = torch.stack((1. - history, history * visible, close, close * history, hidden), 1)
        return features, local

    def encode(self, rgb, state=None):
        features, _ = self.color_features(rgb)
        pixels = rgb.permute(0, 3, 1, 2).float() / 127.5 - 1.
        return self.actor(torch.cat((self.vision(pixels), features), 1))

    def outputs(self, rgb, state=None):
        encoded = self.encode(rgb)
        _, local = self.color_features(rgb)
        z, w = self.local_logits(local).split((len(HEIGHT_M), len(GAP_M)), dim=1)
        return self.xy(encoded), self.height(encoded) + z, self.gap(encoded) + w


class ColorGraspPolicy(ColorFeatures, GraspPolicy):
    checkpoint_format = IMAGE_FORMAT

    def forward(self, rgb):
        return GraspPolicy.forward(self, rgb, None)


class FreeColorGraspPolicy(ColorFeatures, FreeGraspPolicy):
    checkpoint_format = FREE_IMAGE_FORMAT

    def __init__(self):
        super().__init__()
        del self.orientation_input

    def forward(self, rgb):
        return FreeGraspPolicy.forward(self, rgb, None)


def load_policy(path, device="cpu"):
    record = torch.load(path, map_location=device, weights_only=True)
    models = {FORMAT: GraspPolicy, FREE_FORMAT: FreeGraspPolicy,
              IMAGE_FORMAT: ColorGraspPolicy, FREE_IMAGE_FORMAT: FreeColorGraspPolicy}
    if record["format"] not in models:
        raise ValueError("Incompatible marked-grasp checkpoint.")
    model = models[record["format"]]().to(device)
    weights = record["model"]
    if "local_logits.weight" not in weights:
        weights["local_logits.weight"] = torch.zeros_like(model.local_logits.weight)
    model.load_state_dict(weights)
    return model


def command(action, flange_xyz, engagement_z):
    action = np.asarray(action)
    if action.shape != (4,) or not np.isfinite(action).all():
        raise ValueError("The actor must supply a finite four-component action.")
    z, w = map(int, action[2:])
    if z != action[2] or w != action[3] or not 0 <= z < len(HEIGHT_M) or not 0 <= w < len(GAP_M):
        raise ValueError("Invalid policy height or aperture.")
    point = np.array(flange_xyz, dtype=float, copy=True)
    point[:2] += np.clip(action[:2], -2., 2.) * XY_SCALE_M
    point[2] = engagement_z + HEIGHT_M[z]
    return point, GAP_M[w]
