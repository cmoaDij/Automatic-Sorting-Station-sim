"""Conditional rectified flow, stochastic ReinFlow sampler and joint-path likelihood."""

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

ACTIONS = 4
STEPS = 4
STATE_SIZE = 15


def pixels(images):
    return images.permute(0, 3, 1, 2).float().div(255.)


class Encoder(nn.Module):
    def __init__(self, state_size=STATE_SIZE):
        super().__init__()
        self.visual = nn.Sequential(nn.Conv2d(3, 12, 5, stride=3), nn.SiLU(),
                                    nn.Conv2d(12, 24, 5, stride=3), nn.SiLU(),
                                    nn.Conv2d(24, 32, 3, stride=2), nn.SiLU(),
                                    nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(384, 40), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(40 + state_size, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU())

    def forward(self, image, state):
        return self.fuse(torch.cat((self.visual(pixels(image)), state), dim=-1))


class FlowPolicy(nn.Module):
    def __init__(self, state_size=STATE_SIZE, pick_entry_std_mm=0.):
        super().__init__()
        if not math.isfinite(pick_entry_std_mm) or pick_entry_std_mm < 0.:
            raise ValueError("Pickup exploration requires a finite nonnegative standard deviation.")
        self.pick_entry_std_mm = float(pick_entry_std_mm)
        self.encoder = Encoder(state_size)
        self.endpoint = nn.Sequential(nn.Linear(64 + ACTIONS + 1, 96), nn.SiLU(),
                                      nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, ACTIONS))
        self.noise = nn.Sequential(nn.Linear(64 + ACTIONS + 1, 32), nn.SiLU(), nn.Linear(32, ACTIONS))
        self.critic = Encoder(state_size)
        self.value_head = nn.Linear(64, 1)
        self.register_buffer("center", torch.zeros(4, ACTIONS))
        self.register_buffer("scale", torch.ones(4, ACTIONS))

    def value(self, image, state):
        return self.value_head(self.critic(image, state)).squeeze(-1)

    def velocity(self, cond, x, t):
        h = torch.cat((cond, x, t), -1)
        endpoint = self.endpoint(h)
        return (endpoint - x) / (1. - t), h

    def bc_loss(self, image, state, action, phase):
        clean = (action - self.center[phase]) / self.scale[phase]
        prior = torch.randn_like(clean)
        t = torch.rand_like(clean[:, :1]) * .98
        x = (1. - t) * prior + t * clean
        v, _ = self.velocity(self.encoder(image, state), x, t)
        # Time-weighted conditional flow matching, with a clean-endpoint parameterization.
        return (((1. - t) * (v - (clean - prior))) ** 2).mean()

    def transition(self, cond, x, index, alignment):
        dt = 1. / STEPS
        t = torch.full_like(x[:, :1], index * dt)
        v, h = self.velocity(cond, x, t)
        std = (.07 + .25 * self.noise(h).sigmoid()) * math.sqrt(dt)
        if self.pick_entry_std_mm:
            # The first observation flag identifies alignment. Convert physical
            # aperture noise to the normalized flow coordinate for that phase.
            extra = alignment * (self.pick_entry_std_mm / self.scale[0, 3])
            width_std = torch.sqrt(std[:, 3:4].square() + extra.square())
            std = torch.cat((std[:, :3], width_std), dim=1)
        return x + dt * v, std

    @staticmethod
    def gaussian_logp(x, mean, std):
        return (-.5 * ((x - mean) / std).square() - std.log() - .5 * math.log(2. * math.pi)).sum(-1)

    def sample(self, image, state, phase, rng, exploration):
        cond = self.encoder(image, state)
        shape = (state.shape[0], ACTIONS)
        x = torch.randn(shape, generator=rng, device=state.device)
        path, logp = [x], x.new_zeros(x.shape[0])
        for i in range(STEPS):
            mean, std = self.transition(cond, x, i, state[:, :1])
            x = mean
            if exploration:
                x = mean + std * torch.randn(shape, generator=rng, device=x.device)
            logp = logp + self.gaussian_logp(x, mean, std)
            path.append(x)
        return self.center[phase] + self.scale[phase] * x, torch.stack(path, 1), logp

    def path_logp(self, image, state, path):
        # Fixed sampled x0 has a parameter-independent prior and cancels in the ratio.
        cond = self.encoder(image, state)
        parts = []
        for i in range(STEPS):
            mean, std = self.transition(cond, path[:, i], i, state[:, :1])
            parts.append(self.gaussian_logp(path[:, i + 1], mean, std))
        return torch.stack(parts).sum(0)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_policy(path, skill, device, environment="legacy-v1", binding=None):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    previous = checkpoint.get("station_environment", "legacy-v1")
    if previous != environment:
        raise ValueError(f"Station environment mismatch: {previous} vs {environment}")
    if binding and checkpoint.get("scene_binding") != binding:
        raise ValueError("Checkpoint scene assets differ from the selected environment.")
    if (checkpoint["skill"], checkpoint["format"]) != (skill, "v4-lk-reinflow-1"):
        raise ValueError("Incompatible goal image or skill checkpoint.")
    entry_std = checkpoint.get("pick_entry_std_mm", 0.)
    if skill != "pick" and entry_std:
        raise ValueError("Pickup aperture exploration is only valid for a pickup checkpoint.")
    model = FlowPolicy(checkpoint.get("state_size", STATE_SIZE), entry_std).to(device)
    model.load_state_dict(checkpoint["model"])
    model.action_frame = checkpoint.get("action_frame", "flange")
    return model


class PolicyRunner:
    def __init__(self, path, skill, mode, seed, environment="legacy-v1", binding=None):
        if path is None:
            raise ValueError(f"Missing {skill} checkpoint.")
        torch.set_num_threads(1)
        self.model = read_policy(path, skill, "cpu", environment, binding).eval()
        self.digest = file_hash(path)
        self.explore = mode == "sample"
        self.rng = torch.Generator().manual_seed(seed + (37 if skill == "place" else 0))

    @torch.no_grad()
    def act(self, image, state, phase, registered_z_mm=0., goal_origin_mm=None):
        image = torch.from_numpy(image[None])
        state = torch.from_numpy(state[None])
        action, path, old = self.model.sample(image, state, phase, self.rng, self.explore)
        action[0, 2] += registered_z_mm
        if self.model.action_frame == "opening" and phase == 0:
            if goal_origin_mm is None:
                raise ValueError("Missing registered opening frame for the place waypoint.")
            action[0, :2] += torch.as_tensor(goal_origin_mm, dtype=action.dtype)
        return action[0].numpy(), dict(path=path[0].numpy(), old_logp=old[0].numpy(),
                                        value=self.model.value(image, state)[0].numpy(),
                                        actor_sha256=np.array(self.digest))
