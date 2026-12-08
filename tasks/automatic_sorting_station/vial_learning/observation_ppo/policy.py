"""Image-conditioned waypoint policies initialized from the upright pickup encoder."""

import torch
from torch import nn
from torch.distributions import Bernoulli, Normal

from vial_learning.goal_pick_policy import ColorGraspPolicy


PHASES = {
    "pick": ("approach", "pregrasp", "return"),
    "place": ("approach", "align", "insert", "release", "retreat"),
}


class Waypoints(nn.Module):
    """The executor supplies the active skill phase. Each head sees only wrist RGB."""

    def __init__(self, skill):
        super().__init__()
        self.vision = ColorGraspPolicy().vision
        self.features = nn.Sequential(nn.Linear(48, 48), nn.Tanh())
        size = len(PHASES[skill])
        self.commands = nn.Linear(48, size * 4)
        self.values = nn.Linear(48, size)
        self.log_std = nn.Parameter(torch.full((size, 3), -1.2))
        self.size = size
        # Start with centered optical waypoints, while exploring both completion and reobservation.
        nn.init.zeros_(self.commands.weight)
        nn.init.zeros_(self.commands.bias)
        with torch.no_grad():
            self.commands.bias.reshape(size, 4)[:, 3] = 1.6

    def forward(self, image, phase):
        pixels = image.permute(0, 3, 1, 2).float() / 127.5 - 1.
        features = self.features(self.vision(pixels))
        rows = torch.arange(len(phase), device=phase.device)
        commands = self.commands(features).reshape(-1, self.size, 4)[rows, phase]
        return commands, self.values(features)[rows, phase]

    def distribution(self, image, phase):
        commands, value = self(image, phase)
        return (Normal(commands[:, :3], self.log_std[phase].exp()),
                Bernoulli(logits=commands[:, 3]), value)

    def act(self, image, phase, sample):
        motion, advance, value = self.distribution(image, phase)
        xyz = motion.sample() if sample else motion.mean
        commit = advance.sample() if sample else (advance.logits >= 0).float()
        action = torch.cat((xyz, commit[:, None]), 1)
        logp = motion.log_prob(xyz).sum(1) + advance.log_prob(commit)
        return action, logp, value

    def replay(self, image, phase, action):
        motion, advance, value = self.distribution(image, phase)
        return (motion.log_prob(action[:, :3]).sum(1) + advance.log_prob(action[:, 3]),
                motion.entropy().sum(1) + advance.entropy(), value)


def read_policy(path, skill, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    if saved["format"] != "fixed_wrist_observation_ppo_v1" or saved["skill"] != skill:
        raise ValueError(f"Wrong {skill} checkpoint at {path}")
    model = Waypoints(skill).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()
