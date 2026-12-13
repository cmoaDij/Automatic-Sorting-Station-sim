"""From-scratch asymmetric visual PPO for live station rollouts."""

import math
import os
import tempfile
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

import torch
from m4_observation import PolicyInput
from torch import Tensor, nn
from torch.nn import functional as F


class PPOBatch(NamedTuple):
    observation: PolicyInput
    privileged: Tensor


class Transition(NamedTuple):
    batch: PPOBatch
    rewards: Tensor
    terminated: Tensor
    truncated: Tensor


class RolloutEnv(Protocol):
    def reset(self) -> PPOBatch: ...

    def step(self, actions: Tensor) -> Transition: ...

    def reset_done(self, done: Tensor) -> PPOBatch: ...


class VisualActor(nn.Module):
    """Portable policy for normalized local XYZ, yaw and gripper residuals."""

    def __init__(self):
        super().__init__()
        self.register_buffer(
            "history_scale",
            torch.tensor([1.0] * 6 + [2.0] * 6 + [0.05] * 6 + [0.005] * 2 + [0.04]),
        )
        self.vision = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=7, stride=4, padding=3),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.control = nn.Sequential(nn.Linear(4 * 21 + 2, 64), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(32 * 4 * 4 + 64, 128), nn.SiLU(), nn.Linear(128, 5))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.heatmap_readout = None

    def mean(self, images: Tensor, history: Tensor, pixel_error: Tensor) -> Tensor:
        # Use the same image precision in collection, replay and the exported policy.
        images = images.to(torch.float16).float()
        visual = self.vision(images * 2.0 - 1.0)
        features = torch.cat(((history / self.history_scale).flatten(1), pixel_error), dim=1)
        action = self.head(torch.cat((visual, self.control(features)), dim=1))
        if self.heatmap_readout is None:
            return action
        spatial = F.adaptive_avg_pool2d(images[:, 7:8], (4, 4)).flatten(1)
        spatial = spatial / spatial.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.cat((action[:, :1] + self.heatmap_readout(spatial), action[:, 1:]), dim=1)

    def forward(self, images: Tensor, history: Tensor, pixel_error: Tensor) -> Tensor:
        return self.mean(images, history, pixel_error).tanh()


class AsymmetricPolicy(nn.Module):
    def __init__(self, privileged_dim: int):
        super().__init__()
        self.actor = VisualActor()
        self.critic = nn.Sequential(
            nn.Linear(privileged_dim + 4 * 21 + 2, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.log_std = nn.Parameter(torch.full((5,), math.log(0.3)))

    def distribution(self, observation: PolicyInput) -> tuple[Tensor, Tensor]:
        return self.actor.mean(*observation), self.log_std.clamp(-5.0, 1.0)

    def value(self, batch: PPOBatch) -> Tensor:
        _, history, pixel_error = batch.observation
        proprioception = (history / self.actor.history_scale).flatten(1)
        return self.critic(torch.cat((proprioception, pixel_error, batch.privileged), dim=1)).squeeze(1)


def squashed_log_prob(latent: Tensor, mean: Tensor, log_std: Tensor) -> Tensor:
    """Log density of tanh(latent), using the sampled Gaussian latent."""
    gaussian = -0.5 * ((latent - mean) * (-log_std).exp()).square() - log_std
    gaussian = gaussian - 0.5 * math.log(2.0 * math.pi)
    log_jacobian = 2.0 * (math.log(2.0) - latent - F.softplus(-2.0 * latent))
    return (gaussian - log_jacobian).sum(-1)


def advantages(
    reward: Tensor,
    value: Tensor,
    next_value: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    gamma: float,
    gae_lambda: float,
) -> Tensor:
    """Bootstrap at time limits, cutting the advantage trace at every reset."""
    delta = reward + gamma * next_value.masked_fill(terminated, 0) - value
    continuation = ~(terminated | truncated)
    result = torch.empty_like(delta)
    following = torch.zeros_like(delta[0])
    for t in range(len(delta) - 1, -1, -1):
        following = delta[t] + gamma * gae_lambda * continuation[t] * following
        result[t] = following
    return result


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_weight: float = 0.5
    entropy_weight: float = 0.01
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatch_size: int = 64


class Rollout(NamedTuple):
    batch: PPOBatch
    latent: Tensor
    log_prob: Tensor
    reward: Tensor
    value: Tensor
    next_value: Tensor
    terminated: Tensor
    truncated: Tensor


class PPOTrainer:
    def __init__(self, privileged_dim: int, device, config: PPOConfig = PPOConfig(), seed: int = 0):
        self.device = torch.device(device)
        self.config = config
        self.seed = seed
        self.privileged_dim = privileged_dim
        self.updates = 0
        self.transitions = 0
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.policy = AsymmetricPolicy(privileged_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config.learning_rate, eps=1e-5)

    @property
    def actor(self) -> VisualActor:
        return self.policy.actor

    def enable_heatmap_readout_only(self) -> None:
        """Adapt local X while keeping the original actor and exploration scale fixed."""
        if self.actor.heatmap_readout is None:
            with torch.random.fork_rng(devices=[]):
                readout = nn.Linear(16, 1, bias=False)
            nn.init.zeros_(readout.weight)
            self.actor.heatmap_readout = readout.to(self.device)
            self.optimizer.add_param_group({
                "params": self.actor.heatmap_readout.parameters(),
                "lr": 10.0 * self.config.learning_rate,
            })
        self.actor.requires_grad_(False)
        self.actor.heatmap_readout.requires_grad_(True)
        self.policy.log_std.requires_grad_(False)

    def sample(self, mean: Tensor, log_std: Tensor) -> Tensor:
        noise = torch.randn(mean.shape, dtype=mean.dtype, device=self.device, generator=self.generator)
        return mean + noise * log_std.exp()

    @torch.no_grad()
    def collect(self, env: RolloutEnv, current: PPOBatch, steps: int) -> tuple[PPOBatch, Rollout]:
        if steps < 1:
            raise ValueError("A PPO rollout needs at least one policy step")
        batch_size = len(current.privileged)
        images, history, pixel_error = current.observation
        buffer = PPOBatch(
            PolicyInput(
                torch.empty((steps, *images.shape), dtype=torch.float16, device=self.device),
                history.new_empty((steps, *history.shape)),
                pixel_error.new_empty((steps, *pixel_error.shape)),
            ),
            current.privileged.new_empty((steps, *current.privileged.shape)),
        )
        latent = torch.empty((steps, batch_size, 5), device=self.device)
        log_prob, reward, value, next_value = (latent.new_empty((steps, batch_size)) for _ in range(4))
        terminated, truncated = (
            torch.empty((steps, batch_size), dtype=torch.bool, device=self.device) for _ in range(2)
        )

        for t in range(steps):
            for target, source in zip(buffer.observation, current.observation, strict=True):
                target[t].copy_(source)
            buffer.privileged[t].copy_(current.privileged)
            mean, log_std = self.policy.distribution(current.observation)
            latent[t] = self.sample(mean, log_std)
            log_prob[t] = squashed_log_prob(latent[t], mean, log_std)
            value[t] = self.policy.value(current)
            transition = env.step(latent[t].tanh())
            reward[t] = transition.rewards
            terminated[t], truncated[t] = transition.terminated, transition.truncated
            next_value[t] = self.policy.value(transition.batch)
            if not torch.isfinite(torch.stack((reward[t], log_prob[t], value[t], next_value[t]))).all():
                raise RuntimeError(f"Nonfinite PPO reward, log probability or value at rollout step {t}")
            done = terminated[t] | truncated[t]
            current = env.reset_done(done) if done.any() else transition.batch

        self.transitions += steps * batch_size
        return current, Rollout(buffer, latent, log_prob, reward, value, next_value, terminated, truncated)

    def update(self, rollout: Rollout) -> dict:
        cfg = self.config
        advantage = advantages(
            rollout.reward, rollout.value, rollout.next_value, rollout.terminated, rollout.truncated,
            cfg.gamma, cfg.gae_lambda,
        ).flatten()
        returns = advantage + rollout.value.flatten()
        # Centering a singleton would erase the terminal policy signal.
        if advantage.numel() > 1:
            advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
        observation = PolicyInput(*(item.flatten(0, 1) for item in rollout.batch.observation))
        privileged = rollout.batch.privileged.flatten(0, 1)
        latent = rollout.latent.flatten(0, 1)
        previous_log_prob = rollout.log_prob.flatten()
        size = len(advantage)
        totals = torch.zeros(4, device=self.device)
        for _ in range(cfg.epochs):
            order = torch.randperm(size, device=self.device, generator=self.generator)
            for rows in order.split(cfg.minibatch_size):
                batch = PPOBatch(PolicyInput(*(item[rows] for item in observation)), privileged[rows])
                mean, log_std = self.policy.distribution(batch.observation)
                log_prob = squashed_log_prob(latent[rows], mean, log_std)
                log_ratio = log_prob - previous_log_prob[rows]
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip)
                policy_loss = -torch.minimum(advantage[rows] * ratio, advantage[rows] * clipped).mean()
                value_loss = F.mse_loss(self.policy.value(batch), returns[rows])
                entropy = -squashed_log_prob(self.sample(mean, log_std), mean, log_std).mean()
                loss = policy_loss + cfg.value_weight * value_loss - cfg.entropy_weight * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
                self.optimizer.step()
                with torch.no_grad():
                    kl = (ratio - 1.0 - log_ratio).mean()
                    totals += len(rows) * torch.stack((policy_loss, value_loss, entropy, kl))
        self.updates += 1
        metrics = (totals / (cfg.epochs * size)).tolist()
        return {
            "updates": self.updates,
            "transitions": self.transitions,
            "mean_reward": float(rollout.reward.mean()),
            "policy_loss": metrics[0],
            "value_loss": metrics[1],
            "entropy": metrics[2],
            "approximate_kl": metrics[3],
        }

    def save(self, path):
        """Save a new training checkpoint at the boundary between PPO updates."""
        state = {
            "schema": 2,
            "privileged_dim": self.privileged_dim,
            "config": asdict(self.config),
            "seed": self.seed,
            "updates": self.updates,
            "transitions": self.transitions,
            "device_type": self.device.type,
            "heatmap_readout_only": self.actor.heatmap_readout is not None,
            "rng": self.generator.get_state(),
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        _write_new(path, lambda stream: torch.save(state, stream))

    @classmethod
    def load(cls, path, device):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        schema = checkpoint["schema"]
        if schema not in (1, 2):
            raise ValueError("Unsupported M4 training checkpoint schema")
        if checkpoint["device_type"] != torch.device(device).type:
            raise ValueError("Resume M4 training on the recorded device type")
        trainer = cls(checkpoint["privileged_dim"], device, PPOConfig(**checkpoint["config"]), checkpoint["seed"])
        if schema == 2 and checkpoint["heatmap_readout_only"]:
            trainer.enable_heatmap_readout_only()
        trainer.policy.load_state_dict(checkpoint["policy"])
        trainer.optimizer.load_state_dict(checkpoint["optimizer"])
        trainer.generator.set_state(checkpoint["rng"])
        trainer.updates = checkpoint["updates"]
        trainer.transitions = checkpoint["transitions"]
        return trainer

    def export_actor(self, path):
        """Freeze just the deterministic actor and its deployment observation transform."""
        portable = deepcopy(self.actor).cpu().eval()
        actor = torch.jit.freeze(torch.jit.script(portable))
        _write_new(path, lambda stream: torch.jit.save(actor, stream))


def _write_new(path, write):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
        write(stream)
        stream.flush()
        os.link(stream.name, path)
