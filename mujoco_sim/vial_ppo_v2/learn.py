"""Recurrent PPO for direct, bounded pick commands.

References: Schulman et al. (arXiv:1707.06347), Pinto et al. (arXiv:1710.06542)
and https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari_lstm.py
for the recurrent minibatch pattern. Here the actor alone is recurrent.
"""
import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F


@dataclass
class Config:
    std: float = 0.35
    lr: float = 3e-4
    rollout: int = 128
    seq: int = 32
    minibatch: int = 256
    epochs: int = 4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip: float = 0.2
    max_grad_norm: float = 0.5
    ent_coef: float = 0.001
    head_lr: float = .004
    anticipate: bool = False
    align: bool = False


class Actor(nn.Module):
    """Deployment graph. Reset the B x 128 memory to zero on a new command."""

    def __init__(self, anticipate=False, align=False):
        super().__init__()
        self.anticipate = anticipate
        self.align = align
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 8, 4, 2), nn.ReLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 6 * 6, 64), nn.LayerNorm(64), nn.Tanh(),
        )
        self.rack = nn.Embedding(2, 8)
        self.row = nn.Embedding(10, 8)
        self.col = nn.Embedding(10, 8)
        self.gru = nn.GRUCell(64 * 2 + 8 * 6, 128)
        self.mu = nn.Linear(128, 6)
        # Learn command feedback as part of the Gaussian actor, starting at zero gain.
        self.feedback = nn.Linear(8 if align else 5, 6, bias=False)
        nn.init.zeros_(self.feedback.weight)
        nn.init.orthogonal_(self.mu.weight, gain=0.01)
        nn.init.zeros_(self.mu.bias)

    def encode(self, rgb, crop, addr):
        # Two 96 x 96 uint8 RGB views. No batch statistics or critic features.
        images = torch.cat((rgb, crop), 0).permute(0, 3, 1, 2)
        context, detail = self.cnn(images.float() / 127.5 - 1).chunk(2)
        address = addr.long().reshape(-1, 2, 3)
        command = torch.cat((self.rack(address[:, :, 0]), self.row(address[:, :, 1]),
                             self.col(address[:, :, 2])), 2)
        return torch.cat((context, detail, command.flatten(1)), 1)

    def mean(self, memory, command):
        travel, velocity, width = command[:,:3].unbind(-1)
        if self.anticipate:
            # Integrate the command filter's geometric tail under zero new input.
            z = command[:,3]
            coast = z + (1.65*.85/.15)*velocity
            features = torch.stack((z/36,velocity,width,torch.sigmoid((-.2-coast)/.25),
                                    torch.sigmoid((coast-36.1)/.45)),dim=-1)
        else:
            features = torch.stack((travel/36,velocity,width,torch.relu((travel-24)/12),
                                    torch.sigmoid((travel-33)/1.5)),dim=-1)
        if self.align:
            # RGB at handover minus subsequent XY command history in the same frame.
            # The width feature reduces reliance on the seated-plane model after closure.
            xy = (command[:,4:6]-command[:,6:8]) * 10 * torch.sigmoid((width[:,None]+.22)/.085)
            features = torch.cat((features,xy,torch.linalg.vector_norm(xy,dim=1,keepdim=True)),1)
        return self.mu(memory)+self.feedback(features)

    def forward(self, rgb, crop, addr, command, hidden):
        memory = self.gru(self.encode(rgb, crop, addr), hidden)
        return self.mean(memory,command).tanh(), memory


def log_prob(dist, latent):
    """Use pre-tanh samples to avoid inversion at rounded endpoints."""
    log_jacobian = 2 * (math.log(2.0) - latent - F.softplus(-2 * latent))
    return (dist.log_prob(latent) - log_jacobian).sum(-1)


def advantages(cfg, reward, done, value, bootstrap):
    delta = reward + cfg.gamma * bootstrap - value
    out = torch.empty_like(delta)
    carry = 0.0
    for t in reversed(range(len(delta))):
        carry = delta[t] + cfg.gamma * cfg.gae_lambda * (~done[t]) * carry
        out[t] = carry
    return out


class PPO:
    def __init__(self, state_dim, cfg, device="cuda"):
        self.device = torch.device(device)
        self.cfg = cfg
        self.state_dim = int(state_dim)
        self.actor = Actor(cfg.anticipate,cfg.align).to(self.device)
        self.log_std = nn.Parameter(torch.full((6,), math.log(cfg.std), device=self.device))
        self.critic = nn.Sequential(
            nn.Linear(self.state_dim, 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1),
        ).to(self.device)
        self.params = [*self.actor.parameters(), self.log_std, *self.critic.parameters()]
        self.optimizer = torch.optim.Adam([
            dict(params=[p for p in self.params if p is not self.actor.feedback.weight]),
            dict(params=self.actor.feedback.parameters(),lr=cfg.head_lr)],lr=cfg.lr,eps=1e-5)
        self.buffer = []

    def reset(self, n_env):
        self.hidden = torch.zeros(n_env, 128, device=self.device)

    def _inputs(self, obs):
        # Own each observation even when the simulator reuses shared memory.
        return tuple(torch.tensor(obs[k], device=self.device) for k in ("rgb", "crop", "addr", "command"))

    @torch.no_grad()
    def predict(self, obs, done=None):
        """Deterministic evaluation. 'done' refers to the preceding step."""
        if done is not None:
            self.hidden *= ~torch.as_tensor(done, device=self.device, dtype=torch.bool)[:, None]
        action, self.hidden = self.actor(*self._inputs(obs), self.hidden)
        return action.cpu().numpy()

    def _dist(self, memory, command):
        return Normal(self.actor.mean(memory,command), self.log_std.exp(), validate_args=False)

    @torch.no_grad()
    def act(self, obs):
        rgb, crop, addr, command = self._inputs(obs)
        initial = self.hidden
        self.hidden = self.actor.gru(self.actor.encode(rgb, crop, addr), initial)
        dist = self._dist(self.hidden,command)
        latent = dist.sample()
        state = torch.tensor(obs["state"], device=self.device, dtype=torch.float32)
        self.buffer.append(dict(rgb=rgb, crop=crop, addr=addr, command=command, hidden=initial, state=state,
                                latent=latent, logp=log_prob(dist, latent)))
        return latent.tanh().cpu().numpy()

    @torch.no_grad()
    def record(self, reward, terminated, truncated, final_state):
        term = torch.tensor(terminated, device=self.device, dtype=torch.bool)
        done = term | torch.tensor(truncated, device=self.device, dtype=torch.bool)
        self.buffer[-1].update(
            reward=torch.tensor(reward, device=self.device, dtype=torch.float32),
            done=done, term=term,
            final=torch.tensor(final_state, device=self.device, dtype=torch.float32),
        )
        self.hidden = self.hidden * (~done[:, None])

    @torch.no_grad()
    def _batch(self, obs):
        b = {k: torch.stack([step[k] for step in self.buffer]) for k in self.buffer[0]}
        self.buffer.clear()
        last = torch.as_tensor(obs["state"], device=self.device, dtype=torch.float32)
        v = self.critic(torch.cat((b["state"], last[None]))).squeeze(-1)
        # Truncations bootstrap the final pre-reset state, never the new episode.
        bootstrap = torch.where(b["done"], self.critic(b["final"]).squeeze(-1), v[1:])
        bootstrap.masked_fill_(b["term"], 0.0)
        adv = advantages(self.cfg, b["reward"], b["done"], v[:-1], bootstrap)
        b["target"] = adv + v[:-1]
        b["adv"] = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        variance = b["target"].var(unbiased=False)
        explained = 1 - adv.var(unbiased=False) / variance
        return {k: x.flatten(0, 1) for k, x in b.items()}, explained

    def _minibatch(self, b, idx):
        cfg = self.cfg
        # Time-major indices. Only the beginning of each sequence is detached.
        flat = idx.flatten()
        x = self.actor.encode(b["rgb"][flat], b["crop"][flat], b["addr"][flat])
        memory = b["hidden"][idx[0]]
        outputs = []
        for features, done in zip(x.reshape(*idx.shape, -1), b["done"][idx]):
            memory = self.actor.gru(features, memory)
            outputs.append(memory)
            memory = memory * (~done[:, None])
        dist = self._dist(torch.cat(outputs),b["command"][flat])
        log_ratio = log_prob(dist, b["latent"][flat]) - b["logp"][flat]
        ratio = log_ratio.exp()
        clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
        adv = b["adv"][flat]
        actor_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
        entropy = -log_prob(dist, dist.rsample()).mean()
        value = self.critic(b["state"][flat]).squeeze(-1)
        critic_loss = F.mse_loss(value, b["target"][flat])
        self.optimizer.zero_grad(set_to_none=True)
        (actor_loss - cfg.ent_coef * entropy + 0.5 * critic_loss).backward()
        norm = nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm, error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            kl = (ratio - 1 - log_ratio).mean()
            fraction = ((ratio - 1).abs() > cfg.clip).float().mean()
            return torch.stack((actor_loss, critic_loss, entropy, kl, fraction, norm))

    def update(self, obs):
        cfg = self.cfg
        n = self.hidden.size(0)
        if (len(self.buffer) != cfg.rollout or cfg.rollout % cfg.seq
                or cfg.minibatch % cfg.seq or n * cfg.rollout % cfg.minibatch):
            raise ValueError("Rollout and minibatch must contain whole recurrent sequences")
        b, explained = self._batch(obs)
        steps = torch.arange(cfg.rollout * n, device=self.device)
        sequences = steps.view(-1, cfg.seq, n).transpose(1, 2).reshape(-1, cfg.seq)
        results = []
        for _ in range(cfg.epochs):
            order = torch.randperm(len(sequences), device=self.device)
            for ids in order.split(cfg.minibatch // cfg.seq):
                results.append(self._minibatch(b, sequences[ids].T))
        keys = ("actor_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction", "grad_norm")
        metrics = dict(zip(keys, torch.stack(results).mean(0).tolist()))
        metrics["explained_variance"] = explained.item() if explained.isfinite() else None
        metrics["policy_std"] = self.log_std.detach().exp().tolist()
        return metrics

    def save(self, path, update):
        """Checkpoint at an update boundary. Resuming starts fresh episodes."""
        with Path(path).open("xb") as stream:
            torch.save(dict(cfg=asdict(self.cfg), state_dim=self.state_dim, update=update,
                            actor=self.actor.state_dict(), log_std=self.log_std.detach(),
                            critic=self.critic.state_dict(), optimizer=self.optimizer.state_dict(),
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(self.device)
                            if self.device.type == "cuda" else None), stream)

    @classmethod
    def load(cls, path, device="cuda", lr=None):
        data = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(data["state_dim"], Config(**data["cfg"]), device)
        obj.actor.load_state_dict(data["actor"])
        obj.critic.load_state_dict(data["critic"])
        obj.log_std.detach().copy_(data["log_std"])
        obj.optimizer.load_state_dict(data["optimizer"])
        if lr is not None:
            obj.cfg.lr = lr
            obj.optimizer.param_groups[0]["lr"] = lr
        torch.set_rng_state(data["rng"])
        if obj.device.type == "cuda" and data["cuda_rng"] is not None:
            torch.cuda.set_rng_state(data["cuda_rng"], obj.device)
        return obj, data["update"]

    @classmethod
    def warm_start(cls, path, cfg):
        data = torch.load(path,map_location="cpu",weights_only=True)
        obj = cls(data["state_dim"],cfg)
        feedback = torch.zeros_like(obj.actor.feedback.weight,device="cpu")
        if cfg.align:
            assert cfg.anticipate and data["cfg"]["anticipate"]
            feedback[:,:5] = data["actor"]["feedback.weight"]
            feedback[0,5] = feedback[1,6] = 1.2
            feedback[5,7] = .62
        obj.actor.load_state_dict(dict(data["actor"], **{"feedback.weight": feedback}))
        if cfg.anticipate and not cfg.align:
            # Explicit policy initialization, measured separately before any gradient step.
            # Two times the previous policy's typical lift logit at the sigmoid midpoint.
            with torch.no_grad():
                obj.actor.feedback.weight[2] = torch.tensor([.015,-.10,-.085,.70,-.75])
        obj.critic.load_state_dict(data["critic"])
        # Smaller exploration for precise stopping. No labels or optimizer history.
        return obj

    @torch.no_grad()
    def export(self, path, obs):
        """Export the CPU actor alone. Compare actions and recurrent state after reload."""
        model = torch.jit.script(copy.deepcopy(self.actor).cpu().eval())
        with Path(path).open("xb") as stream:
            torch.jit.save(model, stream)
        deployed = torch.jit.load(str(path), map_location="cpu")
        inputs = self._inputs(obs)
        cpu_inputs = tuple(x.cpu() for x in inputs)
        memory = torch.zeros(len(inputs[0]), 128, device=self.device)
        replay = memory.cpu()
        errors = []
        for _ in range(3):
            action, memory = self.actor(*inputs, memory)
            output, replay = deployed(*cpu_inputs, replay)
            errors.extend([(action.cpu() - output).abs().max(), (memory.cpu() - replay).abs().max()])
        return torch.stack(errors).max().item()
