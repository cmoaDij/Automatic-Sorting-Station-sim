"""Two-view recurrent Gaussian policy and independent PPO value network."""
from dataclasses import dataclass

import torch
from torch import nn

from vial_ppo_v2.learn import Config, PPO as RecurrentPPO
from .motion import SPAN


@dataclass
class Settings(Config):
    task: str = "pick"
    seed: int = 42


def ramp(t, start: float, duration: float):
    x = ((t-start)/duration).clamp(0.,1.)
    return x*x*(3.-2.*x)


class Actor(nn.Module):
    """A single action head, with trainable weights for command history and vision."""
    def __init__(self, task):
        super().__init__()
        self.pick = task == "pick"
        self.cnn = nn.Sequential(
            nn.Conv2d(3,16,8,4,2), nn.ReLU(),
            nn.Conv2d(16,32,4,2,1), nn.ReLU(),
            nn.Conv2d(32,32,3,2,1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32*6*6,64), nn.LayerNorm(64), nn.Tanh())
        self.rack = nn.Embedding(2,4)
        self.row = nn.Embedding(10,4)
        self.col = nn.Embedding(10,4)
        self.gru = nn.GRUCell(64*3+24,128)
        self.mu = nn.Linear(128,6)
        nn.init.orthogonal_(self.mu.weight,gain=.01)
        nn.init.zeros_(self.mu.bias)
        self.feedback = nn.Linear(7,6,bias=False)
        gains = ([.08,.08,.16,.065,.065,.75] if self.pick else [.05,.05,.07,.04,.04,.38])
        self.register_buffer("units",torch.tensor(gains))
        # Smooth command-clock features are a coordination prior. All output
        # coefficients are trainable, including the stroke and the grasp width.
        with torch.no_grad():
            w = self.feedback.weight
            w.zero_()
            if self.pick:
                w[2] = torch.tensor([24.,0.,35.65,0.,-36.,0.,0.])/float(SPAN[2])
                w[5] = torch.tensor([1.7,1.7,1.7,-2.01,0.,0.,0.])
            else:
                w[2] = torch.tensor([36.,1.3,.50,25.,-36.,1.,0.])/float(SPAN[2])
                w[5] = torch.tensor([-2.2,-2.2,-2.2,-2.2,0.,0.,4.1])
            w.div_(self.units[:,None])

    def encode(self, rgb, crop, addr):
        # RGB contains synchronized full wrist and side views, each 96 square.
        wrist, side = rgb.chunk(2,dim=-1)
        x = torch.cat((wrist,side,crop),0).permute(0,3,1,2)
        w,s,c = self.cnn(x.float()/127.5-1.).chunk(3)
        order = addr.long().reshape(-1,2,3)
        key = torch.cat((self.rack(order[:,:,0]),self.row(order[:,:,1]),
                         self.col(order[:,:,2])),2)
        return torch.cat((w,s,c,key.flatten(1)),1)

    def basis(self, command):
        t = command[:,0]+1.
        z = command[:,3]
        if self.pick:
            d = ramp(t,0.,18.)
            up = ramp(t,42.,26.)
            jaw = ramp(t,21.,16.)
            # Separate descent, lift, jaw and current height feedback.
            basis = torch.stack((1.-d,d-up,up,jaw,z/36.,command[:,6]-8.4,command[:,1]),1)
        else:
            down = ramp(t,0.,43.)
            seat = ramp(t,46.,13.)
            away = ramp(t,81.,20.)
            basis = torch.stack((1.-down,down-seat,seat-away,away,z/36.,
                                 command[:,7]*seat,ramp(t,64.,12.)),1)
        return basis

    def mean(self, memory, command):
        return (self.mu(memory)+self.feedback(self.basis(command)))*self.units

    def forward(self, rgb, crop, addr, command, hidden):
        state = self.gru(self.encode(rgb,crop,addr),hidden)
        return self.mean(state,command).tanh(),state


class PPO(RecurrentPPO):
    """Reuse the recurrent rollout buffer, GAE, clipped loss and TorchScript audit."""
    def __init__(self, state_dim, cfg, device="cuda"):
        self.cfg = cfg
        self.state_dim = state_dim
        self.device = torch.device(device)
        self.actor = Actor(cfg.task).to(device)
        self.log_std = nn.Parameter((self.actor.units*cfg.std).log())
        self.critic = nn.Sequential(nn.Linear(state_dim,128), nn.Tanh(),
                                    nn.Linear(128,128), nn.Tanh(), nn.Linear(128,1)).to(device)
        self.params = [*self.actor.parameters(),self.log_std,*self.critic.parameters()]
        self.optimizer = torch.optim.Adam([
            dict(params=[p for p in self.params if p is not self.actor.feedback.weight]),
            dict(params=self.actor.feedback.parameters(),lr=cfg.head_lr)],lr=cfg.lr,eps=1e-5)
        self.buffer = []

    def _dist(self,memory,command):
        scale = self.log_std.exp().expand(len(memory),-1).clone()
        if self.cfg.task == "pick":
            # Explore stroke length near the top. Independent width noise
            # once loaded was routinely undoing otherwise stable closure.
            clock = command[:,0]
            scale[:,2] *= 1.+4.*((clock>=65)&(clock<72))
            scale[:,5] *= 1.-.60*(clock>=37)
        return torch.distributions.Normal(self.actor.mean(memory,command),scale,validate_args=False)

    @torch.no_grad()
    def _batch(self,obs):
        batch,explained = super()._batch(obs)
        # Compare different actions at the same decision count. Subtracting
        # a common per-time baseline keeps distant returns from dominating
        # the small differences between neighboring motor commands.
        k = batch["command"][:,0].long()
        advantage = batch["adv"]
        count = torch.bincount(k)
        center = torch.bincount(k,weights=advantage)/count.clamp_min(1)
        residual = advantage-center[k]
        batch["adv"] = residual/(residual.std(unbiased=False)+1e-8)
        return batch,explained

    @classmethod
    def load(cls,path,device="cuda",lr=None):
        data = torch.load(path,map_location="cpu",weights_only=True)
        obj = cls(data["state_dim"],Settings(**data["cfg"]),device)
        obj.actor.load_state_dict(data["actor"])
        obj.critic.load_state_dict(data["critic"])
        obj.log_std.detach().copy_(data["log_std"])
        obj.optimizer.load_state_dict(data["optimizer"])
        if lr is not None:
            obj.cfg.lr = lr
            obj.optimizer.param_groups[0]["lr"] = lr
        torch.set_rng_state(data["rng"])
        if obj.device.type=="cuda" and data["cuda_rng"] is not None:
            torch.cuda.set_rng_state(data["cuda_rng"],obj.device)
        return obj,data["update"]
