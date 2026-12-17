"""Wrist and overhead RGB search without any connection to the barcode device."""
from typing import Tuple

import numpy as np
import torch
from torch import nn

from .vision import OFFSETS,InvalidView,overhead_crop,wrist_crop

N = len(OFFSETS)
HOME = OFFSETS.index(0)
WIDTH = 52


class Encoder(nn.Module):
    """Resolve the observed wrist orientation and the printed band texture."""

    def __init__(self, templates):
        super().__init__()
        # Exclude the fixed workbench, including the address-dependent vacancies.
        t = torch.as_tensor(templates).float().flatten(1)
        pixels = torch.where(t.amax(0) != t.amin(0))[0]
        self.register_buffer("pixels",pixels)
        self.register_buffer("templates",t[:,pixels])

    def pose(self, top):
        patch = top.flatten(1).index_select(1,self.pixels).float()
        delta = patch[:,None,:] - self.templates
        return delta.square().mean(2).argmin(1)

    def profile(self, wrist):
        # Variation along the tube axis highlights high-frequency ink while
        # smooth monochrome plastic has little response. Keep column positions.
        band = wrist[:,18:63,14:66].float()
        texture = (band[:,1:] - band[:,:-1]).abs().mean(1)
        spread = band.amax(1) - band.amin(1)
        return torch.cat([texture/20.,spread/128.],1)

    def forward(self, wrist, top):
        return self.profile(wrist),self.pose(top)


class Ranking(nn.Module):
    """PPO logits for each reachable orientation relative to the visual current pose."""

    def __init__(self):
        super().__init__()
        self.register_buffer("slots",torch.arange(N))
        self.texture = nn.Sequential(nn.Linear(2*WIDTH,96),nn.Tanh(),
                                     nn.Linear(96,96),nn.Tanh(),nn.Linear(96,N))
        self.motion = nn.Sequential(nn.Linear(4,32),nn.Tanh(),nn.Linear(32,1))
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.orthogonal_(m.weight,gain=1.414)
                nn.init.zeros_(m.bias)
        for net in (self.motion,self.texture):
            nn.init.orthogonal_(net[-1].weight,gain=.01)

    def forward(self, profile, pose, visited):
        # Physical distance differs from circular distance near an arm limit.
        delta = (self.slots - pose[:,None]).float()
        adjacent = (visited.roll(1,1).float()+visited.roll(-1,1).float())
        travel = torch.stack((delta/15.,delta.abs()/15.,delta.abs().clamp_max(4.)/4.,adjacent),2)
        logits = self.texture(profile) + self.motion(travel).squeeze(2)
        return logits.masked_fill(visited,-1e8)


class Scanner(nn.Module):
    """TorchScript boundary. Two image crops and a memory of previous visual stops."""

    def __init__(self,encoder,rank):
        super().__init__()
        self.encoder = encoder
        self.rank = rank

    def forward(self, wrist: torch.Tensor, overhead: torch.Tensor, history: torch.Tensor
                ) -> Tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
        profile,pose = self.encoder(wrist,overhead)
        seen = history.scatter(1,pose[:,None],True)
        logits = self.rank(profile,pose,seen)
        return logits,pose,seen


def inputs(wrist,overhead):
    for name,rgb in (("wrist",wrist),("overhead",overhead)):
        if rgb is None or rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:
            raise InvalidView("invalid_"+name)
    w,t = wrist_crop(wrist),overhead_crop(overhead)
    if not np.ptp(w):
        raise InvalidView("blank_wrist")
    if not np.ptp(t):
        raise InvalidView("blank_overhead")
    return torch.from_numpy(w)[None],torch.from_numpy(t)[None]


class Search:
    """Stateful deployment wrapper. One call per settled pose."""

    def __init__(self, actor):
        self.actor = actor
        self.history = torch.zeros(1,N,dtype=torch.bool)
        self.issued = HOME

    @torch.inference_mode()
    def observe(self,wrist,overhead):
        w,t = inputs(wrist,overhead)
        logits,pose,history = self.actor(w,t,self.history)
        if int(pose[0])!=self.issued:
            raise InvalidView("overhead_pose_disagrees_with_command")
        self.history = history
        self.issued = int(logits.argmax(1)[0])
        return OFFSETS[int(pose[0])],None if bool(history.all()) else OFFSETS[self.issued]
