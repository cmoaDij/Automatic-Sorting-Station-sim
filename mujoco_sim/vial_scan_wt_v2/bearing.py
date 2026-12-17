"""Two RGB images in, a precomputed sequence of reader-facing headings out."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .vision import InvalidView

# In-limit representatives at the inspection return and the device.
MIN_DEG = -130
MAX_DEG = 229


def unit_vectors():
    angles = torch.deg2rad(torch.arange(MIN_DEG,MAX_DEG+1,dtype=torch.float32))
    return torch.stack((angles.cos(),angles.sin()),dim=1)


class Bearing(nn.Module):
    def __init__(self,white):
        super().__init__()
        self.register_buffer("white",white)
        self.register_buffer("axes",unit_vectors())
        self.net = nn.Sequential(nn.Linear(104+70,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),
                                 nn.Linear(64,2))
        for m in self.net:
            if isinstance(m,nn.Linear):
                nn.init.orthogonal_(m.weight)
                nn.init.zeros_(m.bias)

    def features(self,wrist,top):
        band = wrist.float().mean(-1)
        texture = (band[:,1:]-band[:,:-1]).abs().mean(1)
        spread = band.amax(1)-band.amin(1)
        ink = (self.white-top.float().mean(-1))[:,1:8,1:11].flatten(1)
        return torch.cat([texture/20.,spread/128.,ink/24.],dim=1)

    def logits(self,x):
        return F.normalize(self.net(x),dim=1) @ self.axes.t()

    def forward(self,wrist,top):
        return self.logits(self.features(wrist,top))


def crops(wrist,top):
    for name,rgb in (("wrist",wrist),("overhead",top)):
        if rgb is None or rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:
            raise InvalidView("invalid_"+name)
    w = wrist[258:303,308:360]
    t = top[373:382,220:232]
    if not np.ptp(w,axis=(0,1)).any():
        raise InvalidView("blank_wrist")
    if not np.ptp(t,axis=(0,1)).any():
        raise InvalidView("blank_overhead")
    return w,t


def inputs(wrist,top):
    w,t = crops(wrist,top)
    return torch.from_numpy(w.copy())[None],torch.from_numpy(t.copy())[None]


def wrap(a):
    return (a-MIN_DEG)%360+MIN_DEG


def proposals(first):
    # Use the registered 12-degree optical spacing on both sides of the PPO mode.
    # Resolve camera quantization and near-edge decodes without revisiting a pose.
    return [wrap(first+v) for v in (0,12,-12,24,-24,36,-36,48,-48)]


@torch.inference_mode()
def plan(actor,wrist,top):
    prediction = actor(*inputs(wrist,top))
    return proposals(int(prediction.argmax(1)[0])+MIN_DEG)
