"""Deployment head for learned J6 stepping, using reader RGB and issued commands."""
import torch
from torch import nn

from .scan_pixels import BINS

STEPS = (-130,-90,-65,-48,-32,-20,-12,-6,-3,3,6,12,20,32,48,65,90,130,180)
HORIZON = 8
INPUTS = 3+BINS+4


def targets(offset,turns):
    # Neutral J6 is -49.88 degrees at the calibrated reader pose.
    # These 360 integer offsets are the in-limit representatives of each angle.
    return (offset[:,None]+turns+130).remainder(360)-130


def observation(features,offset,last,k):
    command = offset.float()*0.017453292519943295
    history = torch.stack([command.sin(),command.cos(),last.float()/180,
                           torch.full_like(command,k/HORIZON)],dim=1)
    return torch.cat((features,history),dim=1)


class ScanActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("gain",torch.tensor([2.,.4,.5]+[4.]*BINS+[1.]*4))
        self.net = nn.Sequential(nn.Linear(INPUTS,96),nn.Tanh(),nn.Linear(96,64),
                                 nn.Tanh(),nn.Linear(64,len(STEPS)))
        for layer in self.net:
            if isinstance(layer,nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=1.414)
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.net[-1].weight,gain=.01)

    def forward(self,inputs,blocked):
        return self.net(inputs*self.gain).masked_fill(blocked,-1e8)


class Search:
    """No sensor other than reader RGB. Mask commands that already failed to decode."""
    def __init__(self,actor):
        self.actor = actor
        self.turns = torch.tensor(STEPS)
        self.issued = [0]
        self.last = 0

    @torch.inference_mode()
    def choose(self,features):
        k = len(self.issued)-1
        offset = torch.tensor(self.issued[-1:])
        candidates = targets(offset,self.turns)
        blocked = torch.isin(candidates,torch.tensor(self.issued))
        x = observation(torch.from_numpy(features)[None],offset,torch.tensor([self.last]),k)
        index = int(self.actor(x,blocked).argmax())
        self.last = STEPS[index]
        selected = int(candidates[0,index])
        self.issued.append(selected)
        return selected
