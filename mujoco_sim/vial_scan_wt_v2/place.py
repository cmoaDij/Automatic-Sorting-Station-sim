"""Post-scan Place adaptation conditioned on the arm's own turn commands."""
import torch
from torch import nn


def travel_fraction(commands):
    """Total issued wrist motion in units of a full out-and-back sweep."""
    previous = total = 0.
    for offset in commands:
        total += abs(offset-previous)
        previous = offset
    return (total+abs(previous))/720.


class PlaceActor(nn.Module):
    """Keep the frozen recurrent head and learn an arc-dependent alignment term."""

    def __init__(self, base, shift):
        super().__init__()
        self.base = base
        self.register_buffer("shift",shift.detach().clone())

    def forward(self,rgb,crop,addr,command,hidden,arc):
        state = self.base.gru(self.base.encode(rgb,crop,addr),hidden)
        mean = self.base.mean(state,command)
        return (mean+arc.square()*self.shift).tanh(),state
