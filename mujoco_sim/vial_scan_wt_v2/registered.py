"""Locate a held tube by its visible outline before cropping the top print."""
import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import torch
from torch import nn
import torch.nn.functional as F

from vial_ppo_stock_v1.episode import save_json
from .bearing import MIN_DEG,crops,proposals


class RegisteredBearing(nn.Module):
    """Use a settled training image for local zero-mean normalized correlation."""

    def __init__(self,base,reference):
        super().__init__()
        self.base = base
        ref = reference.float().mean(-1).flatten()
        self.register_buffer("reference",F.normalize(ref-ref.mean(),dim=0))

    @torch.jit.export
    def locate(self,top):
        # 19 x 16 template on a 27 x 24 view. Search four pixels on either side.
        x = top.float().mean(-1).unsqueeze(1)
        patches = F.unfold(x,(19,16))
        unit = F.normalize(patches-patches.mean(1,keepdim=True),dim=1)
        pos = (unit*self.reference[None,:,None]).sum(1).argmax(1)
        return torch.stack([pos%9-4,pos//9-4],dim=1)

    @torch.jit.export
    def patch(self,top):
        xy = self.locate(top)
        y = xy[:,1,None,None]+11+torch.arange(9,device=top.device)[None,:,None]
        x = xy[:,0,None,None]+6+torch.arange(12,device=top.device)[None,None,:]
        b = torch.arange(top.size(0),device=top.device)[:,None,None]
        return top[b,y,x]

    def forward(self,wrist,top):
        return self.base(wrist,self.patch(top))


def context(top):
    return top[362:389,214:238]


@torch.inference_mode()
def plan(actor,wrist,top):
    patch,_ = crops(wrist,top)
    w = torch.from_numpy(patch.copy())[None]
    t = torch.from_numpy(context(top).copy())[None]
    prediction = actor(w,t)
    return proposals(int(prediction.argmax(1)[0])+MIN_DEG)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("actor","reference","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir()
    rgb = cv2.cvtColor(cv2.imread(str(args.reference)),cv2.COLOR_BGR2RGB)
    template = torch.from_numpy(context(rgb)[4:-4,4:-4].copy())
    base = torch.jit.load(str(args.actor),map_location="cpu").eval()
    wrapped = torch.jit.script(RegisteredBearing(base,template).eval())
    out = args.out/"actor.pt"
    torch.jit.save(wrapped,str(out))
    info = dict(inputs={str(f):sha256(f.read_bytes()).hexdigest() for f in (args.actor,args.reference)},
                export=sha256(out.read_bytes()).hexdigest(),schema=str(wrapped.forward.schema))
    save_json(args.out/"manifest.json",info)
    print(info)
