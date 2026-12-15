"""Replay the exported CPU policy and reconstruct its scalar inputs from image tracks and commands."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from .alignment import xy_from_uv


def history(uv, actions, start_mm):
    # Open-loop commands in the same units as the host. These traces use no Z stops.
    estimate = xy_from_uv(uv,start_mm)
    xy = np.zeros(2)
    dz, velocity, width = 0.,0.,1.
    out = []
    for a in actions.astype(np.float64):
        out.append([dz,velocity,width,start_mm+dz,*estimate,*xy])
        velocity += .15*(a[2]-velocity)
        dz += 1.65*velocity
        width += .1*(a[5]-width)
        xy = np.clip(xy+.012*a[:2],-.30,.30)
    return np.array(out,dtype=np.float32)


@torch.inference_mode()
def replay(actor, source):
    # The fixture has a 2 mm commanded handover relative to the planned grasp.
    with np.load(source) as f:
        rgb, crop, addr, uv, cmd, action = (f[k] for k in ("rgb","crop","addr","uv","command","action"))
    reconstructed = history(uv[0],action,2.)
    memory = torch.zeros(1,128)
    predicted = []
    for inputs in zip(rgb,crop,addr,reconstructed):
        a,memory = actor(*(torch.from_numpy(v[None]) for v in inputs),memory)
        predicted.append(a.numpy()[0])
    return dict(steps=len(action),max_feature_error=float(np.max(abs(cmd-reconstructed))),
                max_action_error=float(np.max(abs(action-np.stack(predicted)))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--tips",required=True,choices=["slim"])
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    model = torch.jit.load(str(args.root/"align/actor.pt"),map_location="cpu").eval()
    results = {str(f.parent.relative_to(args.root)): replay(model,f)
               for name in ("vision_align","vision_history") for f in sorted((args.root/name).glob("*/inputs.npz"))}
    with args.out.open("x") as out:
        json.dump(results,out,indent=2)
    print(len(results),sum(r["steps"] for r in results.values()),
          max(r["max_feature_error"] for r in results.values()),max(r["max_action_error"] for r in results.values()))
