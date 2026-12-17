"""Check actor-only offline replay, recurrent resets, and paired visual interventions."""
import argparse
from pathlib import Path

import numpy as np
import torch
from .episode import save_json


@torch.inference_mode()
def replay(net, dataset, device):
    # Independent columns use identical command histories and start memory.
    n = 6
    h = torch.zeros(n,128,device=device)
    preds = []
    for rgb,crop,addr,cmd in zip(*(dataset[k] for k in ("rgb","crop","addr","command")),strict=True):
        full,local,key,history = [torch.as_tensor(np.repeat(x[None],n,axis=0),device=device)
                                  for x in (rgb,crop,addr,cmd)]
        full[1,:,:,3:] = 0
        full[2,:,:,:3] = 0
        local[2] = 0
        full[3] = 0
        local[3] = 0
        key[4] = key[4].roll(3)
        local[5] = 0
        a,h = net(full,local,key,history,h)
        preds.append(a.cpu().numpy())
    return np.stack(preds)


def audit(path,samples):
    model = torch.jit.load(str(path),map_location="cpu").eval()
    device = torch.jit.load(str(path),map_location="cuda").eval()
    cpu = replay(model,samples,"cpu")
    gpu = replay(device,samples,"cuda")
    result = dict(schema=str(model.forward.schema),steps=len(cpu),
                  cpu_vs_logged_max=np.max(abs(cpu[:,0]-samples["action"])),
                  gpu_vs_cpu_max=np.max(abs(cpu-gpu)),interventions={})
    for col,name in enumerate(["black_side","black_wrist","black_both","reversed_order","black_crop"],1):
        diff = abs(cpu[:,col]-cpu[:,0])
        result["interventions"][name] = dict(max_delta=diff.max(),mean_delta=diff.mean(),
                                             peak_per_axis=diff.max(axis=0))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--pick",type=Path,required=True)
    p.add_argument("--place",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("recording",type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    results = {}
    for task,path in (("pick",args.pick),("place",args.place)):
        with np.load(args.recording/f"{task}.npz") as data:
            results[task] = audit(path, data)
        print(task,results[task])
    save_json(args.out,results)
