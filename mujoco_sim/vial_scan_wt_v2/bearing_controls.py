"""Measure both views' contributions on the untouched inspection and receipt set."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from vial_ppo_stock_v1.episode import save_json
from .bearing import MIN_DEG,plan,proposals
from .vision import InvalidView
from .train_bearing import DEV,optical


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    model = torch.jit.load(str(args.trained),map_location="cpu").eval()
    init = torch.jit.load(str(args.initial),map_location="cpu").eval()
    reads = optical(args.table)[2]
    with np.load(args.data/(DEV+".npz")) as data:
        w,t = [torch.from_numpy(data[k]) for k in ("wrist","top")]
    # A real exposure from the same held pose with the code on the far side.
    hidden = torch.all(w==w[90],dim=(1,2,3))
    back = torch.all(t==t[270],dim=(1,2,3))
    assert not (hidden & back).any()
    i = torch.arange(360)
    reference = model(w,t).argmax(1)
    rows = {}
    for name,network,a,b in (
        ("untrained",init,w,t),
        ("trained",model,w,t),
        ("fixed_wrist",model,w[90:91].expand_as(w),t),
        ("fixed_top",model,w,t[270:271].expand_as(t)),
        ("swap_wrist",model,w.roll(180,dims=0),t),
        ("swap_top",model,w,t.roll(180,dims=0))):
        chosen = network(a,b).argmax(1)
        first = reads[i,chosen]
        seq = torch.tensor([proposals(c+MIN_DEG) for c in chosen.tolist()])-MIN_DEG
        solved = reads[i[:,None],seq].any(1)
        error = ((chosen+MIN_DEG-i)%360-180).abs()
        rows[name] = dict(first=int(first.sum()),within_plan=int(solved.sum()),
            first_when_wrist_hidden=int(first[hidden].sum()),first_when_top_hidden=int(first[back].sum()),
            changed=int((chosen!=reference).sum()),mae=float(error.float().mean()),max_deg=int(error.max()))
    wrist,top = [cv2.cvtColor(cv2.imread(str(args.image/(k+".png"))),cv2.COLOR_BGR2RGB)
                 for k in ("wrist","top")]
    failures = []
    for a,b in ((wrist,None),(None,top),(np.zeros_like(wrist),top),
                (wrist,np.zeros_like(top)),(wrist[:240],top),(wrist,top.astype(np.float32))):
        try:
            plan(model,a,b)
        except InvalidView as exc:
            failures.append(str(exc))
        else:
            raise AssertionError("invalid image accepted")
    result = dict(schema=str(model.forward.schema),source=DEV,measurement="receipt table only",
                  degrees=len(i),wrist_hidden=int(hidden.sum()),top_hidden=int(back.sum()),
                  controls=rows,rejected=failures)
    save_json(args.out,result)
    print(result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("data","trained","initial","image","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--table",nargs="+",type=Path,required=True)
    run(p.parse_args())
