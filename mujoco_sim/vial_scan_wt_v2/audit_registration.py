"""Replay registration, proposals and input failure cases on recorded RGB pairs."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from vial_ppo_stock_v1.episode import save_json
from .bearing import crops
from .registered import plan
from .vision import InvalidView


@torch.inference_mode()
def verify(args):
    model = torch.jit.load(str(args.scanner),map_location="cpu").eval()
    offsets = [(0,0),(-1,0),(1,0),(0,-1),(0,1),(-4,-4),(4,-4),(-4,4),(4,4)]
    counts = np.zeros((len(offsets),2),np.int64)
    records = []
    with (args.suite/"orders.csv").open() as stream:
        orders = list(csv.DictReader(stream))
    for item in orders:
        folder = args.suite/(item["source"]+"_"+item["destination"])
        wrist,top = (cv2.cvtColor(cv2.imread(str(folder/f"{k}.png")),cv2.COLOR_BGR2RGB) for k in ("wrist","top"))
        s = json.loads((folder/"report.json").read_text())["scan"]
        assert plan(model,wrist,top)==s["proposals"]
        w,c = crops(wrist,top)
        t = torch.from_numpy(np.stack([top[362+y:389+y,214+x:238+x] for x,y in offsets]))
        aligned = model.patch(t)
        predictions = model(torch.from_numpy(w.copy())[None].expand(len(t),-1,-1,-1),t)
        same = (aligned==torch.from_numpy(c.copy())).flatten(1).all(1)
        equal = predictions.argmax(1)==predictions[0].argmax()
        counts[:,0] += same.numpy()
        counts[:,1] += equal.numpy()
        records.append(dict(order=folder.name,xy=model.locate(t[:1])[0].tolist(),
                            all_offsets_match=bool(equal.all())))
    failures = []
    blank = np.zeros_like(top)
    blank[:,:,0] = 128
    for a,b in ((None,top),(wrist,None),(np.zeros_like(wrist),top),(wrist,np.zeros_like(top)),
                (wrist[:200],top),(wrist,top.astype(np.float32)),(blank,top),(wrist,blank)):
        try:
            plan(model,a,b)
        except InvalidView as exc:
            failures.append(str(exc))
        else:
            raise AssertionError("Invalid frame was accepted")
    result = dict(orders=len(orders),schema=str(model.forward.schema),rejected=failures,
                  offsets=[dict(dx=x,dy=y,original_patch=n,same_heading=m)
                           for (x,y),(n,m) in zip(offsets,counts,strict=True)])
    save_json(args.out,dict(summary=result,rows=records))
    print(result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("suite","scanner","out"):
        p.add_argument("--"+name,type=Path,required=True)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    verify(p.parse_args())
