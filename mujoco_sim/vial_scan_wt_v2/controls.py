"""Replay input interventions without a simulator, robot, or device connection."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .policy import Search,InvalidView,HOME,N,inputs
from .vision import OFFSETS


def pair(folder,i):
    return tuple(cv2.cvtColor(cv2.imread(str(folder/f"{v}_{i:02d}.png")),cv2.COLOR_BGR2RGB)
                 for v in ("wrist","top"))


def replay(actor,folder):
    record = json.loads((folder/"report.json").read_text())
    trace = record["scan"]["samples"]
    policy = Search(actor)
    seen = set()
    for i,sample in enumerate(trace):
        pose,proposal = policy.observe(*pair(folder,i))
        assert pose==sample["observed_offset_deg"] and pose not in seen
        seen.add(pose)
        assert proposal==sample["proposed_offset_deg"]
        if "commanded_offset_deg" in sample:
            assert sample["commanded_offset_deg"]==proposal
            assert sample["decoded"] is None
        else:
            assert i==len(trace)-1
    return len(trace)


@torch.inference_mode()
def controls(actor,hidden,visible,wrong):
    report = {"schema":str(actor.forward.schema)}
    report["replayed"] = {str(f):replay(actor,f) for f in (hidden,visible,wrong)}
    w0,t0 = pair(hidden,0)
    _,t1 = pair(hidden,1)
    wv,_ = pair(visible,0)
    tests = ((None,t0,"invalid_wrist"),(w0,None,"invalid_overhead"),
             (w0,np.zeros_like(t0),"blank_overhead"),(np.zeros_like(w0),t0,"blank_wrist"),
             (w0,t1,"overhead_pose_disagrees_with_command"))
    rejected = []
    for a,b,expected in tests:
        try:
            Search(actor).observe(a,b)
        except InvalidView as exc:
            assert str(exc)==expected
            rejected.append(str(exc))
        else:
            raise AssertionError(expected)
    report["rejected"] = rejected
    before = Search(actor).observe(w0,t0)
    swapped = Search(actor).observe(wv,t0)
    assert before[0]==swapped[0]==0 and before[1]!=swapped[1]
    report["wrist_swap_same_top"] = [before[1],swapped[1]]
    z = torch.zeros(1,N,dtype=torch.bool)
    # Hold visited memory fixed, with both poses masked, to isolate the top view
    # from the no-repeat mask. Apply each reference to the same hidden wrist.
    z[0,HOME] = True
    z[0,OFFSETS.index(before[1])] = True
    logits,p,_ = actor(*inputs(w0,t0),z)
    other,q,_ = actor(*inputs(w0,t1),z)
    assert int(p)!=int(q)
    report["overhead_swap_same_wrist"] = dict(
        pose=[OFFSETS[int(p)],OFFSETS[int(q)]],
        target=[OFFSETS[int(logits.argmax())],OFFSETS[int(other.argmax())]],
        max_logit_change=float((other-logits).abs().max()))
    assert not torch.equal(other,logits)
    mistaken = json.loads((wrong/"report.json").read_text())
    assert mistaken["failure"]=="wrong_payload" and not mistaken["completed"]
    assert "place_start" not in mistaken
    return report


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("actor","hidden","visible","wrong","out"):
        p.add_argument("--"+name,required=True,type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    actor = torch.jit.load(str(args.actor),map_location="cpu").eval()
    info = controls(actor,args.hidden,args.visible,args.wrong)
    print(info)
    with args.out.open("x") as handle:
        json.dump(info,handle,indent=2)
