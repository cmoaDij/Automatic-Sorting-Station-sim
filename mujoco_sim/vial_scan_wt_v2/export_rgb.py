"""Export the exact scanner plan as one TorchScript module on two full RGB frames."""
import argparse
import json
from pathlib import Path

import cv2
import torch
from torch import nn

from .bearing import MIN_DEG,proposals


class FullRGB(nn.Module):
    def __init__(self,registered):
        super().__init__()
        self.registered = registered
        self.minimum = MIN_DEG
        self.register_buffer("offsets",torch.tensor(proposals(0),dtype=torch.long))

    def forward(self,wrist,overhead):
        if wrist.dtype!=torch.uint8 or wrist.shape!=[480,640,3]:
            raise ValueError("Expected 480 x 640 x 3 wrist uint8 RGB")
        if overhead.dtype!=torch.uint8 or overhead.shape!=[480,640,3]:
            raise ValueError("Expected 480 x 640 x 3 overhead uint8 RGB")
        w = wrist[258:303,308:360]
        t = overhead[373:382,220:232]
        if not (w!=w[0,0]).any():
            raise ValueError("Empty wrist region")
        if not (t!=t[0,0]).any():
            raise ValueError("Empty overhead region")
        context = overhead[362:389,214:238]
        logits = self.registered(w[None],context[None])
        return (logits.argmax(1)[0]+self.offsets)%360+self.minimum


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    args.out.mkdir()
    actor = torch.jit.load(str(args.actor),map_location="cpu").eval()
    output = args.out/"scan_rgb.pt"
    torch.jit.save(torch.jit.script(FullRGB(actor).eval()),str(output))
    model = torch.jit.load(str(output),map_location="cpu").eval()
    examples = sorted(args.suite.glob("*_*/report.json"))
    for f in examples:
        expected = json.loads(f.read_text())["scan"]["proposals"]
        frames = [torch.from_numpy(cv2.cvtColor(cv2.imread(str(f.parent/(k+".png"))),cv2.COLOR_BGR2RGB))
                  for k in ("wrist","top")]
        assert model(*frames).tolist()==expected,f
    assert len(examples)==140
    wrist,top = frames
    uniform = torch.zeros_like(wrist)
    uniform[:,:,0] = 200
    invalid = [(wrist[:250],top),(wrist,top[:240]),(wrist.float(),top),(wrist,top.float()),
               (uniform,top),(wrist,uniform)]
    for pair in invalid:
        try:
            model(*pair)
        except torch.jit.Error as e:
            if "ValueError" not in str(e):
                raise
        else:
            raise AssertionError("Accepted invalid frames")
    result = dict(orders=len(examples),all_proposals_matched=True,invalid_rejected=len(invalid),
                  schema=str(model.forward.schema))
    print(result)
    with (args.out/"verified.json").open("x") as file:
        json.dump(result,file,indent=2)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("actor","suite","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
