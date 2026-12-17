"""Offline prediction from two RGB files. This program has no device interface."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def rgb(path):
    with Image.open(path) as image:
        if image.mode!="RGB":
            raise ValueError(f"Expected an RGB image at {path}, got {image.mode}")
        return torch.from_numpy(np.array(image))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wrist",type=Path)
    p.add_argument("overhead",type=Path)
    p.add_argument("--model",type=Path,default=Path(__file__).with_name("scan_rgb.pt"))
    args = p.parse_args()
    torch.set_num_threads(1)
    actor = torch.jit.load(str(args.model),map_location="cpu").eval()
    with torch.inference_mode():
        offsets = actor(rgb(args.wrist),rgb(args.overhead)).tolist()
    print(json.dumps(dict(first_relative_j6_deg=offsets[0],precomputed_offsets_deg=offsets)))
