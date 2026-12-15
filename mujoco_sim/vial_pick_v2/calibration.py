"""Offline sensitivity of the common wrist view, with perfect pixels as a control."""
from pathlib import Path
import json
import sys

import numpy as np

from .design import case, SITES, write


def calibrated_cases(frame):
    K = np.asarray(frame["K"])
    pos, axes = np.array(frame["eye_mm"]), np.array(frame["axes"])
    for src in SITES:
        # Use the cap plane for all probes. BF6 is empty in this survey, so use
        # the same nominal cap height there for the reverse-order control.
        xyz = np.array(frame["labels"][src]["xyz_mm"])
        xyz[2] = frame["labels"]["AF5"]["xyz_mm"][2]
        px = K @ (axes.T @ (xyz-pos))
        px /= px[2]
        for mode, i, j, unsigned in (("cx",0,2,.25), ("cy",1,2,.25), ("fx",0,0,K[0,0]*.001)):
            for sign in (-1,1):
                measured = K.copy()
                measured[i,j] += sign*unsigned
                ray = axes @ np.linalg.solve(measured, px)
                point = pos + (xyz[2]-pos[2]) * ray/ray[2]
                yield case(src, mode, sign, (point-xyz)[:2])


if __name__ == "__main__":
    frame = json.loads(Path("runs/rgb_eval_v2/pilot1/judge.json").read_text())["frames"][0]
    write(Path(sys.argv[1]), calibrated_cases(frame))
