"""Replay just the moving cap with reduced background in its LK support."""
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .tracker import CapFlow
from .evaluate import error


class NarrowFlow(CapFlow):
    # The old 21x21 window extends beyond the visible cap near a finger.
    window = 17


def test(root,result):
    folder = root / result
    name = folder.name
    source = root/name
    labels = [json.loads(s) for s in (source/'judge.jsonl').read_text().splitlines()][1:]
    with (folder/'frames.csv').open() as f:
        old = [r for r in csv.DictReader(f) if r['task']=='held']
    output = []
    for row,label in zip(old,labels,strict=True):
        bgr = cv2.imread(str(source/'images'/label['image']))
        start = time.perf_counter()
        if label['index']==0:
            # The initializer is identical to the recorded first RGB-only grid estimate.
            center = np.array([float(row['u']),float(row['v'])])
            flow = NarrowFlow(center,bgr)
        else:
            center = flow.update(bgr)
        ms = (time.perf_counter()-start)*1e3
        output.append(dict(index=row['index'],phase=row['phase'],old_mm=row['mm'],ms=ms,
                           **error(center,label['held'])))
    with (folder/'narrow.csv').open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=output[0])
        w.writeheader()
        w.writerows(output)
    print(name,len(output),sum(r['correct'] for r in output),
          np.percentile([r['mm'] for r in output if r['mm']!=''],[50,95,100]),flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    for arg in sys.argv[1:]:
        test(Path('runs/track_v2'),arg)
