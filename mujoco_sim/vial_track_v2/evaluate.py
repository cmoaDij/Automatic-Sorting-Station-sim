"""Evaluate local RGB skills on archived motion. Offline labels never enter tracker.py."""
import argparse
import csv
import json
import time
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from vial_rgb_eval_v2.grid import PITCH, survey
from .tracker import Address, CapFlow


def error(uv, label):
    if uv is None:
        return dict(u='',v='',dx_mm='',dy_mm='',px='',mm='',correct=0)
    p = np.array(uv) + .5
    dp = p - label['uv']
    h = np.linalg.solve(label['plane'],np.r_[p,1.])
    xy = h[:2]/h[2]
    return dict(u=uv[0],v=uv[1],dx_mm=xy[0],dy_mm=xy[1],px=np.linalg.norm(dp),
                mm=np.linalg.norm(xy),correct=int((np.abs(xy)<PITCH/2).all()))


def predict(path, order, headings, images, start, end):
    """Two clips use their respective programmed headings. No solver state supplied."""
    src,dst = order
    before = time.perf_counter()
    observations = survey(cv2.imread(str(path/'survey.png')))
    source, vacancy = observations[src], observations[dst]
    surveys = [dict(view=0,source=source['state'],vacancy=vacancy['state'])]
    if vacancy['state']=='unknown':
        j = 3 if dst.startswith('A') else 4
        vacancy = survey(cv2.imread(str(path/f'survey{j}.png')), frame=j)[dst]
        surveys.append(dict(view=j,vacancy=vacancy['state']))
    ms = (time.perf_counter()-before)*1e3
    result = dict(surveys=surveys, survey_ms=ms, source=source['state'], vacancy=vacancy['state'])
    if source['state']!='occupied' or vacancy['state']!='empty':
        return result,[]
    pick = Address(src,headings[0],0)
    place = Address(dst,headings[1],15)
    flow = None
    outputs = []
    for i,image in enumerate(images):
        img = cv2.imread(str(path/image))
        if i <= end or i >= start:
            observer = pick if i <= end else place
            t = time.perf_counter()
            uv,raw,n = observer.update(img)
            outputs.append((i,'src' if i <= end else 'dst',uv,raw,n,(time.perf_counter()-t)*1e3))
        t = time.perf_counter()
        if i == 0 and uv is not None:
            flow = CapFlow(uv,img)
            center = uv
        elif flow is not None:
            center = flow.update(img)
        else:
            center = None
        outputs.append((i,'held',center,None,0,(time.perf_counter()-t)*1e3))
    return result,outputs


def run(folder, dest):
    labels = [json.loads(l) for l in (folder/'judge.jsonl').read_text().splitlines()][1:]
    meta = json.loads((folder/'inputs.json').read_text())
    src,dst = meta['order']
    yaw = meta['commanded']['yaw_deg']
    headings = (yaw,yaw+meta['commanded']['turn_deg'])
    # Offline clip cuts define the local tests. The moving tube is tracked across both cuts.
    start = next(i for i,r in enumerate(labels) if r['phase']=='brake')
    end = max(i for i,r in enumerate(labels) if r['phase']=='rise')
    survey_record,tracks = predict(folder/'images', (src,dst), headings,
                                   [r['image'] for r in labels], start, end)
    out = dest / dst
    out.mkdir()
    provenance = dict(meta, **survey_record, post_turn_clip=start, pre_turn_last=end)
    provenance['code'] = {p.name:sha256(p.read_bytes()).hexdigest()
                         for p in [Path(__file__), Path(__file__).with_name('tracker.py'),
                                   Path('vial_rgb_eval_v2/grid.py')]}
    (out/'meta.json').write_text(json.dumps(provenance, indent=2))
    print(src,dst,survey_record,flush=True)
    if not tracks:
        return
    records = []
    for i,key,uv,raw,count,ms in tracks:
        item = labels[i]
        hits = item.get('rays',{})
        row = dict(source=src,destination=dst,index=i,tick=item['tick'],sim_s=item['sim_s'],
                   phase=item['phase'],task=key,ms=ms,support_caps=count,
                   clear=hits.get('clear',0) if hits else '',
                   carried=sum(v for k,v in hits.items() if k.startswith('tube0_')),
                   gripper=sum(v for k,v in hits.items() if 'Finger' in k),
                   predicted=int(uv is not None),raw_mm=error(raw,item[key])['mm'],
                   **error(uv,item[key]))
        records.append(row)
    with (out/'frames.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for key in ('src','held','dst'):
        group = [r for r in records if r['task']==key]
        good = [r for r in group if r['predicted']]
        wrong = [r for r in good if not r['correct']]
        print(key,len(group),len(good),len(wrong),[(r['index'],r['phase']) for r in wrong[:2]],
              np.percentile([r['mm'] for r in good],[50,95,100]) if good else None,flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dest',type=Path)
    ap.add_argument('folders',nargs='+',type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    args.dest.mkdir()
    for entry in args.folders:
        run(entry,args.dest)
