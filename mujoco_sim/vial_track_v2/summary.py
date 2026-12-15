"""Summarize decoded local trajectory evidence with unresolved frames retained."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import cv2


def summary(rows):
    tested = [r for r in rows if int(r['predicted'])]
    result = {'frames':len(rows),'correct':sum(int(r['correct']) for r in rows),
              'unknown':len(rows)-len(tested)}
    for field in ('ms','px','mm','raw_mm','dx_mm','dy_mm'):
        data = [float(r[field]) for r in rows if r[field]]
        if data:
            result[field] = dict(zip(('median','p95','max'), np.percentile(data,[50,95,100]).tolist()))
            result[field]['mean'] = np.mean(data)
    return result


def main(root):
    all_rows = []
    records = {}
    for name in ('BF6','AF5','BF1','AF1','BK10','AK10'):
        run = root/name
        meta = json.loads((run/'meta.json').read_text())
        rows = list(csv.DictReader((run/'frames.csv').open()))
        all_rows.extend(rows)
        by_task = {key:[r for r in rows if r['task']==key] for key in ('src','held','dst')}
        count = len(by_task['held'])
        for label,expected in [('rgb',count),('track',count+len(meta['surveys'])*30)]:
            cap = cv2.VideoCapture(str(run/(label+'.mp4')))
            decoded = 0
            while cap.read()[0]:
                decoded += 1
            cap.release()
            assert expected==decoded,(name,label,decoded,expected)
        records[name] = dict(views=meta['surveys'],survey_ms=meta['survey_ms'],
                             first_after_turn=by_task['dst'][0],
                             **{k:summary(v) for k,v in by_task.items()})
    groups = {name:[r for r in all_rows if r['task']==name] for name in ('src','dst','held')}
    dst = groups['dst']
    groups.update(
        travel=[r for r in groups['held'] if r['phase']=='travel'],
        first_after_turn=[v['first_after_turn'] for v in records.values()],
        zero_clear=[r for r in dst if r['clear']=='0'],
        finger=[r for r in dst if int(r['gripper'])],
        payload=[r for r in dst if int(r['carried'])],
        contact_approach=[r for r in dst if r['phase'] in ('entry','align','insert','fine','seat','support')])
    data = dict(summary={name:summary(v) for name,v in groups.items()},orders=records)
    with (root/'summary.json').open('x') as f:
        json.dump(data,f,indent=2)
    print(json.dumps(data['summary'],indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]))
