"""Repeat only the survey with the latest common-view detector."""
from pathlib import Path
import json
from hashlib import sha256
import cv2
from vial_rgb_eval_v2.grid import survey

root = Path('runs/track_v2')
results = dict(sha256=sha256(Path('vial_rgb_eval_v2/grid.py').read_bytes()).hexdigest())
cv2.setNumThreads(1)
for name in ('AF5','BF6','AK10','BK10','AF1','BF1'):
    folder = root/name
    src,dst = json.loads((folder/'inputs.json').read_text())['order']
    first = survey(cv2.imread(str(folder/'images/survey.png')))
    item = dict(src=first[src]['state'],dst=first[dst]['state'])
    if item['dst']=='unknown':
        j = 3 if dst.startswith('A') else 4
        item['recheck'] = survey(cv2.imread(str(folder/'images'/f'survey{j}.png')),frame=j)[dst]['state']
    results[name] = item
print(json.dumps(results,indent=2))
with (root/'survey_check.json').open('x') as f:
    json.dump(results,f,indent=2)
