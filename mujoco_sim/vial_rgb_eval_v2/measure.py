"""Offline scoring of visible frames. The observer imports no simulator or judge."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from .grid import fuse, PITCH, survey

DEVELOPMENT = ["centerAB","centerBA","cornerAB","reobserve","edgeAB","edgeBA","cornerKK","cornerKA","cornerBA","innerAB","innerBA","stressAB"]
EXTRA = ["brightBA","darkAB2","rowAB","rowBA"]


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, rows[0].keys())
        table.writeheader()
        table.writerows(rows)


def label(img, msg, pos, color=(255,255,255)):
    for size, ink in [(4, (15,15,15)),(1, color)]:
        cv2.putText(img, msg, pos, cv2.FONT_HERSHEY_SIMPLEX, .52, ink, size, cv2.LINE_AA)


def overlay(bgr, result, source, dest, title, subtitle):
    canvas = bgr.copy()
    for addr, value in result.items():
        if value['uv'] is None:
            continue
        xy = tuple(np.rint(value['uv']).astype(int))
        status = value['state']
        if addr not in [source, dest] and status == 'occupied':
            cv2.circle(canvas, xy, 1, (180,235,255), -1)
            continue
        color = (0,185,255) if status == 'unknown' else (140,255,0) if status == 'occupied' else (255,210,40)
        cv2.circle(canvas, xy, 10, color, 2, cv2.LINE_AA)
        label(canvas, addr+' '+status, (min(xy[0]-12,505),xy[1]-15), color)
    label(canvas,title,(14,383))
    label(canvas,subtitle,(14,411))
    return canvas


def evaluate(scene, strategy, view_id, reports, pred):
    rows = []
    # A fused decision is available at the end of the survey. Evaluate its
    # reference-view pixel and *current* world coordinates as separate metrics.
    end = reports[-1 if view_id == 'fused' else view_id]['labels']
    ref = reports[0 if view_id == 'fused' else view_id]['labels']
    for a,val in pred.items():
        expected = 'occupied' if ref[a]['occupied'] else 'empty'
        point = val['xy']
        error = None if point is None else point - end[a]['xyz_mm'][:2]
        norm = None if point is None else np.linalg.norm(error)
        px = None if point is None else np.linalg.norm(val['uv'] - ref[a]['uv'])
        # Correct address requires both correct content and the correct cell.
        ok = val['state']==expected and norm is not None and norm < PITCH/2
        rows.append(dict(scene=scene, strategy=strategy, view=view_id, address=a, expected=expected,
                         predicted=val['state'], correct=int(ok), x_mm=None if point is None else point[0],
                         y_mm=None if point is None else point[1], error_px=px, error_mm=norm,
                         dx_mm=None if point is None else error[0], dy_mm=None if point is None else error[1]))
    return rows


def summary(rows):
    correct = [r for r in rows if r['correct']]
    r = dict(total=len(rows), correct=len(correct),
             occupied=sum(r['expected']=='occupied' for r in rows),
             occupied_correct=sum(r['expected']=='occupied' for r in correct),
             empty=sum(r['expected']=='empty' for r in rows),
             empty_correct=sum(r['expected']=='empty' for r in correct),
             false_empty=sum(r['expected']=='occupied' and r['predicted']=='empty' for r in rows),
             unknown=sum(r['predicted']=='unknown' for r in rows))
    for key in ('error_px','error_mm'):
        vals = [r[key] for r in correct]
        r[key]=dict(mean=float(np.mean(vals)), p95=float(np.percentile(vals,95)), maximum=float(max(vals)))
    return r


def main(root, out):
    out.mkdir()
    cv2.setNumThreads(1)
    checksum = hashlib.sha256(Path(__file__).with_name('grid.py').read_bytes()).hexdigest()
    scores, timing, paired = [], [], []
    writer = cv2.VideoWriter(str(out/'survey.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 3., (640,480))
    assert writer.isOpened()
    for scene in DEVELOPMENT+EXTRA:
        folder = root/scene
        frames = [cv2.imread(str(folder/f'{i}.png')) for i in range(5)]
        predictions = {}
        for algorithm in ('fixed', 'adaptive'):
            t = perf_counter()
            views = [survey(frame,i,adaptive=algorithm=='adaptive') for i,frame in enumerate(frames)]
            elapsed = perf_counter() - t
            combined = fuse(views)
            timing.append(dict(scene=scene, strategy=algorithm, ms_per_frame=elapsed*200,
                               ms_with_fusion=(perf_counter()-t)*1000))
            predictions[algorithm] = views + [combined]
        judge = json.loads((folder/"judge.json").read_text())
        command = judge["command"]
        source, dest = command['source'], command['empty']
        for algorithm, results in predictions.items():
            for i, pred in enumerate(results):
                scores.extend(evaluate(scene,algorithm,'fused' if i==5 else i,judge['frames'],pred))
        combined = predictions['adaptive'][-1]
        order = dict(scene=scene, source=source, destination=dest, light=command["light"],
                     rack=command['rack'], pose=command['pose'])
        for name,addr in [('pick',source),('place',dest)]:
            val=combined[addr]
            order[name+'_state']=val['state']
            for j,axis in enumerate('xy'):
                point=val['xy'][j]
                order[f'{name}_{axis}_mm']=point
                order[f'{name}_d{axis}_mm']=point-judge['frames'][-1]['labels'][addr]['xyz_mm'][j]
        paired.append(order)
        for i, pred in enumerate(predictions['adaptive']):
            note = ['common view','left tilt','right tilt','rack A recheck','rack B recheck','fused on first image'][i]
            subtitle = 'Green: occupied     Cyan: empty     Amber: unresolved'
            img = overlay(frames[i%5],pred,source,dest,f'{scene}   {source} to {dest}   |   {note}',subtitle)
            if i==5:
                assert cv2.imwrite(str(out/f'{scene}.png'),img)
            for _ in range(2 if i<5 else 3):
                writer.write(img)
    writer.release()
    write_csv(out/'cells.csv',scores)
    write_csv(out/'timing.csv',timing)
    write_csv(out/'pairs.csv',paired)
    agg = dict(opencv=cv2.__version__, grid_sha256=checksum, groups={})
    for name, subset in [('all',DEVELOPMENT+EXTRA),('extra',EXTRA)]:
        for method in ['fixed','adaptive']:
            for v in [0,'fused']:
                rows = [r for r in scores if r['scene'] in subset and r['strategy']==method and r['view']==v]
                agg['groups'][f'{name}_{method}_{v}']=summary(rows)
    for col in ['ms_per_frame','ms_with_fusion']:
        agg[col]=float(np.mean([r[col] for r in timing if r['strategy']=='adaptive']))
    (out/'summary.json').write_text(json.dumps(agg,indent=2))
    for i in range(3):
        assert (root/'pilot1'/f'{i}.png').read_bytes()==(root/'swap'/f'{i}.png').read_bytes()
    fail = cv2.VideoWriter(str(out/'failures.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),2.,(640,480))
    assert fail.isOpened()
    for folder, src, dest, reason in [('corner','BF6','AA1','Wall hides vacancy: initial red vote was wrong'),
                                      ('stressAB','AA1','BC5','High exposure: fixed threshold lost registration')]:
        for i in range(3):
            raw = cv2.imread(str(root/folder/f'{i}.png'))
            pred = survey(raw,i,adaptive=False)
            img = overlay(raw,pred,src,dest,reason,f'View {i+1}   {src} to {dest}   |   abstain and reobserve')
            for _ in range(2):
                fail.write(img)
    reset = cv2.imread(str(root/'reproduction'/'0.png'))
    label(reset,'darkAB: reset stopped at tick 0, no motion',(14,385))
    label(reset,'BE5 missing floor support | still held for review',(14,415))
    for _ in range(6):
        fail.write(reset)
    fail.release()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    main(args.root,args.output)
