"""Create unmodified wrist images and a separate, offline-only metric file."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import cv2
import mujoco as mj
import numpy as np

from vial_task.model import SCENE, inputs, model_for


SURVEY = [0.07224205725396365, 1.3273186903478613, -1.624099035166401,
          1.416205531702202, 0.0306607116688584, 0.05353626748475748, .0042, -.0042]
SIDE_VIEWS = [
    [.4207784957635393,1.419335975882126,-1.708069091712754,1.4443732519396073,
     .20530836505057304,.35769031818516017,.0042,-.0042],
    [-.29752997410453647,1.368224908731686,-1.6709646348858105,1.442650613516162,
     -.1573106993174282,-.26601707469652847,.0042,-.0042],
]


def calibration(c):
    f = 480 * c.frustum_near / (c.frustum_top - c.frustum_bottom)
    return np.array([[f, 0, 320 - f * c.frustum_center / c.frustum_near],
                     [0, f, f * c.frustum_top / c.frustum_near], [0, 0, 1]])


def label(scene, model, data, xyz):
    """Project into pixel-edge coordinates. Check occlusion starting at the near plane."""
    cam = mj.mjv_averageCamera(*scene.camera)
    matrix = calibration(cam) @ np.stack([np.cross(cam.forward, cam.up), -cam.up, cam.forward])
    row = {}
    for key, point in xyz.items():
        uvw = matrix @ (point - cam.pos)
        uv = uvw[:2] / uvw[2]
        plane = np.column_stack((matrix[:, :2] * .001, uvw))
        row[key] = dict(uv=uv.tolist(), plane=plane.tolist())
        if key == 'dst' and uvw[2] > cam.frustum_near and np.all((uv > 0) & (uv < [640,480])):
            hits = Counter()
            for i in (-5, -2.5, 0, 2.5, 5):
                for j in (-5, -2.5, 0, 2.5, 5):
                    ray = point + np.array([i, j, 0]) * .001 - cam.pos
                    start = cam.pos + ray * (cam.frustum_near / (cam.forward @ ray))
                    vec = ray + cam.pos - start
                    dist = np.linalg.norm(vec)
                    gid = np.zeros(1, np.int32)
                    t = mj.mj_ray(model, data, start, vec/dist, np.array([1,1,1,0,0,0], np.uint8),
                                  1, -1, gid)
                    name = model.geom(gid[0]).name if 0 <= t < dist else 'clear'
                    hits[name] += 1
            row['rays'] = hits
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('order')
    ap.add_argument('output', type=Path)
    ap.add_argument('--tips', choices=('slim',), required=True)
    ap.add_argument('--probe', action='store_true')
    a = ap.parse_args()
    cv2.setNumThreads(1)
    folder = Path('runs/m2_v1_200.U82ZEUfH/v1') / (a.order + '_n') / 'result'
    r = json.loads((folder/'report.json').read_text())
    assert (r['success'] and r['inputs'] == inputs(a.tips) and r['tips'] == a.tips
            and r['stock'] == 'dense' and r['destination'] == a.order and not any(r['warnings']))
    trace = json.loads((folder/'trace.json').read_text())
    q = np.load(folder/'states.npz')['qpos']
    model, key = model_for('dense', visual=True, tips=a.tips)
    d = mj.MjData(model)
    assert len(trace) == len(q) and model.nq == q.shape[1] and r['observation_hz'] == 30
    info = json.loads((SCENE/'station.json').read_text())
    src = np.array(info['slots'][r['source']]) + [0,0,info['geometry']['rack']['tube_top_m']]
    dst = np.array(info['slots'][a.order])
    a.output.mkdir()
    images = a.output/'images'
    images.mkdir()
    meta = dict(path=str(folder), version=mj.__version__, render_key=key, inputs=inputs(a.tips),
                camera='wrist', resolution=[640,480], fps=30, survey_q=SURVEY, side_q=SIDE_VIEWS,
                order=[r['source'], r['destination']], commanded=r['approach'],
                files={p.name:sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()},
                hypothesis='Can observed neighboring caps locate an occluded empty address after a turn?',
                probe=a.probe)
    (a.output/'inputs.json').write_text(json.dumps(meta, indent=2))
    with mj.Renderer(model, 480, 640, max_geom=3500) as render, (a.output/'judge.jsonl').open('x') as judge:
        for j, pose in enumerate(SIDE_VIEWS, start=3):
            d.qpos[:] = q[0]
            d.qpos[:8] = pose
            mj.mj_forward(model,d)
            render.update_scene(d, camera='wrist')
            assert cv2.imwrite(str(images/f'survey{j}.png'), cv2.cvtColor(render.render(), cv2.COLOR_RGB2BGR))
        for i in range(-1, len(q)):
            t = trace[max(0, i)]
            if a.probe and i >= 0 and i+1 < len(q) and trace[i+1]['phase'] == t['phase']:
                continue
            d.qpos[:] = q[max(0,i)]
            if i < 0:
                d.qpos[:8] = SURVEY
            mj.mj_forward(model,d)
            render.update_scene(d, camera='wrist')
            rgb = render.render()
            name = 'survey.png' if i < 0 else f'{i:04}.png'
            assert cv2.imwrite(str(images/name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_PNG_COMPRESSION, 1])
            cap = np.array(t['bottom_m']) + np.array(t['axis']) * info['height']
            gt = label(render.scene, model, d, dict(src=src, dst=dst, held=cap))
            item = dict(index=i, phase=t['phase'] if i>=0 else 'survey',
                        tick=t['step'], sim_s=t['time_s'], image=name, **gt)
            print(json.dumps(item), file=judge, flush=True)
            if i == 0 or a.probe:
                print(name, item['phase'], np.round(gt['src']['uv'],1), np.round(gt['dst']['uv'],1),
                      gt.get('rays'), flush=True)
            if i < 0:
                print('calibration', calibration(mj.mjv_averageCamera(*render.scene.camera)), flush=True)
    print('complete', a.order, flush=True)


if __name__ == '__main__':
    main()
