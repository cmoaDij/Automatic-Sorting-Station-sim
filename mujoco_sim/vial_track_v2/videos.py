"""Generate native RGB evidence and separate scored overlays after inference."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from vial_rgb_eval_v2.grid import survey

MINT = (168,239,89)
GOLD = (28,206,255)
WHITE = (229,237,245)
SOFT = (194,167,143)
ALERT = (93,117,255)


def heading(canvas, text, xy, color=WHITE, size=.55):
    cv2.putText(canvas,text,xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def marker(frame, center, color, radius):
    u,v = np.rint(center).astype(int)
    cv2.circle(frame,(u,v),radius,(20,22,26),3,cv2.LINE_AA)
    cv2.circle(frame,(u,v),radius,color,2,cv2.LINE_AA)
    cv2.drawMarker(frame,(u,v),color,cv2.MARKER_CROSS,8,1,cv2.LINE_AA)


def stream(file, width):
    return subprocess.Popen(['ffmpeg','-loglevel','error','-n','-f','rawvideo','-pix_fmt','bgr24',
                             '-s',f'{width}x480','-r','30','-i','-','-an','-c:v','libx264',
                             '-threads','1','-preset','veryfast','-crf','18','-pix_fmt','yuv420p',
                             '-movflags','+faststart',str(file)],stdin=subprocess.PIPE)


def render(path, result):
    meta = json.loads((result/'meta.json').read_text())
    src,dst = meta['order']
    images = path/'images'
    frames = {}
    with (result/'frames.csv').open() as f:
        for r in csv.DictReader(f):
            frames.setdefault(int(r['index']),{})[r['task']] = r
    panel = np.zeros((480,960,3),np.uint8)
    panel[:,:] = (39,27,17)
    heading(panel,'WRIST  /  RGB     640 x 480',(666,40),SOFT)
    heading(panel,f'{src}   >   {dst}',(666,84),WHITE,.95)
    heading(panel,'Offline scoring only',(666,437),SOFT)
    heading(panel,'MuJoCo   /   slim   /   30 fps',(666,462),SOFT)
    raw = stream(result/'rgb.mp4',640)
    video = stream(result/'track.mp4',960)
    for item in meta['surveys']:
        frame = panel.copy()
        j = item['view']
        bgr = cv2.imread(str(images/('survey.png' if j==0 else f'survey{j}.png')))
        pred = survey(bgr,j)
        if j==0:
            marker(bgr,pred[src]['uv'],MINT,14)
        marker(bgr,pred[dst]['uv'],GOLD,14)
        frame[:,:640] = bgr
        heading(frame,'SURVEY   /   still image',(666,150))
        heading(frame,src+'   occupied',(666,208),MINT)
        heading(frame,dst+'   '+item['vacancy'],(666,240),GOLD)
        heading(frame,'Cut to archived motion',(666,320),SOFT)
        for _ in range(30):
            video.stdin.write(frame.tobytes())
        cv2.imwrite(str(result/f'survey{j}.jpg'),frame)
    saved = set()
    for i,group in frames.items():
        bgr = cv2.imread(str(images/f'{i:04}.png'))
        raw.stdin.write(bgr.tobytes())
        r = group['held']
        frame = panel.copy()
        heading(frame,f"{float(r['sim_s']):5.2f} s    {r['phase']}",(666,134))
        for role,y,color,title,size in [('held',196,MINT,'Moving cap',18),
                                        ('src',288,GOLD,'Source cell (cap plane)',11),
                                        ('dst',288,GOLD,'Target mouth',11)]:
            if role not in group:
                continue
            m = group[role]
            heading(frame,title,(666,y),color)
            if m['predicted']=='1':
                marker(bgr,[float(m['u']),float(m['v'])],color,size)
                heading(frame,f"{float(m['px']):.2f} px    {float(m['mm']):.3f} mm",(666,y+28))
            else:
                heading(frame,'UNKNOWN   /   reobserve',(666,y+28),ALERT)
            if role=='dst':
                heading(frame,m['clear']+' / 25 clear rays to slot',(666,375),SOFT)
        frame[:,:640] = bgr
        phase = r['phase']
        if phase in ['hold','travel','brake','align','support','dwell'] and phase not in saved:
            cv2.imwrite(str(result/f'{phase}.jpg'),frame)
            saved.add(phase)
        if 'dst' in group and group['dst']['predicted']=='0' and 'lost' not in saved:
            cv2.imwrite(str(result/'lost.jpg'),frame)
            saved.add('lost')
        video.stdin.write(frame.tobytes())
    for writer in (raw,video):
        writer.stdin.close()
        if writer.wait()!=0:
            raise RuntimeError('Failed to encode video')
    for name,count in [('rgb',len(frames)),('track',len(frames)+30*len(meta['surveys']))]:
        file = result/f'{name}.mp4'
        v = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        length = 0
        while v.read()[0]:
            length += 1
        v.release()
        assert length == count, (name,length,count)
        print(file,length,flush=True)


if __name__=='__main__':
    cv2.setNumThreads(1)
    base = Path('runs/track_v2')
    for name in sys.argv[1:]:
        render(base/Path(name).name,base/name)
