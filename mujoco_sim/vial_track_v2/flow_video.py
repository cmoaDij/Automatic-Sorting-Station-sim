"""Compare temporal drift and abstentions for two cap-tracking apertures."""
from pathlib import Path
import csv
import sys

import cv2
import numpy as np

from .videos import stream, heading, marker, GOLD, MINT, ALERT

cv2.setNumThreads(1)
base = Path('runs/track_v2')
for arg in sys.argv[1:]:
    folder = base / arg
    before = [r for r in csv.DictReader((folder/'frames.csv').open()) if r['task']=='held']
    after = list(csv.DictReader((folder/'narrow.csv').open()))
    video = stream(folder/'flow.mp4',960)
    for i,(old,new) in enumerate(zip(before,after,strict=True)):
        frame = np.full((480,960,3),(39,27,17),np.uint8)
        frame[:,:640] = cv2.imread(str(base/folder.name/'images'/f'{i:04}.png'))
        heading(frame,f"{old['source']}   >   {folder.name}",(665,50),size=.9)
        heading(frame, f"Frame {i}    /    {new['phase']}",(665,91))
        for row,color,radius,y,text in ((old,GOLD,19,168,'21 px window'),(new,MINT,13,274,'17 px window')):
            heading(frame,text,(665,y),color)
            if row['mm']:
                marker(frame,[float(row['u']),float(row['v'])],color,radius)
                heading(frame,f"{float(row['px']):.2f} px    {float(row['mm']):.3f} mm",(665,y+35))
            else:
                heading(frame,'UNKNOWN',(665,y+35),ALERT)
                print(folder.name,'unknown',i)
                cv2.imwrite(str(folder/'lost_cap.jpg'),frame)
        heading(frame,'Cap center   /   offline scoring',(665,435))
        video.stdin.write(frame.tobytes())
    video.stdin.close()
    if video.wait()!=0:
        raise RuntimeError('Failed encoding')
    print(folder.name,len(after),flush=True)
