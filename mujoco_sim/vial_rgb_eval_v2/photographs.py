"""Sparse real-photo diagnostic using the existing printed tag and natural cap rims."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.spatial import cKDTree
from .grid import LATTICE, NAMES
from .measure import label, write_csv

# Manually transcribed occupied columns from the two full-rack photos.
# Labels are used for scoring only. These are two views of one arrangement.
LABELS={"A":[[1,3,4,5,7,8,10],[1,2,8,10],[2,4,5,7,9,10],[3,5,8],[1,6,7,9],[1,3,7,8,9],[1,2,5,6,10],[1,4,5,7,8,9],[2,3,6,8,10],[1,5,7,9,10]],"B":[[],[8],[10],[],[4,5,7,9],[6],[4],[10],[2,8],[]]}


def observe(im):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),params)
    quads, ids, _ = detector.detectMarkers(im)
    # As in the station observer, the outer and center prints share ID 4.
    # In these two photographs the center print is the smaller visible one.
    marker = min([q[0] for q,k in zip(quads,ids.ravel()) if k==4], key=cv2.contourArea)
    mat = cv2.getPerspectiveTransform(np.float32([[-1,1],[-1,-1],[1,-1],[1,1]])*11.25,marker)
    affine = np.array([(marker[2]+marker[3]-marker[0]-marker[1])/45.,
                       (marker[0]+marker[3]-marker[1]-marker[2])/45.])
    h, s, v = cv2.split(cv2.cvtColor(im, cv2.COLOR_BGR2HSV))
    result = {}
    for rack, x in [('A',-95), ('B',95)]:
        points = LATTICE*[1,-1]+[x,50]
        uv = cv2.perspectiveTransform(points[None],mat)[0]
        # Limit perspective extrapolation from the small tag. Refit each
        # rack on its own observed cap rims, including sparse views.
        centers = .5*(marker.mean(0) + points @ affine + uv)
        pitch = np.linalg.norm(centers[1]-centers[0])
        d = cv2.HoughCircles(cv2.GaussianBlur(im[:,:,2],(5,5),1.1),cv2.HOUGH_GRADIENT,1.1,
                             round(.83*pitch),param1=55,param2=20,minRadius=round(.30*pitch),
                             maxRadius=round(.53*pitch))[0,:,:2]
        iy, ix = d.astype(int).T[::-1]
        d = d[((h[iy,ix]<12)|(h[iy,ix]>168))&(s[iy,ix]>=80)&(v[iy,ix]>40)]
        for _ in range(2):
            dist, idx = cKDTree(d).query(centers)
            use = dist < .45*pitch
            hom, _ = cv2.findHomography(points[use], d[idx[use]], cv2.RANSAC, .2*pitch)
            centers = cv2.perspectiveTransform(points[None],hom)[0]
        occ = cKDTree(d).query(centers)[0] < .42*pitch
        span = int(np.ceil(.30*pitch))
        delta = np.mgrid[-span:span+1,-span:span+1].reshape(2,-1).T
        disk = delta[np.linalg.norm(delta,axis=1)<=pitch*.30]
        patch = cv2.remap(im,(centers[:,None,:]+disk).astype(np.float32),None,cv2.INTER_LINEAR)
        _, sat, val = cv2.split(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV))
        neutral = ((sat<80)&(val>40)).mean(1)
        states = np.where(occ,'occupied',np.where(neutral>.6,'empty','unknown'))
        result.update({rack+a:(c,str(z)) for a,c,z in zip(NAMES,centers,states)})
    return result


def main(dataset, out):
    out.mkdir()
    cv2.setNumThreads(1)
    rows = []
    summary = {}
    video = cv2.VideoWriter(str(out/'photo_review.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),1.,(1536,1152))
    assert video.isOpened()
    by_hash = {hashlib.sha256(f.read_bytes()).hexdigest(): f for f in dataset.rglob("*.jpg")}
    sources = ['1aaec16f100e0a1606829e1f57add7703c4b868fcde0a8ed671ee4fa1ea4fe1e',
               'fc01b362130008d8c6e2629afe0480de37d519e1d52d1a3d3149b96c33b01d9d']
    for view, digest in enumerate(sources):
        file = by_hash[digest]
        raw = file.read_bytes()
        im = cv2.resize(cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),1),(1536,1152),interpolation=cv2.INTER_AREA)
        start = perf_counter()
        result = observe(im)
        ms = (perf_counter()-start)*1000
        for rack in 'AB':
            for j, a in enumerate(NAMES):
                xy, pred = result[rack+a]
                target = 'occupied' if j%10+1 in LABELS[rack][j//10] else 'empty'
                rows.append(dict(photo=view,rack=rack,address=rack+a,expected=target,predicted=pred,
                                 correct=int(target==pred),u=xy[0],v=xy[1]))
                ink = (0,180,255) if pred=='unknown' else (240,0,255) if target!=pred else (
                      (150,255,0) if pred=='occupied' else (255,210,30))
                cv2.circle(im,tuple(np.rint(xy).astype(int)),12,ink,2,cv2.LINE_AA)
        label(im,'Post-scoring review: green occupied, cyan empty, amber unknown, magenta wrong',(18,40))
        assert cv2.imwrite(str(out/f'photo{view}.jpg'),im)
        for _ in range(4):
            video.write(im)
        summary[view] = dict(source=file.name,sha256=hashlib.sha256(raw).hexdigest(),ms=ms)
    video.release()
    write_csv(out/'cells.csv',rows)
    # Retrospective comparison only. Choose one view for a whole rack from
    # visually fitted centroids. Never use the per-cell label to choose.
    chosen = []
    for rack in 'AB':
        views = [[r for r in rows if r['rack']==rack and r['photo']==i] for i in range(2)]
        chosen.extend(min(views,key=lambda rv:abs(np.mean([r['u'] for r in rv])-im.shape[1]/2)))
    write_csv(out/'centered.csv',chosen)
    (out/'photos.json').write_text(json.dumps(summary,indent=2,ensure_ascii=True))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    main(args.dataset,args.output)
