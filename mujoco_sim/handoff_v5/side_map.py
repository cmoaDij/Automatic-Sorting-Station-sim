"""Make a central-only D415 order picker from the photographed Take A layout.

The occupancy flag in this offline catalog is the measured starting stock.
It never substitutes for the wrist check. Refuse any pick/place that cannot
be decoded on both calibrated planes in the live simulated survey.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from .rgb import (CELL, INTERIOR, NAMES, RIM, TAG, InvalidMarks, lattice,
                  project, selected_pixel, side_registration, tag_center)

REG=Path(__file__).with_name("registration.json")
EMPTY=set(json.loads(REG.read_text())["empty"]) & INTERIOR


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def measure(image):
    side=cv2.imread(str(image),cv2.IMREAD_COLOR)
    if side is None:
        raise InvalidMarks(f"Cannot open {image}")
    rgb=cv2.cvtColor(side,cv2.COLOR_BGR2RGB)
    offset=tag_center(rgb)-project(TAG)
    fields,count,reliable=side_registration(rgb,offset)
    return fields,dict(image=image.name,sha256=digest(image),candidate_count=count,
                       marker_offset_px=offset.tolist(),reliable_rims=int(reliable.sum()))


def generate(reference, checks=()):
    planes=[lattice(z) for z in (RIM,CELL)]
    photos=[measure(img) for img in (reference,*checks)]
    for fields,receipt in photos:
        receipt["decoded"]=0
        receipt["max_centre_difference_px"]=0.
    cells={}
    for name in sorted(INTERIOR):
        i=NAMES.index(name)
        typ=int(name in EMPTY)
        grid=planes[typ]
        base=project(grid[i])
        uv=np.round(base+photos[0][0][typ][i],6)
        for fields,receipt in photos:
            decoded=selected_pixel(uv,grid,fields[typ])
            if decoded!=name:
                raise InvalidMarks(f"{receipt['image']} decoded {name} as {decoded}")
            receipt["decoded"]+=1
            receipt["max_centre_difference_px"]=max(receipt["max_centre_difference_px"],
                                                   float(np.linalg.norm(uv-base-fields[typ][i])))
        cells[name]=dict(empty=bool(typ),u=float(uv[0]),v=float(uv[1]))
    return dict(version=1,registration=digest(REG),image_size=[640,480],
                images=[p[1] for p in photos],cells=cells)


def read(path):
    data=json.loads(path.read_text())
    cells=data["cells"]
    if (data["version"]!=1 or data["registration"]!=digest(REG)
            or data["image_size"]!=[640,480] or set(cells)!=INTERIOR
            or {n for n,c in cells.items() if c["empty"]}!=EMPTY):
        raise InvalidMarks("Wrong layout, calibration, stock or D415 map")
    return cells


def pixels(cells,pair):
    src,dst=pair
    if (src not in INTERIOR or dst not in INTERIOR or src[0]==dst[0] or
            cells[src]["empty"] or not cells[dst]["empty"]):
        raise InvalidMarks(f"Not an interior occupied-to-vacant cross-rack transfer: {pair}")
    pts=np.array([[cells[k]["u"],cells[k]["v"]] for k in pair],float)
    if not (np.isfinite(pts).all() and (pts>=0).all() and (pts<[640,480]).all()):
        raise InvalidMarks("Invalid catalog pixel")
    return pts


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--check",type=Path,nargs="*",default=[])
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cv2.setNumThreads(1)
    result=generate(args.reference,args.check)
    with args.out.open("x") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    cells=read(args.out)
    print(json.dumps(result["images"],indent=2))
    print(len(cells),"slots",len(EMPTY),"vacancies",pixels(cells,("AG4","BE4")).ravel())


if __name__=="__main__":
    main()
