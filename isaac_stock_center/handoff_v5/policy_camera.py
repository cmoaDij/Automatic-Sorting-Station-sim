"""Survey and control frames from two native RTX RGB streams. No scene or body access."""
from dataclasses import dataclass
import cv2
import numpy as np

from vision_grid import grids, content
from rtx_contours import retry_placement
from vision_rgb import Instruction, InvalidMarks, observations, address_codes, RIM, CELL, PITCH
from vision_wrist import (Survey, NAMES, MOUTH_FACE, HAND_EYE, mark_wrist, CAMERA,
                          K as WRIST_K, _project)


def pinhole(projection):
    # Hydra normalizes both axes with the horizontal pixel pitch. Use its
    # projection matrix only, never an object transform or a view matrix.
    P=np.asarray(projection).reshape(4,4)
    return np.array([[320*P[0,0],0,319.5-320*P[2,0]],
                     [0,240*P[1,1],239.5+240*P[2,1]],[0.,0.,1.]])


def dark_centers(rgb,step,level):
    r,g,b=np.float32(rgb).transpose(2,0,1)
    mask=((g<level*r)&(r>48)&(b<level*r)).astype("uint8")
    contours=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
    seeds=np.array([cv2.fitEllipse(c)[0] for c in contours if len(c)>10 and
                    .09*step**2<=cv2.contourArea(c)<=.28*step**2 and
                    max(cv2.boundingRect(c)[2:])<.681*step]).reshape(-1,2)
    if len(seeds)<6:
        return seeds
    theta=np.arange(96)*np.pi/48
    direction=np.stack([np.cos(theta),np.sin(theta)],axis=1)
    radius=np.linspace(.15,.32,41)*step
    delta=(direction[:,None,:]*radius[None,:,None]).reshape(-1,2)
    pixels=seeds.copy()
    for _ in range(3):
        img=cv2.remap(np.minimum(g,b),(pixels[:,None,:]+delta).astype("f"),None,
                      cv2.INTER_LINEAR).reshape(len(pixels),len(theta),-1)
        slope=np.maximum(np.diff(img),0)
        mean=(slope@radius[:-1])/np.maximum(slope.sum(2),1e-5)
        pixels+=2*mean@direction/len(theta)
    return pixels[np.linalg.norm(pixels-seeds,axis=1)<.107*step]


def register(rgb,pair,K,flange):
    """Nadir hand-eye survey with a measured joint-encoder FK, before approach."""
    T=np.asarray(flange)@HAND_EYE
    eye=T[:3,3]
    step=PITCH*K[0,0]/(eye[2]-MOUTH_FACE)
    candidates=[]
    for level in (.43,.40,.45,.47,.35):
        faces=dark_centers(rgb,step,level)
        if len(faces)<6:
            continue
        rays=np.c_[(faces-K[:2,2])/np.diag(K)[:2],np.ones(len(faces))]@T[:3,:3].T
        points=eye+rays*(MOUTH_FACE-eye[2])/rays[:,2:]
        tables=grids(points[:,:2]*1e3,0)
        if len(tables)==2:
            candidates.append((faces,tables))
    if not candidates:
        raise InvalidMarks("No pair of distributed rack fits")
    faces,tables=max(candidates,key=lambda x:len(x[0]))
    xy,states={},{}
    for rack,table in zip("AB",tables,strict=True):
        def at(z):
            return _project(np.c_[table*.001,np.full(100,z)],np.linalg.inv(T),
                            dict(matrix=K,distortion=np.zeros(5)))
        found=content(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),at(MOUTH_FACE),at(CELL),faces)
        for key,x,v in zip(NAMES,table,found,strict=True):
            xy[rack+key]=x
            states[rack+key]=str(v)
    if states[pair[0]]!="occupied" or states[pair[1]]!="empty":
        raise InvalidMarks("Unconfirmed contents in the selected cells")
    return Survey(xy,states,pair)


@dataclass
class Sensors:
    survey: Survey
    marks: Instruction
    K: np.ndarray

    @classmethod
    def read(cls,raw,order,projection,flange,clicks=None):
        marks=Instruction.read(raw["SideD415"],order=order if clicks is None else None,clicks=clicks)
        if marks.pair!=order:
            raise InvalidMarks("Different decoded and requested D415 order")
        K=pinhole(projection)
        if np.max(np.abs(K-WRIST_K))>2.:
            raise InvalidMarks("Unexpected wrist intrinsics")
        CAMERA["matrix"]=K
        # Dark RTX exposure can merge the recess into the lip. Bracket
        # the reference detector neutral ratio (0.38) for contour extraction.
        CAMERA["lip_levels"]=(.35,.38,.40)
        return cls(register(raw["wrist"],marks.pair,K,flange),marks,K)

    def observe(self,raw,pose,pick,k):
        key=self.marks.pair[0 if pick else 1]
        xyz=np.r_[self.survey.xy[key]*.001,RIM if pick else CELL]
        uv=_project(xyz[None,:],np.linalg.inv(pose@HAND_EYE),CAMERA)[0]
        wrist,side=raw["wrist"],raw["SideD415"]
        marked,event=mark_wrist(wrist,self.survey,pose,pick,k)
        if not pick and event is not None and "omitted" in event:
            marked,event=retry_placement(wrist,self.survey.inputs(False,pose),event)
        rgb,crop=observations((wrist,side),uv,self.marks,marked_wrist=marked)
        return (rgb,crop,address_codes(self.marks.pair)),uv,event,marked
