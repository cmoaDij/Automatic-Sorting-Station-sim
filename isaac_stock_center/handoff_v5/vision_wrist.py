"""Wrist observations. The nominal point is always a search seed, never a mark."""
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from vision_close import _project, _spacing, red_support, refine_close_rack
from vision_inner_rim import measure
from vision_rgb import PICK, PLACE, ROWS, PITCH, RIM, CELL, InvalidMarks

ROOT = Path(__file__).parent
SETTINGS = {'roi_pitch_fraction': 1.8, 'roi_min_px': 24, 'roi_max_px': 180, 'identity_radius_pitch_fraction': 0.48, 'minimum_radius_pitch_fraction': 0.16, 'maximum_radius_pitch_fraction': 0.48, 'pale_minimum_value': 95, 'pale_neutral_ratio': 0.38, 'ransac_iterations': 240, 'inlier_threshold_px': 1.6, 'minimum_inliers': 12, 'minimum_arc_coverage_deg': 160.0, 'minimum_axis_ratio': 0.42, 'minimum_confidence': 0.45, 'minimum_red_support': 0.55, 'minimum_red_quadrant_support': 0.15, 'save_every_frames': 10}
WRIST = {'wrist': {'K': [[617.5263061523438, 0, 325.2997131347656], [0, 616.9908447265625, 231.08750915527344], [0, 0, 1]], 'flange_from_cv_m': [[0.9995272057485045, -0.024288463242193782, 0.018852997690518968, -0.010667902024373769], [0.010912651555014396, 0.8534872475808069, 0.5209994551369215, -0.07867910413983628], [-0.028745069222824327, -0.5205473933949382, 0.8533487752525991, 0.03832772989401913], [0.0, 0.0, 0.0, 1.0]], 'size': [640, 480]}, 'side': {'K': [[606.437255859375, 0.0, 328.60394287109375], [0.0, 605.2646484375, 243.96914672851562], [0.0, 0.0, 1.0]], 'world_from_cv_m': [[0.8608167052804048, 0.24529119333300273, -0.4459000228565386, 0.435541590508307], [0.5088736405825686, -0.40368335045942966, 0.7603205708660608, -0.35658336246602407], [0.006497524946702073, -0.8814034167366956, -0.4723195942732486, 1.1019517681597715], [0.0, 0.0, 0.0, 1.0]], 'size': [640, 480], 'distortion': [0.0, 0.0, 0.0, 0.0, 0.0], 'distortion_model': 'distortion.inverse_brown_conrady', 'fit': {'rms_px': 1.4081020350982192, 'error_px': {'AA1': [-0.807, -0.616], 'AA10': [-0.851, 0.296], 'AK1': [1.357, -0.455], 'AK10': [-0.342, 1.349], 'AA5': [-0.963, -0.225], 'AF1': [0.364, -0.817], 'AG10': [-1.431, 1.917], 'AK5': [-0.031, -0.834], 'BA2': [1.301, -0.096], 'BA10': [1.878, 0.293], 'BK1': [-0.063, 0.441], 'BK10': [-0.749, -0.319], 'BA5': [0.873, 0.479], 'BF1': [-0.119, 0.758], 'BF10': [-2.188, -0.715], 'BK6': [1.701, -1.323]}}, 'check': {'rms_px': 1.3296788740568148, 'error_px': {'AA3': [-1.115, -0.351], 'AA9': [-1.319, 0.278], 'AC1': [0.306, -0.317], 'AH1': [0.447, -0.544], 'AK3': [-0.506, 0.084], 'AK9': [-0.555, -0.297], 'BA3': [1.08, 0.484], 'BA8': [0.407, -0.271], 'BC1': [0.628, -0.404], 'BJ1': [0.437, 1.354], 'BK3': [2.044, -1.167], 'BK9': [0.51, -2.582]}}}}["wrist"]
HAND_EYE = np.asarray(WRIST["flange_from_cv_m"])
K = np.asarray(WRIST["K"], float)
# In the simulator arrays and OpenCV drawing routines the pixel origin
# is the centre of the upper-left texel. Real data uses its recorded K.
K[:2,2] -= .5
CAMERA = dict(matrix=K,distortion=np.zeros(5))
NAMES = [r + str(c) for r in ROWS for c in range(1,11)]
MOUTH_FACE = RIM + .000077
LATTICE = (np.stack(np.meshgrid(np.arange(10),-np.arange(10)),axis=-1).reshape(-1,2)
           - [4.5,-4.5])*PITCH


def find_mouth(bgr, hint, pitch, options=SETTINGS):
    """Re-estimate the inner lip, including at the low-resolution LK seed."""
    return measure(bgr,hint,pitch,options)


def centers(rgb, step):
    """Detect pale rings on the fixed nadir survey and refine the inner edge."""
    r,g,b = np.float32(rgb).transpose(2,0,1)
    mask = ((np.minimum(b,g)>=.25*r)&(g<.67*r)&(r>=100)&(b<.62*r)).astype("uint8")
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    initial = np.array([cv2.fitEllipse(c)[0] for c in contours
                        if len(c)>10 and .21*step**2<cv2.contourArea(c)<.48*step**2
                        and max(cv2.boundingRect(c)[2:])<.9*step])
    if len(initial)<6:
        raise InvalidMarks("Survey mouth detection failed")
    theta = np.arange(96)*np.pi/48
    direction = np.stack([np.cos(theta),np.sin(theta)],axis=1)
    radius = np.linspace(.15,.32,41)*step
    delta = (direction[:,None,:]*radius[None,:,None]).reshape(-1,2)
    # First angular harmonic of the positive radial derivative estimates
    # the center correction. The serrations have eightfold symmetry.
    pixels = initial.copy()
    for _ in range(3):
        img = cv2.remap(np.minimum(g,b),(pixels[:,None,:]+delta).astype("f"),None,
                        cv2.INTER_LINEAR).reshape(len(pixels),len(theta),-1)
        slope = np.maximum(np.diff(img),0)
        mean = (slope@radius[:-1])/np.maximum(slope.sum(2),1e-5)
        pixels += 2*mean@direction/len(theta)
    return pixels[np.linalg.norm(pixels-initial,axis=1)<.14*step]


@dataclass
class Survey:
    xy: dict
    states: dict
    pair: tuple

    @classmethod
    def read(cls,wrist,pair):
        from vial_rgb_eval_v2.grid import grids, content
        eye = np.array([.230,-.071,1.220])
        def project(xy,z):
            return K[:2,2] + (xy-eye[:2])*[K[0,0],-K[1,1]]/(eye[2]-z)
        step = PITCH*K[1,1]/(eye[2]-MOUTH_FACE)
        faces = centers(wrist,step)
        cloud = eye[:2] + (faces-K[:2,2])*[1/K[0,0],-1/K[1,1]]*(eye[2]-MOUTH_FACE)
        tables = grids(cloud*1000,0)
        if len(tables)!=2:
            raise InvalidMarks("Expected two distributed 10x10 lattices")
        xy, states = {},{}
        for rack,table in zip("AB",tables):
            pix = project(table*.001,MOUTH_FACE)
            found = content(cv2.cvtColor(wrist,cv2.COLOR_RGB2BGR),pix,project(table*.001,CELL),faces)
            for key,x,s in zip(NAMES,table,found):
                xy[rack+key] = x
                states[rack+key] = str(s)
        if states[pair[0]]!="occupied" or states[pair[1]]!="empty":
            raise InvalidMarks("Unconfirmed source or destination on wrist survey")
        return cls(xy,states,tuple(pair))

    def targets(self):
        return {k:self.xy[k].copy() for k in self.pair}

    def inputs(self,pick,flange):
        slot = self.pair[0 if pick else 1]
        keys = [slot[0]+k for k in NAMES]
        positions = np.array([[*(self.xy[k]*.001),CELL] for k in keys])
        present = np.array([self.states[k]=="occupied" and (pick or k!=self.pair[0]) for k in keys])
        seed = np.linalg.inv(flange@HAND_EYE)
        return positions,present,keys.index(slot),seed


def annotate(rgb, result, pick):
    if "pixel_uv" not in result:
        return rgb
    p = tuple(np.rint(result["pixel_uv"]).astype(int))
    out = rgb.copy()
    if pick:
        cv2.ellipse(out,p,tuple(np.rint(np.array(result["axes"])/2+3).astype(int)),
                    result["angle"],0,360,PICK,3,cv2.LINE_AA)
    else:
        cv2.drawMarker(out,p,PLACE,cv2.MARKER_DIAMOND,31,3,cv2.LINE_AA)
    cv2.circle(out,p,2,PICK if pick else PLACE,-1,cv2.LINE_AA)
    return out


def locate_close(rgb, inputs, pick):
    slots,occupied,index,seed = inputs
    bgr = cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    mouths = slots+[0.,0.,RIM-CELL]
    predicted = _project(mouths if pick else slots,seed,CAMERA)
    hint = predicted[index]
    if pick:
        # Horizontal pitch controls scale even on oblique views.
        grid=predicted.reshape(10,10,2)
        row,col=divmod(index,10)
        steps=[np.diff(grid,axis=1)[row,min(col,8)],np.diff(grid,axis=0)[min(row,8),col]]
        result=find_mouth(bgr,hint,max(map(np.linalg.norm,steps)))
    else:
        result = refine_close_rack(bgr,CAMERA,slots,occupied,index,seed)
        result["method"] = "occupied_rims_and_grid"
        # This close-up follows an already registered survey. A jump by
        # half a slot here implies lost identity. Do not draw it.
        if np.linalg.norm(result["pixel_uv"]-hint)>=_spacing(predicted)[index]/2:
            raise ValueError("Wrist consistency gate")
    result["search_seed_uv"] = hint.tolist()
    return result


def mark_wrist(rgb, survey, flange, pick, k):
    """Only annotate measured keyframes. Never reuse a mark on a later image."""
    if k not in ((0,6,12,18,24,30,36) if pick else (0,9,18,27,36)):
        return rgb, None
    try:
        result = locate_close(rgb,survey.inputs(pick,flange),pick)
    except (ValueError,RuntimeError,cv2.error,np.linalg.LinAlgError) as err:
        return rgb, dict(k=k,omitted=str(err))
    return annotate(rgb,result,pick),dict(result,k=k)
