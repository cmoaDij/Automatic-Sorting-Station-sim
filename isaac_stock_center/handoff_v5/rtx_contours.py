"""Extra optical evidence for an occluded placement in the native RTX view.

A dark recess may be visible even when highlights break the outer lip. Use
closed, compact red recess contours at two exposures. Correspondence voting,
robust pose fit, target support and independent validation remain mandatory.
This module has no access to the simulation or its geometry queries.
"""
import cv2
import numpy as np

from vision_close import _refine,_project,_spacing
from vision_wrist import CAMERA,annotate


def recesses(image,pitch,level):
    b,g,r=np.float32(image).transpose(2,0,1)
    mask=np.uint8((r<level)&(r>18)&(np.maximum(b,g)<.5*r))
    contours=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]
    pts=[]
    for c in contours:
        if len(c)<16:
            continue
        (u,v),(a,b),_=cv2.fitEllipseAMS(c)
        if not (.22*pitch<min(a,b) and .36*pitch<max(a,b)<.88*pitch):
            continue
        if min(a,b)<.48*max(a,b) or cv2.contourArea(c)<.59*a*b:
            continue
        pts.append([u,v])
    return np.asarray(pts,float).reshape(-1,2)


def measure_recesses(bgr,inputs,camera):
    slots,occupied,index,seed=inputs
    uv=_project(slots,seed,camera)
    scores=[]
    for level in (135,155):
        args=dict(camera,lip_levels=(level,),rim_extractor=recesses)
        fit=_refine(bgr,args,slots,occupied,index,seed,.015,inner=True)
        check=fit["validation"]
        if (fit["rim_matches"]<10 or fit["after_rms_px"]>=.6 or
                check["matches"]<3 or check["after_rms_px"]>=.85):
            raise ValueError("Unstable independent recess matches")
        if np.linalg.norm(fit["pixel_uv"]-uv[index])>=_spacing(uv)[index]/2:
            raise ValueError("Recess identity guard")
        scores.append(fit)
    output=scores[0]
    other=scores[1]
    difference=float(np.linalg.norm(np.subtract(output["pixel_uv"],other["pixel_uv"])))
    if difference>=.45:
        raise ValueError("Recess fits disagree")
    output.update(method="occupied_rims_and_grid",features="RTX_closed_recesses",
                  search_seed_uv=uv[index].tolist(),confirmation_px=difference,
                  alternate_matches=other["rim_matches"],alternate_uv=other["pixel_uv"])
    return output


def retry_placement(rgb,inputs,event):
    """Try only on omitted placement keyframes. Never paint a nominal seed."""
    try:
        result=measure_recesses(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),inputs,CAMERA)
    except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:
        return rgb,dict(event,secondary_omitted=str(exc))
    result.update(k=event["k"],primary_omitted=event["omitted"])
    return annotate(rgb,result,False),result
