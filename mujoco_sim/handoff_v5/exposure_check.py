"""Measure frozen wrist marks after the simulation has finished.

These records describe the rendered exposure for external auditing. They
cannot change policy input, actions, or the result of the physics judge.
"""
import json
from pathlib import Path
import numpy as np
import mujoco as mj


def review(model,slot,exposures,marks,directory):
    d=mj.MjData(model)
    cam=model.camera("wrist").id
    fx,fy,ox,oy=model.cam_intrinsic[cam].astype(float)
    K=np.array([[fx,0.,319.5-ox],[0.,fy,239.5-oy],[0.,0.,1.]])
    trace=dict(intrinsics=K.tolist(),frames=[])
    for task,k,step,q in exposures:
        event=next(v for v in marks[task] if v["k"]==k)
        d.qpos[:]=q
        mj.mj_fwdKinematics(model,d)
        c=d.cam("wrist")
        T=np.eye(4)
        T[:3,:3]=c.xmat.reshape(3,3)
        T[:3,3]=c.xpos
        target=d.body("vial_0")
        lip=target.xpos+target.xmat.reshape(3,3)[:,2]*.04366
        p=(lip if task=="pick" else np.asarray(slot))
        row=dict(task=task,k=int(k),step=int(step),world_from_wrist=T.tolist(),
                 reference_m=p.tolist(),visible_fit="pixel_uv" in event)
        if row["visible_fit"]:
            g=K@((p-T[:3,3])@T[:3,:3]*[1.,-1.,-1.])
            if not np.isfinite(g).all() or g[2]<=0:
                raise RuntimeError("Invalid post-run exposure geometry")
            pixel=g[:2]/g[2]
            row.update(reference_px=pixel.tolist(),error_px=float(np.linalg.norm(pixel-event["pixel_uv"])))
        trace["frames"].append(row)
    path=Path(directory)/"exposures.json"
    with path.open("x") as f:
        json.dump(trace,f,indent=2,allow_nan=False)
        f.write("\n")
    return max((r["error_px"] for r in trace["frames"] if r["visible_fit"]),default=None)
