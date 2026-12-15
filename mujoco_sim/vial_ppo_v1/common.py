"""One RGB survey and scripted approach from the shared pose, followed by Pick PPO."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

from mj_station.station import Stop
from vial_rgb_eval_v2.grid import Camera, F, LATTICE, NAMES, PITCH, PRINCIPAL, caps, content
from vial_track_v2.tracker import CELLS, local_grid, refine, register
from vial_rgb_eval_v2.survey import Q
from vial_task.model import SLIM_BEND_DEG
from vial_task.slim import DEPTH_M
from .environment import Pick
from .evaluate import run
from .physics import Prepare
from .vision import Wrist


def locate(rgb):
    """Scale a face-on image of two axis-aligned racks using the known cell pitch."""
    image = np.ascontiguousarray(rgb[:, :, ::-1])
    uv = caps(image)
    if len(uv) != 199:
        raise Stop("ambiguous_cap_count")
    by_x = uv[uv[:, 0].argsort()]
    split = np.diff(by_x[:, 0]).argmax()+1
    eye = Camera.view(0).eye
    answers = {}
    for rack, points in zip("AB", np.split(by_x, [split])):
        xy = (points-PRINCIPAL)*[1,-1]
        col, row = np.rint((xy-xy.min(0))/np.ptp(xy,axis=0)*9).astype(int).T
        ids = col+10*(9-row)
        if len(set(ids)) != len(ids) or len(ids) < 99:
            raise Stop("ambiguous_rack")
        template = LATTICE[ids]
        centered = template-template.mean(0)
        scale = np.sum(centered*(xy-xy.mean(0)))/np.sum(centered**2)
        origin = xy.mean(0)-scale*template.mean(0)
        ray_mm = origin/scale+LATTICE
        distance = F/scale
        faces = PRINCIPAL+ray_mm*scale*[1,-1]
        # Mechanical difference between seated cap plane and divider mouth.
        mouth = PRINCIPAL+ray_mm*(F/(distance+15.))*[1,-1]
        states = content(image,faces,mouth,uv)
        for i, name in enumerate(NAMES):
            answers[rack+name] = dict(state=str(states[i]), uv=faces[i].tolist(),
                                     cap_mm=(eye+np.r_[ray_mm[i],-distance]).tolist())
    return {name:answers[name] for name in ("AF5","BF6")}


def near_cap(rgb, fk):
    # Static wrist-to-flange calibration (station.xml camera and flange site).
    mount = np.array([-.010667902, -.078679104, .03858773-.00026])
    axes = fk[:3,:3] @ Rotation.from_quat(
        [.962595869105,.00914223610645,-.0123619029413,.270504705424]).as_matrix() @ np.diag([1,-1,-1])
    bgr = np.ascontiguousarray(rgb[:,:,::-1])
    first = local_grid(bgr, axes)
    if first is None:
        raise Stop("no_local_grid")
    fit = refine(bgr, first)
    origin = register(fit,bgr)
    if origin is None:
        raise Stop("ambiguous_local_grid")
    cell = origin + CELLS[NAMES.index("F5")]
    relative_mm = np.r_[(fit.origin+fit.step*cell)*[1,-1],-1]*PITCH/fit.step
    return fk[:3,3] + fk[:3,:3] @ mount + axes @ fit.axes.T @ relative_mm*.001


class SurveyApproach(Prepare):
    def pickup(self):
        self.record = True
        self.wait("survey",30)
        eye = Wrist(1, self.s.tips)
        try:
            self.image = eye.render(self.s.data.qpos)
        finally:
            eye.close()
        self.measurements = locate(self.image)
        if (self.measurements["AF5"]["state"],self.measurements["BF6"]["state"]) != ("occupied","empty"):
            raise Stop("unverified_order")
        # Replace the entire nominal approach. Use only the survey fit, calibration,
        # known slim-tool geometry and a fixed IK branch from the shared joint pose.
        arm = self.motion.arm
        cap = np.array(self.measurements["AF5"]["cap_mm"])*.001
        target = np.eye(4)
        target[:3,:3] = np.diag([-1.,1.,-1.]) @ Rotation.from_euler(
            "x",-SLIM_BEND_DEG,degrees=True).as_matrix()
        seed = Q.copy()
        seed[-1] -= np.pi
        path = []
        for dz in np.linspace(.024,0,13):
            target[:3,3] = cap+[0,0,dz-DEPTH_M]-target[:3,:3] @ self.s.info["pinch_in_flange_m"]
            seed = arm.solve(target,seed)
            path.append(seed)
        self.plan = dict(descent=path, yaw_deg=180.)
        super().pickup()


class NearApproach(SurveyApproach):
    def follow(self, phase, path):
        assert phase == "descent"
        eye = Wrist(1,self.s.tips)
        try:
            self.near = eye.render(self.above)
        finally:
            eye.close()
        arm = self.motion.arm
        cap = near_cap(self.near, arm.fk(self.s.data.qpos[:6]))
        self.measurements["local_cap_mm"] = (cap*1000).tolist()
        goal = arm.fk(path[0])
        goal[:3,3] = cap - [0,0,DEPTH_M] - goal[:3,:3] @ self.s.info["pinch_in_flange_m"]
        path = arm.cartesian(path[0],goal)
        super().follow(phase,path)


class VisualPick(Pick):
    prepare_class = SurveyApproach


class NearPick(Pick):
    prepare_class = NearApproach


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips", required=True, choices=["slim"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--near",action="store_true")
    p.add_argument("checkpoint",type=Path)
    args = p.parse_args()
    out = args.out
    out.mkdir()
    torch.backends.cudnn.allow_tf32 = False
    cls = NearPick if args.near else VisualPick
    env = cls(1,args.tips,profile="filtered")
    try:
        env.spec.update(task="common_view_scripted_approach_then_local_ppo",
                        measurements=env.prep.measurements)
        Image.fromarray(env.prep.image).save(out/"survey.png")
        if args.near:
            Image.fromarray(env.prep.near).save(out/"near.png")
        np.savez_compressed(out/"approach.npz",cmds=env.prep.actions,qpos=env.prep.frames)
        (out/"fit.json").write_text(json.dumps(env.spec,indent=2))
        print(env.prep.measurements,flush=True)
        run(env,args.checkpoint,out/"policy")
    finally:
        env.close()
