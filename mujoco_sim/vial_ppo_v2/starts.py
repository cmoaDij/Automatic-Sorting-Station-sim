"""Dense physical curriculum handovers. No scripted decisions enter PPO."""
import argparse
from copy import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from mj_station.station import Stop
from vial_pick_v2.bridge import Start
from vial_pick_v2.sweep import settings
from vial_ppo_v1.physics import Prepare
from vial_robust.trial import Approach, xy
from vial_task.contacts import Contacts


# Signed world XY command errors from m2_20261214_v2/pick/residual/trials.csv.
HISTORIC = {"BG7": (-.1923176436199583, .11277406719382554),
            "BJ5": (-.17790868666423876, -.12919458455959898)}


@dataclass(frozen=True)
class Case:
    src: str
    dx: float = 0.
    dy: float = 0.
    height: float = 0.

    @property
    def dst(self):
        return "BF6" if self.src[0] == "A" else "AF5"


class Handover(Prepare):
    """Keep the common pose and approach. End descent at the requested height."""

    def follow(self, phase, path):
        self.record = True
        height = self.s.cfg.height
        if height:
            # Registered slim waypoints are 2 mm apart from 24 to 0 mm.
            k = int((24-height)//2)
            path = list(path[:k+1])
            if height != 24-2*k:
                arm = self.motion.arm
                target = arm.fk(path[-1])
                target[2,3] -= (24-2*k-height)*.001
                path.append(arm.solve(target,path[-1]))
        if len(path)>1:
            super().follow(phase,path)


def prepare(case, tips="slim", shared=None):
    """Return world and approach with private live, IK and contact data."""
    if tips != "slim" or not 0 <= case.height <= 24:
        raise ValueError("Use slim tips and handover heights from 0 to 24 mm")
    cfg = settings(dict(source=case.src, destination=case.dst, lift_samples=6,
                        pick_mm=[case.dx, case.dy], height=case.height), Path("."), tips)
    if shared is None:
        s = Start(cfg)
    else:
        # Only immutable geometry, metadata and the model are reused across cases.
        s = copy(shared)
        s.cfg = cfg
        s.data = mj.MjData(s.model)
        s.contacts = Contacts(s.model)
        s.slim = Approach(s.model,s.info,s.orders,s.contacts.names)
        s.slim.source = case.src
        s.slim.offset = xy(cfg.pick_mm)
    p = Handover(s)
    result = p.run(case.src,case.dst,until="pickup")
    if not result["success"]:
        raise Stop(f"{case} at tick {s.ticks}: {result['failure']}")
    if s.contacts.floor != s.src[0] or s.contacts.finger_touch:
        raise Stop(f"{case} at tick {s.ticks}: invalid pre-grasp support or contact")
    assert result["initial_supported"] == len(s.order) == 199
    return s,p


def probe(case, tips, out):
    """One visual reset check. Project truth only after locating the cap in RGB."""
    from PIL import Image
    from vial_ppo_v1.vision import Wrist
    from vial_track_v2.render import label

    start = perf_counter()
    out.mkdir(parents=True)
    s,p = prepare(case,tips)
    eye = Wrist(1,tips,s.src,s.dst,p.plan["yaw_deg"])

    def error(uv):
        d = eye.data
        cap = d.xpos[s.target]+s.height*d.xmat[s.target,2::3]
        projected = label(eye.renderer.scene,eye.model,d,dict(cap=cap))["cap"]
        pixel = uv+.5
        local = np.linalg.solve(projected["plane"],np.r_[pixel,1.])
        return dict(uv=uv.tolist(), error_px=float(np.linalg.norm(pixel-projected["uv"])),
                    xy_error_mm=(local[:2]/local[2]).tolist())

    try:
        above = error(eye.seed(p.above))
        obs = eye.observe([s.data])
        handover = error(eye.uv[0])
        Image.fromarray(eye.frames[0]).save(out/"wrist.png")
        Image.fromarray(obs["crop"][0]).save(out/"crop.png")
    finally:
        eye.close()
    arm = p.motion.arm
    delta = arm.fk(s.data.ctrl[:6])[:3,3]-arm.fk(p.plan["descent"][-1])[:3,3]
    result = dict(case=asdict(case), destination=s.dst, tips=tips, yaw=p.plan["yaw_deg"],
                  inventory=p.result["initial_supported"], ticks=s.ticks, width_m=2*s.data.ctrl[6],
                  floor=s.contacts.floor, floor_N=s.contacts.floor_n, touch=s.contacts.finger_touch,
                  above=above,handover=handover,delta_mm=(delta*1000).tolist(),
                  time_s=perf_counter()-start)
    (out/"report.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tips",choices=["slim"],required=True)
    parser.add_argument("--src",choices=["AF5","BG7","BJ5"],required=True)
    parser.add_argument("--offset",nargs=2,type=float,default=[0.,0.])
    parser.add_argument("--historic",action="store_true")
    parser.add_argument("--height",type=float,default=0.)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    case = Case(args.src,*(HISTORIC[args.src] if args.historic else args.offset),args.height)
    probe(case,args.tips,args.out)
