"""Common-view to placed vial. RGB selects both cells. In-hand control is privileged."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image

from mj_station.run import save
from mj_station.station import Stop
from vial_map.refined import CenterTransfer
from vial_robust.trial import Aim, World
from vial_rgb_eval_v2.survey import Q, W
from vial_task.model import inputs, model_for
from vial_task.transfer import Transfer
from .lead import Lead
from .motion import Pickup
from .sweep import settings


class Start(World):
    def initial_state(self, src, dst):
        stock, qpos = super().initial_state(src, dst)
        qpos[:8] = [*Q, W/2, -W/2]
        return stock, qpos


class VisualAim(Aim):
    def estimate(self, slot):
        return self.goal, np.eye(3)


class Order(Lead, CenterTransfer):
    def __init__(self, world):
        super().__init__(world)
        self.motion = VisualAim(world)
        self.hold = []

    def follow(self, phase, path):
        if phase == "lift":
            if self.s.src[0]=="B" and self.plan["yaw_deg"]==-179.5:
                return Lead.follow(self, phase, path)
            return Pickup.follow(self, phase, path)
        return CenterTransfer.follow(self, phase, path)

    def move_joints(self, phase, target):
        start = self.s.data.ctrl[:6].copy()
        dq = target-start
        count = max(30, int(np.ceil(180*np.max(np.abs(dq)/self.motion.arm.speed))))
        self.drive(phase, ((start+dq*t*t*(3-2*t), W) for t in np.linspace(0.,1.,count+1)[1:]))
        self.wait(phase,30)

    def survey(self):
        s = self.s
        arm = self.motion.arm
        m, _ = model_for("dense", visual=True, tips="slim")
        d = mj.MjData(m)
        m.vis.headlight.diffuse[:] *= s.cfg.light
        m.vis.headlight.ambient[:] *= s.cfg.light
        m.light_diffuse[:] *= s.cfg.light
        m.light_ambient[:] *= s.cfg.light
        folder = s.cfg.output
        # A fixed sequence from the prior survey, never a target-specific camera.
        from scipy.spatial.transform import Rotation
        q = Q
        nominal = arm.fk(q)
        with mj.Renderer(m, 480, 640, max_geom=3500) as camera:
            for k,(x,y,tilt,yaw) in enumerate([(0,0,0,0),(-5,6,-.7,-.9),(5,-6,.7,.9),
                                               (-95,0,0,0),(95,0,0,0)]):
                goal = nominal.copy()
                goal[:3,3] += np.array([x,y,0])*.001
                goal[:3,:3] = Rotation.from_euler("xz",[tilt,yaw],degrees=True).as_matrix()@nominal[:3,:3]
                q = arm.solve(goal,q)
                self.move_joints("survey",q)
                s.solve_awake()
                s.verify_inventory(s.order)
                d.qpos[:] = s.data.qpos
                mj.mj_forward(m,d)
                camera.update_scene(d,camera="wrist")
                Image.fromarray(camera.render()).save(folder/f"{k}.png")
        data = subprocess.check_output([s.cfg.cv_python, "-I", "-B", "-c",
            "import sys,runpy; sys.path.insert(0,sys.argv.pop(1)); runpy.run_path(sys.argv.pop(1))",
            "runs/pick_v2/vision", "vial_pick_v2/read_rgb.py", folder, s.src, s.dst], text=True)
        rgb = self.result["measurements"] = json.loads(data)
        if rgb[s.src]["state"]!="occupied" or rgb[s.dst]["state"]!="empty":
            raise Stop("unverified_order")
        # Replace both absolute XY goals. The controller retains its in-hand
        # measurement for transport/tilt and uses the calibrated mouth height.
        s.slim.offset[:2] = np.array(rgb[s.src]["xy"])*.001 - np.array(s.info["slots"][s.src][:2])
        s.slim.pickups.clear()
        s.slim.quarter_ok.clear()
        self.plan = s.plan_for(s.src,s.dst)
        self.motion.goal = np.array([*rgb[s.dst]["xy"],875.])*.001
        self.result["measured_route_yaw"] = self.plan["yaw_deg"]

    def pickup(self):
        s = self.s
        self.result["at_reset"] = self.sample()
        self.result["mouths_m"] = {k:s.mouth(k)[0] for k in (s.src,s.dst)}
        self.survey()
        self.move_joints("approach",self.plan["descent"][0])
        Transfer.pickup(self)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("scene")
    parser.add_argument("--tips",required=True,choices=["slim"])
    parser.add_argument("--cv-python",required=True)
    parser.add_argument("--until",choices=["pickup","place"],required=True)
    a = parser.parse_args()
    # Only operator instructions and reset settings enter the physical world.
    command = json.loads((Path("runs/rgb_eval_v2")/a.scene/"config.json").read_text())["command"]
    case = dict(source=command["source"],destination=command["empty"],pick_mm=[0.,0.],
                rack=command["rack"],rack_pose=command["pose"],light=command["light"],
                cv_python=a.cv_python,lift_samples=6,lead_um=25)
    cfg = settings(case,a.folder,a.tips)
    cfg.until = a.until
    folder = cfg.output
    folder.mkdir(parents=True)
    s = Start(cfg)
    job = Order(s)
    r = job.run(cfg.source,cfg.destination,until=a.until,record=True)
    r.update(settings={k:v for k,v in vars(cfg).items() if k!="output"}, contacts=job.hits,
             inputs=inputs(a.tips), model_key=s.model_key, tips=a.tips, stock=s.stock,
             simulator=mj.__version__, physics_hz=720, control_hz=120, observation_hz=30,
             detector=sha256(Path("runs/pick_v2/vision/grid.py").read_bytes()).hexdigest(),
             probe=sha256(Path(__file__).read_bytes()).hexdigest())
    save(folder/"report.json",r)
    save(folder/"trace.json",job.trace)
    np.savez_compressed(folder/"states.npz",qpos=job.frames,actions=job.actions,last=job.pre_step)
    print(a.scene,r["success"],r.get("failure"),r["phase"],r["steps"],r.get("measurements"),
          list(job.hits), r["warnings"], r.get("final_supported"), r.get("episode_wall_s"))
    raise SystemExit(int(not r["success"]))


if __name__=="__main__":
    main()
