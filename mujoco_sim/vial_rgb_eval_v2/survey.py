"""Leaf capture only. No prediction code or target-dependent camera motion."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from vial_robust.trial import World
from vial_task.model import inputs, model_for
from mj_station.plan import ArmPath
from mj_station.station import Stop

# Fixed, feasible IK result from framing.py, joint angles in rad.
Q = np.array([.07224205725396365, 1.3273186903478613, -1.624099035166401,
              1.416205531702202, .0306607116688584, .05353626748475748])
W = .0084


class Survey(World):
    def plan_for(self, src, dst):
        return dict(descent=[Q], entry_gap_m=W)


def snapshot(world, visual, data, render, out, step):
    # Copy after integration into a read-only rendering model.
    data.qpos[:] = world.data.qpos
    mj.mj_forward(visual, data)
    render.update_scene(data, camera="wrist")
    cam = mj.mjv_averageCamera(*render.scene.camera)
    axes = np.array([np.cross(cam.forward, cam.up), -cam.up, cam.forward], float)
    a = 480. / (cam.frustum_top - cam.frustum_bottom)
    # Integer coordinates at pixel centers, as in OpenCV.
    K = np.array([[a*cam.frustum_near, 0., 319.5-a*cam.frustum_center],
                  [0., a*cam.frustum_near, a*cam.frustum_top-.5], [0., 0., 1.]])
    pos = cam.pos.astype(float)
    labels = {}
    for addr, center in world.local.items():
        b = world.boxes[addr[0]]
        point = data.xpos[b] + data.xmat[b].reshape(3, 3) @ center
        if addr in world.order:
            i = world.target + world.order.index(addr)
            point = data.xpos[i] + world.height * data.xmat[i, 2::3]
        px = K @ axes @ (point-pos)
        labels[addr] = dict(occupied=addr in world.order, xyz_mm=(1000*point).tolist(),
                            uv=(px[:2]/px[2]).tolist())
    Image.fromarray(render.render()).save(out / f"{step}.png")
    return dict(file=f"{step}.png", K=K.tolist(), axes=axes.tolist(), eye_mm=(1000*pos).tolist(),
                labels=labels, encoder_rad=data.qpos[:6].tolist(), ticks=world.ticks)


def capture(args):
    out = args.output
    out.mkdir()
    cfg = SimpleNamespace(hz=720, tips=args.tips, source=args.source, destination=args.empty,
                          rack=args.rack, rack_pose=args.pose, tilt_deg=0., pick_mm=[0., 0.],
                          inset_mm=0., fit_mm=None, register=False)
    record = dict(command=vars(args) | dict(output=str(out)), inputs=inputs(args.tips),
                  capture_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  mujoco=mj.__version__, frames=[], commands=[], seed=None)
    (out / "config.json").write_text(json.dumps(record, indent=2))
    s = Survey(cfg)
    s.reset(cfg.source, cfg.destination)
    assert s.verify_inventory(s.order) == 199
    visual, record["render_model"] = model_for("dense", visual=True, tips=args.tips)
    visual.vis.headlight.diffuse[:] *= args.light
    visual.vis.headlight.ambient[:] *= args.light
    visual.light_diffuse[:] *= args.light
    visual.light_ambient[:] *= args.light
    data = mj.MjData(visual)
    arm = ArmPath(s.model, mj.MjData(s.model), s.info)

    def monitor():
        if s.contacts.finger_touch:
            raise Stop("unexpected_finger_contact")

    with mj.Renderer(visual, height=480, width=640, max_geom=3500) as render:
        prev = Q
        nominal = arm.fk(Q)
        for step, (dx, dy, tilt, yaw) in enumerate([(0, 0, 0, 0), (-5, 6, -.7, -.9), (5, -6, .7, .9),
                                                   (-95, 0, 0, 0), (95, 0, 0, 0)]):
            goal = nominal.copy()
            goal[:3, 3] += np.array([dx, dy, 0])*.001
            goal[:3, :3] = Rotation.from_euler("xz", [tilt, yaw], degrees=True).as_matrix() @ nominal[:3, :3]
            q = arm.solve(goal, prev)
            record["commands"].append(q.tolist())
            frames = max(30, int(np.ceil(180*np.max(np.abs(q-prev)/arm.speed))))
            for u in np.linspace(0., 1., frames+1)[1:]:
                cmd = prev + (q-prev)*u*u*(3-2*u)
                s.command(cmd, W, monitor)
            for _ in range(30):
                s.command(q, W, monitor)
            prev = q
            s.solve_awake()
            assert s.verify_inventory(s.order) == 199
            record["frames"].append(snapshot(s, visual, data, render, out, step))
            print(step, s.ticks, record["frames"][-1]["eye_mm"], flush=True)
    (out / "judge.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips", choices=["slim"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--empty", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--light", type=float, default=1.)
    p.add_argument("--rack", choices=["A", "B"])
    p.add_argument("--pose", nargs=3, type=float)
    capture(p.parse_args())
