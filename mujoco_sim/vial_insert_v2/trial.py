"""Full-horizon insertion stress tests with the registered MuJoCo judge."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from mj_station.run import save
from vial_map.refined import CenterTransfer
from vial_robust.trial import World
from vial_task.model import inputs


class Insert(CenterTransfer):
    def __init__(self, world):
        super().__init__(world)
        cfg = world.cfg
        # A residual planar extrinsic transform after camera calibration.
        # Rotate about the rack center, then translate, in world axes.
        nominal = world.info["slots"]
        rack = cfg.destination[0]
        pivot = np.mean([v for k, v in nominal.items() if k[0] == rack], axis=0)
        lever = np.asarray(nominal[cfg.destination]) - pivot
        x, y, yaw = cfg.calib
        spin = Rotation.from_euler("z", yaw, degrees=True)
        self.calibration = (spin.apply(lever)-lever)*1000 + [x, y, 0.]
        self.motion.bias += (self.calibration + [0., 0., cfg.z_mm])/1000
        self.pick_hits = {}

    def carry(self):
        # Keep disjoint logs even when both racks are touched.
        self.pick_hits, self.hits = self.hits, {}
        super().carry()


def execute(out, tips, spec):
    dst = spec["destination"]
    src = {"A": "BF6", "B": "AF5"}[dst[0]]
    cfg = argparse.Namespace(source=src, destination=dst, tips=tips, hz=720,
                             place_mm=[0., 0.], pick_mm=[0., 0.], inset_mm=0.,
                             axis_deg=0., tilt_deg=0., z_mm=0., calib=[0., 0., 0.],
                             rack=None, register=False, fit_mm=None, seed=0,
                             insert_samples=8, release_mm=8.2, record=True, until="place")
    vars(cfg).update(spec)
    if "rack_pose" in spec:
        cfg.rack = dst[0]
    out.mkdir(exist_ok=False)
    s = World(cfg)
    job = Insert(s)
    r = job.run(src, dst, until="place", record=True)
    pick, dest = (job.pick_hits, job.hits) if r["stages"]["pickup"] else (job.hits, {})
    r.update(settings=vars(cfg), contacts=job.hits, pick_contacts=pick, destination_contacts=dest,
             rib_wall_clearance=job.clearance, grid_fit=s.registration,
             calibration_mm=job.calibration, command_bias_mm=job.motion.bias*1000,
             stop_in_destination=job.checks.target(), inputs=inputs(s.tips),
             model_key=s.model_key, tips=s.tips, stock=s.stock, simulator=mj.__version__,
             physics_hz=s.hz, control_hz=120, observation_hz=30, floor_contact=s.floor_contact,
             probe_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    save(out/"report.json", r)
    save(out/"trace.json", job.trace)
    np.savez_compressed(out/"states.npz", qpos=job.frames, actions=job.actions, last=job.pre_step)
    print(out.parent.name, r["phase"], r["steps"], r.get("failure", "pass"),
          list(pick), list(dest), round(r["episode_wall_s"], 3), flush=True)
    if any(r["warnings"]) or r["initial_supported"] != 199:
        raise RuntimeError("Invalid initial inventory or solver warning")
    return r["success"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tips", choices=["slim"], required=True)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    settings = json.loads((args.out/"case.json").read_text())
    raise SystemExit(int(not execute(args.out/"result", args.tips, settings)))
