"""Matched motion derivative for the M2 two-center transfer experiment."""
import argparse
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from m2_jaw import travel_samples
from mj_station.run import save
from mj_station.station import Stop
from vial_robust.trial import Trial, World
from vial_task.model import inputs
from vial_task.slim import QUARTER
from .sweep import cases


class CenterTransfer(Trial):
    def compensate(self, path, late):
        """Cancel the repeatable Y drift inferred from zero-bias traces."""
        arm = self.motion.arm
        corrected = np.array(path, copy=True)
        for i, t in enumerate(np.linspace(0., 1., len(path))[1:], 1):
            shift = .000020*t*t*(3-2*t) if late else .000030*16*t*t*(1-t)*(1-t)
            pose = arm.fk(path[i])
            pose[1, 3] -= shift
            corrected[i] = arm.solve(pose, path[i])
        dq = abs(np.diff(corrected, axis=0))
        if dq.max() > .35 or np.max(dq/arm.speed)*1.5*120 > self.s.cfg.insert_samples:
            raise Stop("insertion_rate")
        return corrected

    def follow(self, phase, path):
        lateral = self.plan["yaw_deg"] == QUARTER["A"]
        if phase == "insert" and (lateral or self.s.dst[1] in "HJK"):
            path = self.compensate(path, lateral)
        # A lateral B pickup can brush the source divider during acceleration.
        if phase == "lift" and self.plan["yaw_deg"] == QUARTER["B"]:
            width = 2*self.s.data.ctrl[6]
            points = travel_samples(np.asarray(path), 5, True)
            self.drive(phase, ((q, width) for q in points))
        else:
            super().follow(phase, path)

    def wait(self, phase, commands):
        super().wait(phase, commands)
        if phase == "align" and self.plan["yaw_deg"] == QUARTER["A"]:
            # Correct the settled in-hand tilt before the shaft enters the cell.
            # Aim.align uses exactly the same biased mouth as the original.
            self.follow("entry", self.motion.align(.003, .06))
            super().wait(phase, commands)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips", choices=["slim"], required=True)
    p.add_argument("--case", required=True, help="Destination and world offset, e.g. BC5_xm")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--until", choices=["pickup", "seat", "place"], default="place")
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    src, dst, dx, dy = dict(cases())[a.case]
    cfg = argparse.Namespace(source=src, destination=dst, place_mm=[dx, dy], pick_mm=[0., 0.],
                             rack=None, inset_mm=0., axis_deg=0., tilt_deg=0., record=a.record,
                             tips=a.tips, until=a.until, hz=720, release_mm=8.2, insert_samples=8)
    out = a.output / "result"
    out.mkdir(parents=True, exist_ok=False)
    s = World(cfg)
    job = CenterTransfer(s)
    r = job.run(src, dst, until=a.until, record=a.record)
    r.update(settings=vars(cfg), contacts=job.hits, rib_wall_clearance=job.clearance,
             inputs=inputs(s.tips), model_key=s.model_key, tips=s.tips, stock=s.stock,
             simulator=mj.__version__, physics_hz=s.hz, control_hz=120, observation_hz=30,
             floor_contact=s.floor_contact, probe_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    save(out/"report.json", r)
    save(out/"trace.json", job.trace)
    if a.record:
        np.savez_compressed(out/"states.npz", qpos=job.frames, actions=job.actions, last=job.pre_step)
    print(a.case, r["phase"], r["steps"], r.get("failure", "pass"), list(job.hits), flush=True)
    raise SystemExit(int(not r["success"]))


if __name__ == "__main__":
    main()
