"""Pickup-only derivative. Keep the original solver, grip and first-fault judge."""
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np
from m2_jaw import travel_samples
from mj_station.run import save
from vial_robust.trial import Trial, World
from vial_task import model

from .sweep import manifest, parser, schedule


class Pickup(Trial):
    def follow(self, phase, path):
        if phase != "lift":
            return super().follow(phase, path)
        width = 2 * self.s.data.ctrl[6]
        points = travel_samples(np.asarray(path), self.s.cfg.lift_samples, True)
        self.drive(phase, ((q, width) for q in points))

    def monitor(self):
        super().monitor()
        if self.phase == "hold":
            s = self.s
            self.hold.append((s.relative(s.src)[0][2] * 1000,
                              np.linalg.norm(s.ends_in_jaw()-self.checks.reference, axis=1).max()*1000,
                              min(s.contacts.loads), self.sample()["tilt_deg"]))


def run(cfg, profile=Pickup):
    folder = cfg.output
    folder.mkdir()
    if cfg.relief:
        # Per-process asset selection, as in vial_map.taper. No change to registered inputs.
        model.SLIM_ASSET = Path(cfg.relief).resolve()
    s = World(cfg)
    s.slim.offset[2] += cfg.z_mm / 1000
    job = profile(s)
    job.hold = []
    r = job.run(cfg.source, cfg.destination, until="pickup", record=True)
    if job.hold:
        z, drift, pad, tilt = np.array(job.hold).T
        r["hold_metrics"] = dict(ticks=len(z), min_bottom_mm=z.min(), max_slip_mm=drift.max(),
                                 min_pad_n=pad.min(), max_tilt_deg=tilt.max())
    r.update(settings={k: v for k, v in vars(cfg).items() if k != "output"},
             contacts=job.hits, rib_wall_clearance=job.clearance, inputs=model.inputs(cfg.tips),
             model_key=s.model_key, simulator=mj.__version__, stock=s.stock, tips=s.tips,
             physics_hz=s.hz, control_hz=120, observation_hz=30, floor_contact=s.floor_contact,
             pick_command_delta_mm=s.slim.offset*1000, grid_fit=s.registration,
             probe_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    save(folder/"report.json", r)
    save(folder/"trace.json", job.trace)
    np.savez_compressed(folder/"states.npz", qpos=job.frames, actions=job.actions, last=job.pre_step)
    return r["success"]


def main():
    p = parser()
    jobs = p.add_mutually_exclusive_group(required=True)
    jobs.add_argument("--rows", type=int, nargs=2, metavar=("FIRST", "LAST"))
    jobs.add_argument("--cases", type=Path, help="Independent perturbations, one JSON array")
    p.add_argument("--samples", type=int, choices=range(4, 9), required=True)
    a = p.parse_args()
    if a.rows:
        first, last = a.rows
        if not 1 <= first <= last <= 1000:
            p.error("Rows are inclusive, 1 to 1000")
        cases = list(manifest())[first-1:last]
    else:
        import json
        cases = json.loads(a.cases.read_text())
    settings = [dict(lift_samples=a.samples, z_mm=0., relief=None) | row for row in cases]
    schedule(run, a, settings, stop_on_failure=bool(a.rows))


if __name__ == "__main__":
    main()
