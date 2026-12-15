"""A repeatable lateral transient at liftoff motivates a short feedforward arc."""
from functools import partial
from hashlib import sha256
from pathlib import Path

import numpy as np
from m2_jaw import travel_samples

from .motion import Pickup, run
from .sweep import manifest, parser, schedule


class Lead(Pickup):
    def follow(self, phase, path):
        if phase != "lift":
            return super().follow(phase, path)
        q = np.array(list(travel_samples(np.asarray(path), 6, True)))
        # The unperturbed B/E1 trace has -74 um Y displacement at tick 42 of
        # lift. Build a short pulse in commanded Cartesian Y only. No measurement
        # of gripped pose, contact, offset direction or magnitude enters here.
        arm = self.motion.arm
        for k in range(1, 16):
            u = min(k/5., (16-k)/11.)
            target = arm.fk(q[k-1])
            target[1,3] += self.s.cfg.lead_um * 1e-6 * u*u*(3-2*u)
            q[k-1] = arm.solve(target, q[k-1])
        if np.max(abs(np.diff(np.vstack((path[0], q)), axis=0))*120/arm.speed)>1:
            raise ValueError("Joint speed limit")
        width = 2*self.s.data.ctrl[6]
        self.drive(phase, ((point, width) for point in q))


if __name__ == "__main__":
    p = parser()
    p.add_argument("phase", choices=["test", "pilot", "expand"])
    a = p.parse_args()
    grid = [r for r in manifest() if r["source"].startswith("B")]
    faults = {"pick_BE1_ym", "pick_BA1_ym"}
    group = {"test": [r for r in grid if r["name"] in faults],
             "pilot": [r for r in grid[:20] if r["name"] not in faults],
             "expand": grid[20:]}[a.phase]
    cases = [dict(lift_samples=6, z_mm=0., relief=None, lead_um=45,
                  lead_sha256=sha256(Path(__file__).read_bytes()).hexdigest()) | row for row in group]
    schedule(partial(run, profile=Lead), a, cases, stop_on_failure=True)
