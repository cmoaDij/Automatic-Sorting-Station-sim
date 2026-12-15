"""Test an acceleration-continuous lift on the original 18 joint segments."""
from functools import partial

import numpy as np

from .motion import Pickup, run
from .sweep import manifest, parser, schedule


class Gentle(Pickup):
    def follow(self, phase, path):
        if phase != "lift":
            return super().follow(phase, path)
        # A quintic starts and ends at zero speed and acceleration. Six samples
        # give a lower peak rate than the original cubic at four per segment.
        count = len(path)-1
        t = np.arange(1, count*self.s.cfg.lift_samples+1)/(count*self.s.cfg.lift_samples)
        u = count*t**3*(10+t*(-15+6*t))
        points = np.stack([np.interp(u, np.arange(count+1), col) for col in np.array(path).T], axis=1)
        if np.max(abs(np.diff(np.vstack((path[0], points)),axis=0))*120/self.motion.arm.speed)>1:
            raise ValueError("Lift exceeds joint speed limit")
        width = 2*self.s.data.ctrl[6]
        self.drive(phase, ((q, width) for q in points))


if __name__ == "__main__":
    p = parser()
    p.add_argument("phase", choices=["test","pilot","expand"])
    a = p.parse_args()
    grid = list(manifest())
    # Keep BE1 and BA1 (-Y) in the pilot count.
    by_phase = {"test": [35,37], "pilot": [i for i in range(40) if i not in (35,37)],
                "expand": [i for i in range(40,len(grid)) if grid[i]["source"][0]=="B"]}
    cases = [dict(lift_samples=6, z_mm=0., relief=None, timing="quintic") | grid[i]
             for i in by_phase[a.phase]]
    schedule(partial(run, profile=Gentle),a,cases,stop_on_failure=True)
