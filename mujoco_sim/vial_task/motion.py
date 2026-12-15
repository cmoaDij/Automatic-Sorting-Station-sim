"""Commands for the registered route and a measured in-hand transfer."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from m2_jaw import travel_samples
from mj_station.plan import ArmPath
from mj_station.station import Stop, flange
from .environment import CONTROL_HZ, OBS_HZ


class Motion:
    def __init__(self, env):
        self.env = env
        self.arm = ArmPath(env.model, mj.MjData(env.model), env.info)

    def move(self, delta, feed):
        start = self.env.data.ctrl[:6].copy()
        goal = self.arm.fk(start)
        goal[:3, 3] += delta
        return self.arm.cartesian(start, goal, feed=feed)

    def traverse(self, delta, feed, turn_deg):
        """Rotate about the measured payload only while clear of the racks."""
        if not turn_deg:
            return self.move(delta, feed)
        s = self.env
        q = s.data.ctrl[:6].copy()
        start = self.arm.fk(q)
        base = s.data.xpos[s.target]
        lever = start[:3, 3] - base
        angle = np.deg2rad(turn_deg)
        bow = np.zeros(3)
        if abs(turn_deg) > 180:
            # This station has a free turning corridor in front of both lids.
            # At Y = -160 mm the fourth joint can pass the middle of the turn.
            bow[1] = -.160 - (base[1] + delta[1]/2)
        # Bound the derivative along the quadratic, including its two ends.
        length = max(np.linalg.norm(delta - 4*bow), np.linalg.norm(delta + 4*bow))
        steps = int(np.ceil(max(length/.002, abs(angle)/.035)))
        path = [q]
        for t in np.linspace(0, 1, steps+1)[1:]:
            spin = Rotation.from_rotvec([0., 0., angle*t]).as_matrix()
            goal = start.copy()
            goal[:3, :3] = spin @ start[:3, :3]
            goal[:3, 3] += t*delta + 4*t*(1-t)*bow + spin @ lever - lever
            path.append(self.arm.solve(goal, path[-1]))
        # Same jump, joint-speed and cubic-sampling constraints as ArmPath.
        path = np.asarray(path)
        dq = abs(np.diff(path, axis=0))
        if dq.max() > .35:
            raise Stop("joint_jump")
        count = max(steps, int(np.ceil(length*45/feed)),
                    int(np.ceil(steps*45*np.max(dq/self.arm.speed))))
        grid = np.linspace(0, steps, count+1)
        return np.column_stack([np.interp(grid, np.arange(steps+1), x) for x in path.T])

    def align(self, height, feed):
        """Correct both tilt and translation using the last measured grasp.

        Leave yaw free. Rotate the measured shaft to the destination normal
        by the shortest arc. Only the flange target goes to the IK solver.
        """
        s = self.env
        center, box = s.mouth(s.dst)
        up = box[:, 2]
        axis = s.data.xmat[s.target, 2::3]
        cross = np.cross(axis, up)
        sine = np.linalg.norm(cross)
        correction = Rotation.from_rotvec(
            cross * (np.arctan2(sine, axis @ up) / sine) if sine else cross
        ).as_matrix()
        goal = flange(s.data)
        offset = goal[:3, 3] - s.data.xpos[s.target]
        goal[:3, :3] = correction @ goal[:3, :3]
        goal[:3, 3] = center + height*up + correction @ offset
        return self.arm.cartesian(s.data.ctrl[:6], goal, feed=feed)

    @staticmethod
    def samples(path):
        return travel_samples(np.asarray(path), CONTROL_HZ // OBS_HZ, True)
