"""Deployment motion interface. No simulated contact or object data enters this file."""
import numpy as np
from scipy.spatial.transform import Rotation

from mj_station.station import Stop
from vial_rgb_eval_v2.grid import CAP_Z, PITCH
from vial_rgb_eval_v2.survey import W
from vial_task.motion import Motion
from .sensor import locate

PINCH_Z = CAP_Z - 8.0
PICK_HOLD = 72
PICK_END = PICK_HOLD + 15
PLACE_END = 105
# Actuator units are mm, mm, mm, mrad, mrad and total width in mm.
SPAN = np.array([.16, .16, 3.2, 1.8, 1.8])
VERTICAL = np.diag([1.,-1.,-1.])


def local_pose(action, step):
    return SPAN*action[:5]


class MotionPlan:
    """Arm contains a kinematic solver with private scratch data, never the live world."""

    def __init__(self, arm, tip, survey, src, dst, wrist, *, register=locate):
        self.arm, self.tip = arm, np.asarray(tip)
        self.src, self.dst = src, dst
        self.xy = register(wrist,src,dst)
        self.q = survey.copy()
        self.flange = self.arm.fk(self.q)
        self.u = np.array([0.,0.,24.,0.,0.,W*1000])
        self.pick = True
        self.k = 0
        self.width = W*1000
        self.seat_origin = 0.
        self.local_pose = local_pose

    def pose(self, slot, u):
        x,y,z,rx,ry = u[:5]
        pose = np.eye(4)
        pose[:3,:3] = Rotation.from_rotvec([rx*.001,ry*.001,0.]).as_matrix() @ VERTICAL
        pinch = np.r_[self.xy[slot]+[x,y], PINCH_Z+z]*.001
        pose[:3,3] = pinch - pose[:3,:3] @ self.tip
        return pose

    def approach(self):
        self.flange = self.pose(self.src,self.u)
        end = self.arm.solve(self.flange,self.q)
        delta = end-self.q
        n = max(30,int(np.ceil(180*np.max(abs(delta)/self.arm.speed))))
        t = np.linspace(0,1,n+1)[1:,None]
        qs = self.q + delta*t*t*(3-2*t)
        self.q = end
        return [(q, W) for q in qs]

    def travel(self):
        """Loaded transfer referenced only to the two registered image positions."""
        for name,slot,z,feed in (("rise",self.src,36.+PITCH,.09),
                                 ("travel",self.dst,36.+PITCH,.15),
                                 ("entry",self.dst,36.,.06)):
            u = np.array([0.,0.,z,0.,0.,self.u[5]])
            self.flange = self.pose(slot,u)
            path = self.arm.cartesian(self.q,self.flange,feed=feed)
            self.q = path[-1].copy()
            self.u = u
            yield name, [(q,u[5]*.001) for q in Motion.samples(path)]
        self.pick = False
        self.k = 0
        self.width = self.u[5]

    def history(self):
        return np.array([self.k, *self.u, self.seat_origin], np.float32)

    def command(self, action):
        """Map a direct local policy output to four interpolated 120 Hz commands."""
        a = np.asarray(action, float)
        if a.shape != (6,) or not np.isfinite(a).all() or np.max(abs(a)) > 1.:
            raise ValueError("Expected six finite policy values in [-1, 1]")
        u = np.empty(6)
        u[:5] = self.local_pose(a,self.k)
        u[2] += self.u[2]
        if not -1.5 <= u[2] <= 48.545:
            raise Stop("travel_limit")
        # A bounded total width. A flat end region keeps an already clamped
        # jaw at its final pick width while the placement policy is holding.
        low = 7. if self.pick else self.width
        u[5] = low + (W*1e3-low)*np.clip(.5 + a[5]/1.6,0.,1.)
        self.flange = self.pose(self.src if self.pick else self.dst,u)
        q = self.arm.solve(self.flange,self.q)
        if (abs(q-self.q)*30 > self.arm.speed).any():
            raise Stop("joint_speed")
        cmds = list(zip(np.linspace(self.q,q,5)[1:],np.linspace(self.u[5],u[5],5)[1:]*.001))
        self.q, self.u = q,u
        self.k += 1
        if self.pick and self.k == 39:
            self.seat_origin = u[2]
        return cmds
