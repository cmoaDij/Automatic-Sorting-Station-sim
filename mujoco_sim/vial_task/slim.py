"""Vertical M2 grasps with a bent finger root and an unmodified arm."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from mj_station.plan import ArmPath
from mj_station.station import Stop
from .model import SLIM_BEND_DEG

DEPTH_M = .011
ENTRY_M = 8.4e-3
LIFT_M = .036
# A half-degree on B leaves room for the in-hand correction at column 1.
# The nominal sixth joint there was within 0.04 degrees of its stop.
FACING = {"A": 180., "B": -179.5}
QUARTER = {"A": -90., "B": 90.}


class SlimRoutes:
    """Cache reusable joint paths per world without writing live qpos."""

    def __init__(self, model, info, orders, geom_names):
        self.arm = ArmPath(model, mj.MjData(model), info)
        # Keep the IK scratch pose independent of previous width and lid queries.
        self.clearance = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, self.clearance, 0)
        self.wrist = np.char.startswith(geom_names, "Robot_")
        self.lids = np.char.find(geom_names, "Lid_HandlingCollisions") >= 0
        self.info = info
        self.orders = orders
        self.seed = np.array(orders["AF5"]["grasp_joints"])
        self.pickups = {}
        self.quarter_ok = {}

    def pose(self, slot, yaw):
        # The bend is about the closing axis. Cancel it in the flange frame
        # before rotating the whole grasp about world Z.
        turn = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        bend = Rotation.from_euler("x", -SLIM_BEND_DEG, degrees=True).as_matrix()
        target = np.eye(4)
        target[:3, :3] = turn @ np.diag([1., -1., -1.]) @ bend
        top = self.info["geometry"]["rack"]["tube_top_m"]
        pinch = np.array(self.info["slots"][slot]) + [0, 0, top - DEPTH_M]
        target[:3, 3] = pinch - target[:3, :3] @ self.info["pinch_in_flange_m"]
        return target

    def start(self, pose, yaw):
        seed = self.seed.copy()
        seed[-1] = np.clip(seed[-1] - np.deg2rad(yaw), *self.arm.limits[:, -1])
        return self.arm.solve(pose, seed)

    def lid_clear(self, q):
        """Reject an otherwise reachable pose if the wrist enters an open lid."""
        d = self.clearance
        d.qpos[:8] = [*q, ENTRY_M/2, -ENTRY_M/2]
        mj.mj_fwdPosition(self.arm.m, d)
        a, b = d.contact.geom.T
        return not ((self.wrist[a] & self.lids[b]) | (self.lids[a] & self.wrist[b])).any()

    def quarter_reachable(self, slot):
        """Check both ends of the approach on the short wrist branch."""
        if slot not in self.quarter_ok:
            yaw = QUARTER[slot[0]]
            pose = self.pose(slot, yaw)
            try:
                q = self.start(pose, yaw)
                pose[2, 3] += LIFT_M + self.info["geometry"]["rack"]["pitch_m"]
                high = self.arm.solve(pose, q)
            except Stop as exc:
                if str(exc) != "no_ik":
                    raise
                self.quarter_ok[slot] = False
            else:
                self.quarter_ok[slot] = self.lid_clear(q) and self.lid_clear(high)
        return self.quarter_ok[slot]

    def headings(self, src, dst):
        a, b = src[0], dst[0]
        if a == b:
            return FACING[a], FACING[b]
        if self.quarter_reachable(dst):
            return FACING[a], QUARTER[b]
        if self.quarter_reachable(src):
            return QUARTER[a], FACING[b]
        # Both ends are near the open lids. Use a continuous long turn
        # through the free workspace in front of the racks.
        return FACING[a], FACING[b]

    def plan(self, src, dst):
        yaw, end = self.headings(src, dst)
        key = src, yaw
        if key not in self.pickups:
            pose = self.pose(src, yaw)
            lift = [self.start(pose, yaw)]
            for dz in np.linspace(0, LIFT_M, 19)[1:]:
                target = pose.copy()
                target[2, 3] += dz
                q = self.arm.solve(target, lift[-1])
                if np.max(abs(q - lift[-1])) > .35:
                    raise Stop("joint_jump")
                lift.append(q)
            # Begin 24 mm above the seated grasp. Lift 36 mm before hold.
            self.pickups[key] = dict(descent=lift[:13][::-1], lift=lift,
                                     entry_gap_m=ENTRY_M,
                                     closed_gap_m=self.orders[src]["closed_gap_m"])
        return self.pickups[key] | dict(yaw_deg=yaw, turn_deg=end-yaw, depth_m=DEPTH_M)
