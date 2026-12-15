"""Local motion search in a private kinematic copy of the full station."""

from collections import Counter
from itertools import pairwise

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .station import Station, Stop, flange, jaw


class ArmPath:
    """Solve arm paths on scratch data, independently of the live dynamics."""

    def __init__(self, model, data, info):
        self.m, self.d = model, data
        self.jac = np.empty((6, model.nv))
        self.speed = np.array([x["speed"] for x in info["drives"]["Robot"]])
        self.select("Robot")

    def select(self, arm):
        self.arm = arm
        self.start = 0 if arm == "Robot" else 8
        self.q = slice(self.start, self.start+6)
        self.limits = self.m.jnt_range[self.q].T
        self.site = self.m.site(arm+"_flange").id

    def fk(self, q):
        self.d.qpos[self.q] = q
        mj.mj_kinematics(self.m, self.d)
        return flange(self.d, self.arm)

    def derivative(self):
        mj.mj_comPos(self.m, self.d)
        mj.mj_jacSite(self.m, self.d, self.jac[:3], self.jac[3:], self.site)
        return self.jac[:, self.q]

    def solve(self, target, seed):
        q = np.array(seed)
        for _ in range(45):
            now = self.fk(q)
            error = np.r_[target[:3, 3] - now[:3, 3],
                          Rotation.from_matrix(target[:3, :3] @ now[:3, :3].T).as_rotvec()]
            J = self.derivative()
            if np.linalg.norm(error) < 1e-7:
                if np.linalg.cond(J) > 30:
                    raise Stop("ill_conditioned")
                return q
            step = np.linalg.lstsq(J, error, rcond=1e-6)[0]
            q = np.clip(q + step / max(1., abs(step).max() / .35), *self.limits)
        raise Stop("no_ik")

    def cartesian(self, start, target, *, feed=None):
        pose = self.fk(start)
        delta = target[:3, 3] - pose[:3, 3]
        rv = Rotation.from_matrix(target[:3, :3] @ pose[:3, :3].T).as_rotvec()
        steps = max(1, int(np.ceil(np.linalg.norm(delta)/.002)),
                    int(np.ceil(np.linalg.norm(rv)/.035)))
        path = [np.asarray(start)]
        for t in np.linspace(0, 1, steps+1)[1:]:
            T = pose.copy()
            T[:3, 3] += t*delta
            T[:3, :3] = Rotation.from_rotvec(rv*t).as_matrix() @ pose[:3, :3]
            path.append(self.solve(T, path[-1]))
        if np.max(abs(np.diff(path, axis=0))) > .35:
            raise Stop("joint_jump")
        # A cubic ease-in/out reaches 1.5 times mean speed.
        n = max(steps, int(np.ceil(steps*45*np.max(abs(np.diff(path, axis=0))/self.speed))))
        if feed:
            n = max(n, int(np.ceil(np.linalg.norm(delta)*45/feed)))
        return np.stack([np.interp(np.linspace(0, steps, n+1), np.arange(steps+1), x)
                         for x in np.asarray(path).T], axis=1)


class Planner(ArmPath):
    def __init__(self, folder):
        self.scene = s = Station(folder, sleep=False)
        super().__init__(s.model, s.data, s.info)
        m = s.model
        # Cull background-background pairs in the private query model only.
        # Keep full robot/self, robot-stock, payload and stationary arm contacts.
        moving = s.robot | s.payload
        m.geom_contype[~moving] = 0
        for b in range(m.nbody):
            if not moving[m.geom_bodyid == b].any():
                m.body_contype[b] = 0
        self.tip = np.array(s.info["pinch_in_flange_m"])

    def check(self, q, gap, held=None, touch=False):
        s, m, d = self.scene, self.m, self.d
        if (q < self.limits[0]).any() or (q > self.limits[1]).any():
            raise Stop("joint_limit")
        d.qpos[self.start+6:self.start+8] = jaw(gap)
        f = self.fk(q)
        if np.linalg.cond(self.derivative()) > 30:
            raise Stop("ill_conditioned")
        if held is not None:
            t = f @ held
            d.qpos[s.zero:s.zero+3] = t[:3, 3]
            d.qpos[s.zero+3:s.zero+7] = Rotation.from_matrix(t[:3, :3]).as_quat(scalar_first=True)
            mj.mj_kinematics(m, d)
        mj.mj_collision(m, d)
        pads = set()
        for i, (a, b) in enumerate(d.contact.geom):
            if s.payload[b]:
                a, b = b, a
            if s.payload[a]:
                if s.finger[b] and (touch or held is not None):
                    if s.pad[b]:
                        pads.add(s.pad[b])
                    continue
                if not s.robot[b] and (held is None or d.contact.dist[i] >= 0):
                    continue
            elif not (s.robot[a] or s.robot[b]):
                continue
            raise Stop(f"collision:{s.names[a]}+{s.names[b]}")
        return pads

    def path(self, points, gap, held=None, widths=None, touch=False):
        points = np.asarray(points)
        for i, (a, b) in enumerate(pairwise(points)):
            if abs(a-b).max() > .35:
                raise Stop("joint_jump")
            for t in np.linspace(0, 1, 5):
                width = gap if widths is None else (1-t)*widths[i] + t*widths[i+1]
                self.check(a+(b-a)*t, width, held, touch or width < gap)

    def alternate(self, plan, yaw, tilt):
        f = self.fk(plan["grasp_joints"])
        center = f[:3, 3] + f[:3, :3] @ self.tip
        f[:3, :3] = Rotation.from_euler("zy", [yaw, tilt], degrees=True).as_matrix() @ f[:3, :3]
        f[:3, 3] = center - f[:3, :3] @ self.tip
        q = self.solve(f, plan["grasp_joints"])
        self.check(q, plan["entry_gap_m"])
        f[2, 3] += .036
        lift = self.cartesian(q, f)
        return dict(grasp_joints=q, descent=lift[:13][::-1], lift=lift,
                    entry_gap_m=plan["entry_gap_m"], closed_gap_m=plan["closed_gap_m"])

    def verify(self, p):
        s = self.scene
        opened, closed = p["entry_gap_m"], p["closed_gap_m"]
        self.path(p["descent"], opened, widths=p.get("descent_widths_m"))
        q = p["grasp_joints"]
        for w in np.linspace(opened, closed, 1+int(np.ceil((opened-closed)/.00025))):
            pads = self.check(np.asarray(q), w, touch=True)
        if len(pads) != 2:
            raise Stop("missing_opposed_pad_geometry")
        tube = np.eye(4)
        tube[:3, 3] = self.d.qpos[s.zero:s.zero+3]
        held = np.linalg.solve(self.fk(q), tube)
        self.path(p["lift"], closed, held)
        # Reverse the already checked extraction for a symmetric nominal return.
        # The live RGB-D controller replaces this path after observing the load.
        return dict(p, return_path=p["lift"][::-1], withdrawal=p["descent"][::-1])

    def opposite(self, plan):
        # Does the stock opposite tool reach a downward pre-approach pose?
        # Report separately from vial graspability. The primary is parked.
        s = self.scene
        goal = self.fk(plan["descent"][0])
        self.d.qpos[:8] = s.home[:8]
        self.select("RobotOpposite")
        errors = Counter()
        try:
            for yaw in (180, 90, -90, 0):
                T = goal.copy()
                T[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ T[:3, :3]
                for seed in (plan["descent"][0], s.home[8:14], [0, 1.9, -1.2, 0, -.55, 0]):
                    try:
                        q = self.solve(T, seed)
                        path = np.linspace(s.home[8:14], q, 1+int(np.ceil(abs(q-s.home[8:14]).max()/.05)))
                        self.path(path, .04)
                        return dict(reachable=True, yaw=yaw, joints=q.tolist())
                    except Stop as exc:
                        errors[str(exc)] += 1
            return dict(reachable=False, rejected=dict(errors))
        finally:
            self.d.qpos[8:16] = s.home[8:16]
            self.select("Robot")

    def plan(self, addr, report):
        s = self.scene
        p = s.orders[addr]
        s.reset(addr, p)
        report["opposite"] = self.opposite(p)
        rejected = []
        for yaw, tilt in [(0, 0), (90, 0), (-90, 0), (180, 0), (0, 12), (0, -12),
                          (45, 0), (-45, 0), (90, 12), (-90, -12)]:
            self.d.qpos[s.zero:s.zero+7] = np.r_[s.centers[s.slots.index(addr)][:2],
                                                s.centers[s.slots.index(addr)][2]-s.depth+17e-6, 1, 0, 0, 0]
            try:
                route = p if not (yaw or tilt) else self.alternate(p, yaw, tilt)
                selected = self.verify(route)
                report.update(offset_deg=[yaw, tilt], rejected=rejected)
                return selected
            except Stop as exc:
                rejected.append([yaw, tilt, str(exc)])
        report["rejected"] = rejected
        raise Stop("no_clear_path")
