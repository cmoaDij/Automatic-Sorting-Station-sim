"""Native simulation and independent rack-relative scoring for the M2 local cycle."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from m2_jaw import smooth_fraction, travel_samples
from m2_layout import current_routes

REST = 47.5e-6


class Stop(Exception):
    """A measured failure of a development episode."""


def routes():
    return {r["rack"] + r["slot"]: r for r in json.loads(current_routes().read_text())}


def flange(data, arm="Robot"):
    site = data.site(arm + "_flange")
    tf = np.eye(4)
    tf[:3, :3] = site.xmat.reshape(3, 3)
    tf[:3, 3] = site.xpos
    return tf


def seat(points, axis, radius, depth, half):
    """Return signed shaft margin and bottom clearance in the addressed cell."""
    slope = axis[..., :2] / np.where(axis[..., 2:] > 0, axis[..., 2:], 1)
    mouth = points[..., :2] - points[..., 2:] * slope
    foot = points[..., :2] + .0061 * axis[..., :2]
    extent = np.maximum(abs(mouth), abs(foot)) + radius * np.sqrt(1 + slope**2)
    return np.where(axis[..., 2] > 0, half - extent.max(axis=-1), -np.inf), points[..., 2] + depth


def seat_reasons(margin, gap, supported, span, worst):
    reasons = []
    if not supported:
        reasons.append("no_floor_load")
    if margin < 0:
        reasons.append("shaft_outside")
    if not 0 <= gap <= REST:
        reasons.append("floor_clearance")
    if span >= REST:
        reasons.append("not_stationary")
    if worst < 0:
        reasons.append("negative_separation")
    return reasons


def jaw(gap):
    return [gap / 2, -gap / 2]


class Station:
    def __init__(self, directory, sleep=True):
        directory = Path(directory)
        self.info = json.loads((directory / "station.json").read_text())
        self.model = m = mj.MjModel.from_binary_path(str(directory / "station.mjb"))
        if sleep:
            m.opt.enableflags |= mj.mjtEnableBit.mjENBL_SLEEP
        self.data = d = mj.MjData(m)
        self.hz = self.info["hz"]
        self.tick = self.hz // 30
        self.slots = list(self.info["slots"])
        self.centers = np.array(list(self.info["slots"].values()))
        self.half = self.info["geometry"]["rack"]["clear_width_m"] / 2
        self.zero = m.joint("free_0").qposadr[0]
        self.target = m.body("vial_0").id
        self.tubes = slice(self.target, self.target + len(self.slots))
        self.names = np.array([m.geom(g).name for g in range(m.ngeom)])
        self.pad = np.array([int(n[18]) if n.startswith("Robot_gripper_link") and "InnerPad" in n else 0
                             for n in self.names])
        self.robot = np.char.startswith(self.names, "Robot")
        self.finger = np.char.startswith(self.names, "Robot_gripper_link")
        self.payload = m.geom_bodyid == self.target
        self.force = np.empty(6)
        self.loads = np.zeros(2)
        self.orders = routes()
        mj.mj_resetDataKeyframe(m, d, 0)
        mj.mj_kinematics(m, d)
        self.home = d.qpos.copy()
        self.frames = {}
        for rack in "AB":
            b = d.body("Box_" + rack)
            self.frames[rack] = (b.xpos.copy(), b.xmat.copy().reshape(3, 3))

    def reset(self, addr, plan):
        m, d = self.model, self.data
        mj.mj_resetDataKeyframe(m, d, 0)
        i = self.slots.index(addr)
        self.rack = addr[0]
        self.depth = self.info["depths"][self.rack]
        self.box = m.body("Box_" + self.rack).id
        self.floor = m.geom("Box_" + self.rack + "_SlotFloor").id
        self.addr = addr
        # Only the geometry role is exchanged. No tube pose is assigned after reset.
        self.order = np.arange(len(self.slots))
        self.order[[0, i]] = [i, 0]
        stock = d.qpos[self.zero:].reshape(-1, 7)
        stock[:] = stock[self.order]
        bp, rot = self.frames[self.rack]
        self.local = (self.centers[i] - bp) @ rot
        neighbours = np.flatnonzero((np.max(abs(self.centers[self.order] - self.centers[i]), axis=1)
                                     <= self.info["geometry"]["rack"]["pitch_m"] + 1e-9)
                                    & (self.order != i))
        self.near = self.target + neighbours
        self.near_mouth = (self.centers[self.order[neighbours]] - bp) @ rot
        d.qpos[:8] = d.ctrl[:8] = np.r_[plan["descent"][0], jaw(plan["entry_gap_m"])]
        self.loads.fill(0)
        self.support = self.gripped = False
        self.worst = self.max_neighbour = 0.
        self.obstacles = set()
        self.dislodged = set()
        self.trace = []
        self.deepest = None
        self.phase = "reset"
        self.wall_load = 0.
        mj.mj_forward(m, d)

    def observe(self):
        d = self.data
        return dict(q_rad=d.qpos[:6].copy(), velocity=d.qvel[:6].copy(),
                    tracking_error=d.ctrl[:6]-d.qpos[:6], width_m=d.qpos[6]-d.qpos[7],
                    pad_n=self.loads.copy(), wall_n=self.wall_load)

    def relative(self):
        d = self.data
        rot = d.xmat[self.box].reshape(3, 3)
        return ((d.xpos[self.target] - d.xpos[self.box]) @ rot - self.local,
                d.xmat[self.target].reshape(3, 3)[:, 2] @ rot)

    def contacts(self):
        m, d = self.model, self.data
        c = d.contact
        a, b = c.geom.T
        self.loads.fill(0)
        self.wall_load = 0.
        self.gripped = False
        # Sleeping islands keep their last solved support. Recheck the
        # unconcealed contacts with sleep off at the end of each dwell.
        if d.body_awake[self.target] == 1:
            self.support = False
        touch = self.payload[a] | self.payload[b]
        unusual = (self.robot[a] ^ self.robot[b]) & ~touch
        for k in np.flatnonzero(unusual):
            self.obstacles.add(self.names[b[k] if self.robot[a[k]] else a[k]])
        for k in np.flatnonzero(touch):
            other = b[k] if self.payload[a[k]] else a[k]
            mj.mj_contactForce(m, d, k, self.force)
            normal = self.force[0]
            if self.finger[other]:
                self.gripped = True
                if self.pad[other]:
                    self.loads[self.pad[other]-1] += normal
                continue
            if self.robot[other]:
                self.obstacles.add(self.names[other])
            if other == self.floor:
                self.support |= normal > 0
            elif m.geom_bodyid[other] == self.box:
                self.wall_load += normal
            if c.dist[k] < self.worst:
                self.worst = float(c.dist[k])
                self.deepest = [self.phase, self.names[other], round(d.time, 6)]

    def advance(self, steps, sample=None):
        m, d = self.model, self.data
        for _ in range(steps):
            mj.mj_step(m, d)
            if d.warning.number.any():
                raise Stop("solver_warning_" + str(np.flatnonzero(d.warning.number).tolist()))
            self.contacts()
            near = d.xpos[self.near]
            delta = (near - d.xpos[self.box]) @ d.xmat[self.box].reshape(3, 3) - self.near_mouth
            self.max_neighbour = max(self.max_neighbour, float(np.max(delta[:, 2]) + self.depth))
            for idx in np.flatnonzero(delta[:, 2] > 0):
                self.dislodged.add(self.slots[self.order[self.near[idx] - self.target]])
            if sample is not None:
                sample()
            if self.obstacles:
                raise Stop("unexpected_robot_contact")
            if self.dislodged:
                raise Stop("neighbor_cleared_mouth")

    def step(self, q, width):
        self.data.ctrl[:8] = np.r_[q, jaw(width)]
        self.advance(self.tick)
        return self.observe()

    def log(self):
        obs = self.observe()
        pos, axis = self.relative()
        self.trace.append(dict(time=round(self.data.time, 6), phase=self.phase,
                               bottom_mm=(1000*pos).tolist(), axis=axis.tolist(),
                               pad_n=obs["pad_n"].tolist(), wall_n=obs["wall_n"],
                               width_mm=1000*obs["width_m"], error_rad=obs["tracking_error"].tolist()))

    def follow(self, phase, path, widths=None, monitor=None):
        self.phase = phase
        pts = np.array(path) if widths is None else np.column_stack((path, widths))
        for n, cmd in enumerate(travel_samples(pts, 8, True), 1):
            self.data.ctrl[:6] = cmd[:6]
            if widths is not None:
                self.data.ctrl[6:8] = jaw(cmd[6])
            self.advance(self.tick // 8)
            if n % 8 == 0:
                self.log()
                if monitor is not None:
                    monitor(self.observe())

    def grip(self, start, end, ticks):
        for t in range(1, ticks+1):
            self.data.ctrl[6:8] = jaw(start + (end - start)*smooth_fraction(t / ticks))
            self.advance(self.hz//120)
        self.log()

    def pickup(self, plan, result, close=True):
        self.follow("descent", plan["descent"], plan.get("descent_widths_m"))
        self.phase = "close"
        self.advance(self.hz//8)
        width = self.data.ctrl[6] - self.data.ctrl[7]
        self.grip(width, plan["closed_gap_m"] if close else width, 60)
        self.advance(self.hz//8)
        self.log()
        result["close_mm"] = self.trace[-1]["width_mm"]
        result["close_n"] = self.loads.tolist()
        base = self.relative()[0][2]
        if not (self.loads > 0).all():
            raise Stop("no_bilateral_grip")
        self.follow("lift", plan["lift"], monitor=retained)
        self.phase = "hold"
        for _ in range(15):
            self.advance(self.tick)
            self.log()
            retained(self.observe())
            if self.relative()[0][2] <= 0:
                raise Stop("bottom_below_dividers")
        result.update(pick=True, lift_mm=1000*(self.relative()[0][2]-base))

    def release(self, plan):
        self.phase = "release"
        self.grip(plan["closed_gap_m"], plan["entry_gap_m"], 30)
        self.follow("withdraw", plan["withdrawal"])

    def measure(self):
        self.phase = "dwell"
        self.advance(self.hz // 4 - 1)
        low = np.full(6, np.inf)
        high = -low
        margins, gaps, loads = [], [], []
        def sample():
            p, axis = self.relative()
            both = np.r_[p, p + axis*self.info["height"]]
            np.minimum(low, both, out=low)
            np.maximum(high, both, out=high)
            margin, gap = seat(p, axis, self.info["radius"], self.depth, self.half)
            margins.append(margin)
            gaps.append(gap)
            loads.append(bool(self.support and not self.gripped))
        self.advance(round(.6*self.hz)+1, sample)
        m, d = self.model, self.data
        flags = m.opt.enableflags
        try:
            m.opt.enableflags &= ~int(mj.mjtEnableBit.mjENBL_SLEEP)
            mj.mj_forward(m, d)
            self.contacts()
            sample()
        finally:
            m.opt.enableflags = flags
        self.log()
        span = float(np.linalg.norm((high-low).reshape(2, 3), axis=1).max())
        gap = min(gaps) if min(gaps)<0 else max(gaps)
        reasons = seat_reasons(min(margins), gap, all(loads), span, self.worst)
        if self.gripped:
            reasons.append("unreleased")
        return dict(place=not reasons, reasons=reasons, margin_um=min(margins)*1e6,
                    gap_um=gap*1e6, floor_load=all(loads), span_um=span*1e6)


def retained(obs):
    if not (obs["pad_n"] > 0).all():
        raise Stop("lost_pad_load")
