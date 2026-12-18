"""One native M2 world. Reset selects an order, step commands the robot only."""

import json
import mujoco as mj
import numpy as np

from m2_layout import RESTING_GAP_M, SLOTS
from mj_station.station import Stop, routes
from .contacts import Contacts
from .model import INVENTORIES, SCENE, model_for
from .slim import SlimRoutes

CONTROL_HZ = 120
OBS_HZ = 30
RATES = (480, 720, 960, 1920, 3840)


ADDRESSES = {name: rack+slot for rack, _, _, slot in SLOTS
             for name in (rack+slot, rack+"/"+slot)}


def order(source, destination):
    src = ADDRESSES.get(source.upper())
    dst = ADDRESSES.get(destination.upper())
    if not src or not dst or src == dst:
        raise ValueError("Choose distinct rack/slot addresses, e.g. A/F5 and B/F6")
    return src, dst


class VialEnv:
    """Seven primary-arm targets, SI units. Simulated contact channels are separate."""

    def __init__(self, stock="dense", hz=720, *, tips="stock", builder=model_for):
        if stock not in INVENTORIES or hz not in RATES:
            raise ValueError(f"Expected dense or sparse stock and one of {RATES} Hz")
        self.info = json.loads((SCENE / "station.json").read_text())
        self.tips = tips
        self.model, self.model_key = builder(stock, tips=tips)
        m = self.model
        m.opt.enableflags |= mj.mjtEnableBit.mjENBL_SLEEP
        # Loaded racks can exhaust the original 32 Newton iterations. Keep
        # the tolerance and allow convergence on the coupled support solves.
        m.opt.iterations = 128
        m.opt.timestep = 1 / hz
        self.hz, self.stock = hz, stock
        self.data = d = mj.MjData(m)
        self.contacts = Contacts(m)
        self.reset_gap = self._configure_support()
        self.target = self.contacts.target
        self.zero = m.joint("free_0").qposadr[0]
        self.tubes = slice(self.target, self.target + (m.nq - self.zero) // 7)
        self.orders = routes()
        if tips == "slim":
            self.slim = SlimRoutes(m, self.info, self.orders, self.contacts.names)
        self.boxes = {r: m.body("Box_" + r).id for r in "AB"}
        self.half = self.info["geometry"]["rack"]["clear_width_m"] / 2
        self.height = self.info["height"]
        self.radius = self.info["radius"]
        self.depth = self.info["depths"]
        self.local = {}
        self.home = {}
        mj.mj_resetDataKeyframe(m, d, 0)
        mj.mj_kinematics(m, d)
        for slot, center in self.info["slots"].items():
            box = self.boxes[slot[0]]
            self.local[slot] = (center - d.xpos[box]) @ d.xmat[box].reshape(3, 3)
            self.home[slot] = np.array(center) + [0, 0, self.reset_gap - self.depth[slot[0]]]
        self.fingers = [m.body("Robot_gripper_link" + i).id for i in "12"]
        self.limits = m.actuator_ctrlrange[:7].copy()
        self.limits[6] *= 2

    def _configure_support(self):
        """Start the four-point foot under gravity without crossing the floor."""
        if self.hz == self.info["hz"]:
            return RESTING_GAP_M

        m = self.model
        floors = list(self.contacts.floors)
        # Both floors and all feet share the exported positive-format solref.
        tau, damping = m.geom_solref[floors[0]]
        d0 = m.geom_solimp[floors[0], 0]
        effective = max(tau, 2 * m.opt.timestep)  # MuJoCo refsafe
        sag = -m.opt.gravity[2] * (1 - d0) * (effective * damping)**2

        # Keep the soft onset. Under a squeeze compensate for the increase
        # in static deflection, proportional to (1 - d) * timeconst**2.
        # Floor priority selects this curve over the foot's generic response.
        m.geom_priority[floors] = 1
        m.geom_solimp[floors, 1] = 1 - (1 - d0) * (tau / effective)**2
        m.geom_solimp[floors, 2] = sag
        return RESTING_GAP_M - sag / 4

    @property
    def floor_contact(self):
        floor = next(iter(self.contacts.floors))
        return dict(reset_gap_m=self.reset_gap, solimp=self.model.geom_solimp[floor].tolist(),
                    priority=int(self.model.geom_priority[floor]))

    def plan_for(self, src, dst):
        if self.tips == "slim":
            return self.slim.plan(src, dst)
        return self.orders[src]

    def initial_state(self, src, dst):
        """Assign the detailed cap to the requested source once, before gravity."""
        stock = [src]
        if self.stock == "dense":
            stock.extend(a for a in self.home if a not in (src, dst))
        qpos = self.model.key_qpos[0].copy()
        tubes = qpos[self.zero:].reshape(-1, 7)
        tubes[:, :3] = [self.home[a] for a in stock]
        p = self.plan_for(src, dst)
        g = p["entry_gap_m"] / 2
        qpos[:8] = [*p["descent"][0], g, -g]
        return stock, qpos

    def reset(self, source="A/F5", destination="B/F6"):
        self.src, self.dst = order(source, destination)
        self.order, qpos = self.initial_state(self.src, self.dst)
        m, d = self.model, self.data
        mj.mj_resetDataKeyframe(m, d, 0)
        d.qpos[:] = qpos
        d.ctrl[:8] = qpos[:8]
        self.contacts.reset()
        self.ticks = 0
        mj.mj_forward(m, d)
        self.contacts.read(d)
        return self.observe()

    def observe(self):
        d = self.data
        return dict(q_rad=d.qpos[:6].copy(), velocity_rad_s=d.qvel[:6].copy(),
                    width_m=float(d.qpos[6]-d.qpos[7]), sim_pad_n=self.contacts.loads.copy())

    def step(self, action):
        """Advance one 120 Hz command. Return encoder state and simulated pad loads."""
        u = np.asarray(action, float)
        if (u.shape != (7,) or not np.isfinite(u).all() or
                (u < self.limits[:, 0]).any() or (u > self.limits[:, 1]).any()):
            raise ValueError("Expected six joint targets (rad) and full opening (m) within drive limits")
        self.command(u[:6], u[6])
        return self.observe()

    def command(self, q, width, monitor=None, frames=None):
        """Interpolate drive references only. Inspect every solved physical step."""
        m, d = self.model, self.data
        steps = self.hz // CONTROL_HZ
        start = d.ctrl[:8].copy()
        end = np.array([*q, width / 2, -width / 2])
        delta = end - start
        for i in range(1, steps + 1):
            d.ctrl[:8] = start + delta * (i / steps)
            # mj_step integrates last. Save qpos at the same instant as
            # the solved contacts and body transforms used by the trace.
            if frames is not None and i == steps:
                frames.append(d.qpos.copy())
            mj.mj_step(m, d)
            self.ticks += 1
            self.contacts.read(d)
            if monitor is not None:
                monitor()

    def mouth(self, slot):
        b = self.boxes[slot[0]]
        rot = self.data.xmat[b].reshape(3, 3)
        return self.data.xpos[b] + rot @ self.local[slot], rot

    def relative(self, slot):
        """Bottom and shaft axis in a moving rack's frame at the last force sample."""
        center, rot = self.mouth(slot)
        d = self.data
        return ((d.xpos[self.target] - center) @ rot, d.xmat[self.target, 2::3] @ rot)

    def ends_in_jaw(self):
        d = self.data
        middle = (d.xpos[self.fingers[0]] + d.xpos[self.fingers[1]]) / 2
        base = d.xpos[self.target] - middle
        return np.array([base, base + self.height*d.xmat[self.target, 2::3]]) @ (
            d.xmat[self.fingers[0]].reshape(3, 3))

    def stock_positions(self, rack):
        box = self.boxes[rack]
        return ((self.data.xpos[self.tubes] - self.data.xpos[box])
                @ self.data.xmat[box].reshape(3, 3))

    def solve_awake(self):
        """Refresh a solved sample at the actual integrated pose without advancing time."""
        m, d = self.model, self.data
        flags = m.opt.enableflags
        try:
            m.opt.enableflags &= ~int(mj.mjtEnableBit.mjENBL_SLEEP)
            mj.mj_forward(m, d)
            self.contacts.read(d)
        finally:
            m.opt.enableflags = flags

    def verify_inventory(self, expected):
        """After reset or solve_awake, require independent support for each expected vial."""
        m, d = self.model, self.data
        a, b = d.contact.geom.T
        loads = np.zeros(m.nbody)
        for floor, rack in self.contacts.floors.items():
            pos = self.stock_positions(rack)
            ids = np.array([i for i, addr in enumerate(expected) if addr[0] == rack], int)
            if len(ids) == 0:
                continue
            local = np.array([self.local[expected[i]] for i in ids])
            delta = pos[ids] - local
            if (np.abs(delta[:, :2]) >= self.half).any() or (delta[:, 2] >= 0).any():
                raise Stop("inventory_slot_mismatch")
            on_floor = ((a == floor) | (b == floor)) & (d.contact.efc_address >= 0)
            other = np.where(a[on_floor] == floor, b[on_floor], a[on_floor])
            np.add.at(loads, m.geom_bodyid[other], d.efc_force[d.contact.efc_address[on_floor]])
            if (loads[ids + self.target] <= 0).any():
                raise Stop("inventory_missing_floor_load")
        return len(expected)
