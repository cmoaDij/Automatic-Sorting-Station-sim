"""Per-step safety and separate evidence for lift, transport and seating."""

import numpy as np

from m2_contact_motion import supported, terminal_result
from m2_retention import MIN_FINGER_NORMAL_N
from mj_station.station import Stop, seat


class Checks:
    def __init__(self, env):
        self.s = env
        self.lift_ends = []
        self.reference = None
        self.min_load = np.full(2, np.inf)
        self.max_drift = 0.
        self.terminal = []
        self.max_motion_mm = env.info["jaw"]["pad_thickness_mm"]
        self.depth = env.depth[env.dst[0]]
        self.neighbors = []
        for rack in "AB":
            ids = np.array([i for i, slot in enumerate(env.order) if i and slot[0] == rack], int)
            if ids.size:
                self.neighbors.append((rack, ids, env.stock_positions(rack)[ids],
                                       np.array([env.local[env.order[i]][2] for i in ids])))
        self.neighbor_motion = 0.

    def inventory(self):
        s = self.s
        for rack, ids, initial, z in self.neighbors:
            # A sleeping assembly has the same positions as its last solve.
            if not s.data.body_awake[s.boxes[rack]] and not s.data.body_awake[ids + s.target].any():
                continue
            positions = s.stock_positions(rack)[ids]
            self.neighbor_motion = max(self.neighbor_motion,
                                       np.linalg.norm(positions - initial, axis=1).max())
            if (positions[:, 2] >= z).any():
                raise Stop("neighbor_cleared_mouth")

    def retained(self, phase):
        s = self.s
        loads = s.contacts.loads
        np.minimum(self.min_load, loads, out=self.min_load)
        if loads.min() < MIN_FINGER_NORMAL_N:
            raise Stop("lost_opposed_pad_load")
        ends = s.ends_in_jaw()
        if phase == "lift":
            self.lift_ends.append(ends)
            return
        if phase == "hold" and s.relative(s.src)[0][2] <= 0:
            raise Stop("bottom_below_dividers")
        if self.reference is None:
            self.reference = ends
            ends = np.array(self.lift_ends)
        self.max_drift = max(self.max_drift, np.linalg.norm(ends-self.reference, axis=-1).max())
        if 1000*self.max_drift > self.max_motion_mm:
            raise Stop("grip_slip")

    def target(self):
        """Use the M2 floor and shaft criteria in the destination's live frame."""
        s = self.s
        p, axis = s.relative(s.dst)
        margin, gap = seat(p, axis, s.radius, self.depth, s.half)
        return dict(tube_base_in_slot_mm=1000*p, tube_axis_in_slot=axis,
                    gap_um=gap*1e6, immersed_wall_clearance_mm=margin*1000,
                    floor_normal_N=s.contacts.floor_n if s.contacts.floor == s.dst[0] else 0.)

    def require_support(self):
        row = self.target()
        if not supported(row, 1000*self.depth):
            raise Stop("target_not_supported")
        return row

    def released(self):
        if self.s.contacts.finger_touch:
            raise Stop("finger_still_touching")
        return self.require_support()

    def terminal_result(self):
        s = self.s
        bound = np.full(2, s.half)
        return terminal_result(self.terminal, s.height*1000, s.radius, (-bound, bound), self.depth*1000)
