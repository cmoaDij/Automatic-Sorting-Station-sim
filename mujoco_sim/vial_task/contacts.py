"""Contact evidence from the last solved MuJoCo state, at every physics tick."""

import mujoco as mj
import numpy as np

from mj_station.station import Stop


class Contacts:
    def __init__(self, model):
        self.model = m = model
        self.names = np.array([m.geom(i).name for i in range(m.ngeom)])
        self.target = m.body("vial_0").id
        self.payload = m.geom_bodyid == self.target
        self.robot = np.char.startswith(self.names, "Robot")
        self.fingers = np.char.startswith(self.names, "Robot_gripper_link")
        self.pad = np.zeros(m.ngeom, int)
        for i in (1, 2):
            self.pad[np.char.startswith(self.names, f"Robot_gripper_link{i}_FingerCAD_InnerPad_")] = i
        self.floors = {m.geom(f"Box_{r}_SlotFloor").id: r for r in "AB"}
        self.force = np.empty(6)
        self.loads = np.zeros(2)
        self.reset()

    def reset(self):
        self.loads.fill(0)
        self.finger_touch = False
        self.floor = None
        self.floor_n = 0.
        self.worst = 0.

    def read(self, d):
        if d.warning.number.any():
            raise Stop(f"solver_warning:{np.flatnonzero(d.warning.number).tolist()}")
        self.loads.fill(0)
        # A sleeping assembly omits its internal contacts. Retain its last
        # solved support only while asleep. Final checks run with sleep off.
        if d.body_awake[self.target] == mj.mjtSleepState.mjS_AWAKE:
            self.floor = None
            self.floor_n = 0.
        self.finger_touch = False
        if d.ncon == 0:
            return
        c = d.contact
        a, b = c.geom.T
        touch = self.payload[a] | self.payload[b]
        if touch.any():
            self.floor = None
            self.floor_n = 0.
        unexpected = (self.robot[a] | self.robot[b]) & ~touch
        if unexpected.any():
            i = unexpected.argmax()
            raise Stop(f"robot_contact:{self.names[a[i]]}+{self.names[b[i]]}")
        for k in np.flatnonzero(touch):
            other = b[k] if self.payload[a[k]] else a[k]
            if self.fingers[other]:
                self.finger_touch = True
                pad = self.pad[other]
                if pad:
                    mj.mj_contactForce(self.model, d, k, self.force)
                    self.loads[pad-1] += self.force[0]
                continue
            if self.robot[other]:
                raise Stop(f"unexpected_grip:{self.names[other]}")
            self.worst = min(self.worst, float(c.dist[k]))
            if c.dist[k] < 0:
                raise Stop(f"negative_separation:{self.names[other]}")
            if self.model.geom_bodyid[other] > self.target:
                raise Stop(f"neighbor_contact:{self.names[other]}")
            if other in self.floors:
                mj.mj_contactForce(self.model, d, k, self.force)
                if self.force[0] > 0:
                    self.floor = self.floors[other]
                    self.floor_n += self.force[0]
