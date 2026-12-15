"""Dense, independent M2 worlds with a native per-solve Pick judge."""
import ctypes as ct
from pathlib import Path
import subprocess
from hashlib import sha256
from tempfile import gettempdir, TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from m2_retention import MIN_FINGER_NORMAL_N
from mj_station.station import Stop
from vial_pick_v2.bridge import Start, Order
from vial_pick_v2.sweep import settings
from vial_task.transfer import Transfer
from vial_task.vector import FAILURES, VialBatch

FAULTS = (*FAILURES, "neighbor_cleared_mouth", "lost_opposed_pad_load",
          "bottom_below_dividers", "grip_slip", "unsupported_lift")
TICK = "solve_s left_N right_N floor_N bottom_in_slot_m base_x base_y base_z cap_x cap_y cap_z neighbor_m contact_mask peak_N distance_m fault".split()
# In the upright pick frame X follows the jaw axis and +Z points up.
SCALE = np.array([.000012, .000012, .00165, .00020, .00020])
WIDTH = (.007, .0084)
LOW = np.array([-.00030, -.00030, -.0006, -.005, -.005])
HIGH = np.array([.00030, .00030, .036, .005, .005])


def build():
    wheel = Path(mj.__file__).parent
    src = Path(__file__).with_name("monitor.c")
    key = sha256(src.read_bytes() + (src.parents[1]/"vial_task/native.c").read_bytes() +
                 mj.__version__.encode()).hexdigest()
    binary = Path(gettempdir())/f"pick-{key}.so"
    if not binary.exists():
        with TemporaryDirectory() as tmp:
            so = Path(tmp)/"monitor.so"
            subprocess.run(["cc", "-O3", "-ffp-contract=off", "-fPIC", "-std=c11", "-shared",
                        "-fopenmp", "-I", str(wheel/"include"), str(src),
                        str(wheel/f"libmujoco.so.{mj.__version__}"), "-lm", "-o", str(so)], check=True)
            so.replace(binary)
    lib = ct.CDLL(str(binary))
    i = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    f = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.pick_step.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_int, i, i, i, f, f, f, i, ct.c_int, f, f, f]
    lib.pick_step.restype = None
    assert lib.tick_fields() == len(TICK) and lib.judge_fields() == 9
    return lib


class Prepare(Transfer):
    """Run from the survey keyframe to a defined curriculum handover, unscored."""
    def pickup(self):
        s = self.s
        self.common = s.data.qpos.copy()
        Order.move_joints(self, "approach", self.plan["descent"][0])
        self.wait("settle", 15)
        if s.contacts.floor != s.src[0]:
            raise Stop("source_not_supported")
        self.above = s.data.qpos.copy()
        self.follow("descent", self.plan["descent"])
        self.wait("pause", 15)


class Physics:
    prepare_class = Prepare

    def __init__(self, n, tips, horizon, offset=(0., 0.)):
        self.n, self.horizon = n, horizon
        cfg = settings(dict(source="AF5", destination="BF6", lift_samples=6,
                            pick_mm=list(offset)), Path("."), tips)
        self.start = s = Start(cfg)
        self.prep = p = self.prepare_class(s)
        result = p.run("AF5", "BF6", until="pickup")
        if not result["success"]:
            raise RuntimeError(result)
        assert result["initial_supported"] == 199 and not s.contacts.finger_touch
        self.arm = p.motion.arm
        self.q0 = s.data.ctrl[:6].copy()
        self.pose = self.arm.fk(self.q0)
        self.tip = np.array(s.info["pinch_in_flange_m"])
        self.axes = Rotation.from_euler("z", p.plan["yaw_deg"], degrees=True).as_matrix()
        self.batch = b = VialBatch(n, workers=n, tips=tips)
        assert s.model_key == b.scene.model_key
        # Preserve solver caches, sleep states, velocities and control history on reset.
        self.lib = build()
        self.ids = np.array([s.target, s.boxes["A"], *s.fingers], np.int32)
        c = s.contacts
        self.kinds = np.select([np.char.find(c.names, "_Dividers_") >= 0,
                                s.model.geom_bodyid > s.target, c.fingers,
                                np.char.startswith(c.names, "Box_")], [1, 2, 4, 8], 16).astype(np.int32)
        self.cfg = np.array([s.local[s.src][2], s.height, MIN_FINGER_NORMAL_N,
                             p.checks.max_motion_mm*.001])
        self.stock = np.empty((198, 5))
        for rack, ids, initial, z in p.checks.neighbors:
            self.stock[ids-1] = np.column_stack((np.full(len(ids), s.boxes[rack]), initial, z))
        self.j = np.zeros((n, 9))
        self.trace = np.zeros((n, horizon*24, len(TICK)))
        self.u = np.zeros((n, 6))
        self.previous = np.zeros((n, 6))
        self.reset_worlds(np.arange(n))

    def reset_worlds(self, ids):
        for i in ids:
            mj.mj_copyData(self.batch.data[i], self.batch.scene.model, self.start.data)
        self.j[ids] = 0
        self.batch._rows[ids] = 0
        self.batch._rows[ids, 17:19] = [1, self.start.contacts.floor_n]
        self.u[ids] = [0., 0., 0., 0., 0., WIDTH[1]]
        self.previous[ids] = 0

    def target(self, u):
        pose = self.pose.copy()
        delta = self.axes @ Rotation.from_euler("xy", u[3:5]).as_matrix() @ self.axes.T
        pose[:3, :3] = delta @ self.pose[:3, :3]
        pose[:3, 3] += self.axes @ u[:3] + (self.pose[:3, :3]-pose[:3, :3]) @ self.tip
        return pose

    def execute(self, action):
        if action.shape != (self.n, 6) or not np.isfinite(action).all() or np.abs(action).max() > 1:
            raise ValueError("Expected finite normalized B x 6 actions")
        hold = (self.u[:, 2] >= HIGH[2]).astype(np.int32)
        proposed = self.u.copy()
        proposed[:, :5] += SCALE*action[:, :5]
        proposed[:, :5] = np.clip(proposed[:, :5], LOW, HIGH)
        goal_width = WIDTH[0] + (action[:, 5]+1)*.5*(WIDTH[1]-WIDTH[0])
        proposed[:, 5] += .10*(goal_width-self.u[:, 5])
        commands = np.empty((self.n, 4, 7))
        for i, d in enumerate(self.batch.data):
            q = d.ctrl[:6]
            dest = self.arm.solve(self.target(proposed[i]), q)
            if (abs(dest-q)*30 > self.arm.speed).any():
                raise Stop("joint_speed")
            commands[i, :, :6] = np.linspace(q, dest, 5)[1:]
            commands[i, :, 6] = np.linspace(self.u[i, 5], proposed[i, 5], 5)[1:]
        self.u[:] = proposed
        self.advance(commands, hold)
        return commands

    def advance(self, commands, hold):
        b = self.batch
        limits = b.scene.limits
        if (not np.isfinite(commands).all() or (commands < limits[:, 0]).any()
                or (commands > limits[:, 1]).any()):
            raise ValueError("Drive targets outside joint limits")
        if (self.j[:, 4]+24 > self.trace.shape[1]).any():
            raise RuntimeError("Reset required at the horizon")
        self.lib.pick_step(b.scene.model._address, b._ptrs, self.n, self.ids,
                           b._roles, self.kinds, self.cfg, self.stock, commands, hold,
                           self.trace.shape[1], b._rows, self.trace, self.j)
        if (self.j[:, 5] == 1).any():
            raise Stop("solver_warning")
