"""Dense, independent M2 worlds with a native per-solve Pick judge."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import subprocess
from hashlib import sha256
from tempfile import gettempdir, TemporaryDirectory

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from m2_retention import MIN_FINGER_NORMAL_N
from mj_station.station import Stop
from .starts import prepare
from vial_task.vector import FAILURES, VialBatch

FAULTS = (*FAILURES, "neighbor_cleared_mouth", "lost_opposed_pad_load",
          "bottom_below_dividers", "grip_slip", "unsupported_lift")
TICK = "solve_s left_N right_N floor_N bottom_in_slot_m base_x base_y base_z cap_x cap_y cap_z neighbor_m contact_mask peak_N distance_m fault".split()
# In the upright pick frame X follows the jaw axis and +Z points up.
SCALE = np.array([.000012, .000012, .00165, .00020, .00020])
WIDTH = (.007, .0084)
LOW = np.array([-.00030, -.00030, -.0006, -.005, -.005])
HIGH = np.array([.00030, .00030, .048545, .005, .005])


def build():
    wheel = Path(mj.__file__).parent
    src = Path(__file__).with_name("batch.c")
    key = sha256(src.read_bytes() + (src.parents[1]/"vial_ppo_v1/monitor.c").read_bytes() + (src.parents[1]/"vial_task/native.c").read_bytes() +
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
    lib.mixed_step.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_int, i, i, i, f, f, f, i, ct.c_int, f, f, f]
    lib.mixed_step.restype = None
    assert lib.tick_fields() == len(TICK) and lib.judge_fields() == 9
    return lib


class Physics:
    """Hold starts at the same commanded height. Clearance extends one rack pitch beyond it."""
    def __init__(self, cases, tips, horizon):
        n = self.n = len(cases)
        self.horizon = horizon
        self.cases = cases
        bank = {cases[0]: prepare(cases[0],tips)}
        self.start, self.prep = s, p = bank[cases[0]]
        rest = list(dict.fromkeys(cases))[1:]
        with ThreadPoolExecutor(max_workers=4) as pool:
            bank.update(zip(rest,pool.map(partial(prepare,tips=tips,shared=s),rest)))
        self.starts = [bank[c] for c in cases]
        self.arm = p.motion.arm
        self.pose = np.stack([self.arm.fk(w.data.ctrl[:6]) for w,_ in self.starts])
        self.heights = np.array([c.height*.001 for c in cases])
        self.yaws = np.array([a.plan["yaw_deg"] for _,a in self.starts])
        self.axes = Rotation.from_euler("z",self.yaws[:,None],degrees=True).as_matrix()
        self.tip = np.array(s.info["pinch_in_flange_m"])
        self.batch = b = VialBatch(n, workers=n, tips=tips)
        assert s.model_key == b.scene.model_key
        self.lib = build()
        self.ids = np.array([[w.target,w.boxes[w.src[0]],*w.fingers] for w,_ in self.starts],np.int32)
        c = s.contacts
        self.kinds = np.select([np.char.find(c.names, "_Dividers_") >= 0,
                                s.model.geom_bodyid > s.target, c.fingers,
                                np.char.startswith(c.names, "Box_")], [1, 2, 4, 8], 16).astype(np.int32)
        self.cfg = np.array([[w.local[w.src][2],w.height,MIN_FINGER_NORMAL_N,
                              a.checks.max_motion_mm*.001] for w,a in self.starts])
        self.stock = np.empty((n,198,5))
        for i,(w,a) in enumerate(self.starts):
            for rack, ids, initial, z in a.checks.neighbors:
                self.stock[i,ids-1] = np.column_stack((np.full(len(ids),w.boxes[rack]),initial,z))
        self.j = np.zeros((n,9))
        self.trace = np.zeros((n,horizon*24,len(TICK)))
        self.u = np.zeros((n,6))
        self.previous = np.zeros((n,6))
        self.reset_worlds(np.arange(n))

    def reset_worlds(self, ids):
        for i in ids:
            w,_ = self.starts[i]
            mj.mj_copyData(self.batch.data[i], self.batch.scene.model, w.data)
            self.batch._rows[i] = 0
            self.batch._rows[i,17:19] = [1 if w.src[0]=="A" else 2,w.contacts.floor_n]
        self.j[ids] = 0
        self.u[ids] = [0.,0.,0.,0.,0.,WIDTH[1]]
        self.u[ids,2] = self.heights[ids]
        self.previous[ids] = 0

    def target(self, i, u):
        pose = self.pose[i].copy()
        axes = self.axes[i]
        delta = axes @ Rotation.from_euler("xy",u[3:5]).as_matrix() @ axes.T
        pose[:3,:3] = delta @ self.pose[i,:3,:3]
        pose[:3,3] += axes @ u[:3] + (self.pose[i,:3,:3]-pose[:3,:3]) @ self.tip
        pose[2,3] -= self.heights[i]
        return pose

    def execute(self, action):
        if action.shape != (self.n, 6) or not np.isfinite(action).all() or np.abs(action).max() > 1:
            raise ValueError("Expected finite normalized B x 6 actions")
        hold = (self.u[:, 2] >= .036).astype(np.int32)
        proposed = self.u.copy()
        proposed[:, :5] += SCALE*action[:, :5]
        self.blocked = proposed[:,2]-np.clip(proposed[:,2],LOW[2],HIGH[2])
        proposed[:, :5] = np.clip(proposed[:, :5], LOW, HIGH)
        goal_width = WIDTH[0] + (action[:, 5]+1)*.5*(WIDTH[1]-WIDTH[0])
        proposed[:, 5] += .10*(goal_width-self.u[:, 5])
        commands = np.empty((self.n, 4, 7))
        for i, d in enumerate(self.batch.data):
            q = d.ctrl[:6]
            dest = self.arm.solve(self.target(i,proposed[i]), q)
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
        self.lib.mixed_step(b.scene.model._address, b._ptrs, self.n, self.ids,
                           b._roles, self.kinds, self.cfg, self.stock, commands, hold,
                           self.trace.shape[1], b._rows, self.trace, self.j)
        if (self.j[:, 5] == 1).any():
            raise Stop("solver_warning")
