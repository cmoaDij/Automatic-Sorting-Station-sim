"""Persistent, headless MuJoCo worlds for synchronized policy sampling on Linux."""

import ctypes as ct
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from .environment import CONTROL_HZ, VialEnv, order
from .model import ROOT

FAILURES = ("ok", "solver_warning", "robot_contact", "unexpected_grip",
            "negative_separation", "neighbor_contact")


@lru_cache(maxsize=1)
def native():
    """Build once against the same headers and shared library as the Python wheel."""
    wheel = Path(mj.__file__).parent
    source = Path(__file__).with_name("native.c")
    key = sha256(source.read_bytes() + mj.__version__.encode()).hexdigest()
    cache = ROOT / ".cache" / "vial"
    binary = cache / f"step-{key}.so"
    if not binary.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as temp:
            obj = Path(temp)/"step.so"
            subprocess.run(["cc", "-std=c11", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                            "-fopenmp", "-I", str(wheel/"include"), str(source),
                            str(wheel/f"libmujoco.so.{mj.__version__}"), "-lm", "-o", str(obj)],
                           check=True)
            obj.replace(binary)
    lib = ct.CDLL(str(binary))
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    lib.vial_step.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_int, ints, ct.c_int, ints,
                              ct.c_int, doubles, ct.c_int, ints, doubles, doubles]
    lib.vial_step.restype = None
    return lib


class VialBatch:
    """A single policy process owns the batch. Each lane keeps its own MjData."""

    def __init__(self, count, *, workers, stock="dense", hz=720, tips="stock"):
        if not 1 <= workers <= count:
            raise ValueError("Expected 1 <= workers <= count")
        self.count, self.workers = count, workers
        self.scene = s = VialEnv(stock, hz, tips=tips)
        self.lib = native()
        self.data = [s.data] + [mj.MjData(s.model) for _ in range(count-1)]
        self._ptrs = (ct.c_void_p * count)(*(d._address for d in self.data))
        # Use the same contact masks as the single-world observer.
        c = s.contacts
        roles = np.zeros(s.model.ngeom, np.int32)
        roles[c.robot] = 1
        roles[c.fingers] = 2
        roles[c.pad > 0] = 2 + c.pad[c.pad > 0]
        for floor, rack in c.floors.items():
            roles[floor] = 5 if rack == "A" else 6
        self._roles = roles
        self._ids = np.arange(count, dtype=np.int32)
        self._rows = np.zeros((count, self.lib.vial_fields()))
        self._boxes = np.zeros((count, 2), np.int32)
        self._slots = np.empty((count, 2, 3))
        self._ready = False

    def _advance(self, ids, inputs, steps):
        s = self.scene
        self.lib.vial_step(s.model._address, self._ptrs, s.target, self._roles, len(ids), ids,
                           min(self.workers, len(ids)), inputs, steps, self._boxes, self._slots,
                           self._rows)
        # Advanced indexing returns an owned snapshot suitable for a rollout buffer.
        rows = self._rows[ids]
        obs = dict(q_rad=rows[:, :6], velocity_rad_s=rows[:, 6:12],
                   width_m=rows[:, 12], sim_pad_n=rows[:, 13:15])
        info = dict(min_pad_n=rows[:, 15:17], floor_id=rows[:, 17].astype(np.int32),
                    floor_n=rows[:, 18], finger_touch=rows[:, 19].astype(bool),
                    bottom_m=rows[:, 20:23], axis=rows[:, 23:26], time_s=rows[:, 26],
                    failure=rows[:, 27].astype(np.int32), worst_m=rows[:, 28],
                    source_m=rows[:, 29:32], destination_m=rows[:, 32:35],
                    destination_axis=rows[:, 35:38], sleeping=rows[:, 38].astype(bool))
        return obs, info

    def _selected(self, ids):
        if ids is None:
            ids = self._ids
        else:
            ids = np.asarray(ids)
            if (not self._ready or ids.ndim != 1 or ids.dtype.kind not in "iu"
                    or np.any(ids < 0) or np.any(ids >= self.count) or len(np.unique(ids)) != len(ids)):
                raise ValueError("Reset all lanes first, then select distinct valid indices")
            ids = np.ascontiguousarray(ids, dtype=np.int32)
        if not len(ids):
            raise ValueError("Select at least one lane")
        return ids

    def solve_awake(self, ids=None):
        """Refresh actual floor loads for selected lanes without advancing time."""
        if not self._ready:
            raise RuntimeError("Call reset(orders) first")
        chosen = self._selected(ids)
        opt = self.scene.model.opt
        flags = opt.enableflags
        try:
            opt.enableflags &= ~int(mj.mjtEnableBit.mjENBL_SLEEP)
            return self._advance(chosen, self._rows, -1)
        finally:
            opt.enableflags = flags

    def reset(self, orders, ids=None):
        """Pass one (source, destination) per selected lane, initially all lanes."""
        ids = self._selected(ids)
        if len(orders) != len(ids):
            raise ValueError("Expected one address pair per selected lane")
        pairs = [order(src, dst) for src, dst in orders]
        s = self.scene
        initial = np.empty((len(ids), s.model.nq))
        for i, (lane, pair) in enumerate(zip(ids, pairs)):
            initial[i] = s.initial_state(*pair)[1]
            self._boxes[lane] = [s.boxes[a[0]] for a in pair]
            self._slots[lane] = [s.local[a] for a in pair]
        result = self._advance(ids, initial, 0)
        self._ready = True
        return result

    def step(self, actions):
        """Advance all live lanes by one 120 Hz command. Failures latch until reset."""
        if not self._ready:
            raise RuntimeError("Call reset(orders) first")
        u = np.ascontiguousarray(actions, dtype=np.float64)
        limits = self.scene.limits
        if (u.shape != (self.count, 7) or not np.isfinite(u).all()
                or (u < limits[:, 0]).any() or (u > limits[:, 1]).any()):
            raise ValueError(f"Expected ({self.count}, 7) finite joint and width targets within drive limits")
        return self._advance(self._ids, u, self.scene.hz // CONTROL_HZ)
