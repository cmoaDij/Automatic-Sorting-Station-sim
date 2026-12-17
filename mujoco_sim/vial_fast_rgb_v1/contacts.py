"""Use the existing native contact calculation with the full V4 Python judge."""
import ctypes as ct
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from vial_task import contacts


def build(cache):
    src = Path(__file__).with_name("sample.c")
    station = Path(contacts.__file__).parent
    wheel = Path(mj.__file__).parent
    digest = sha256(src.read_bytes() + (station/"native.c").read_bytes()
                    + mj.__version__.encode()).hexdigest()
    lib = cache/f"sample-{digest}.so"
    if not lib.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as tmp:
            obj = Path(tmp)/"sample.so"
            subprocess.run(["cc", "-std=c11", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                            "-I", str(station), "-I", str(wheel/"include"), str(src),
                            str(wheel/f"libmujoco.so.{mj.__version__}"), "-lm", "-o", str(obj)],
                           check=True)
            obj.replace(lib)
    fn = ct.CDLL(str(lib)).sample_contacts
    fn.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
    fn.restype = ct.c_int
    return fn


class NativeContacts(contacts.Contacts):
    """Use native.c's vector roles. Re-read rejections with the exact diagnostic code."""

    def __init__(self, model, cache):
        self._state = np.zeros(6)
        super().__init__(model)
        self.loads = self._state[:2]
        role = np.zeros(model.ngeom, np.int32)
        role[self.robot] = 1
        role[self.fingers] = 2
        role[self.pad > 0] = self.pad[self.pad > 0] + 2
        for geom, rack in self.floors.items():
            role[geom] = 5 if rack == "A" else 6
        self._role = role
        self._args = (self.target, role.ctypes.data, self._state.ctypes.data)
        self._model = model._address
        self._sample = build(cache)

    def reset(self):
        self._state.fill(0)
        super().reset()

    def read(self, data):
        if self._sample(self._model, data._address, *self._args):
            super().read(data)
            raise RuntimeError("Native and reference contact readers disagree on rejection")
        self.floor = (None, "A", "B")[int(self._state[2])]
        self.floor_n = self._state[3]
        self.finger_touch = bool(self._state[4])
        self.worst = self._state[5]
