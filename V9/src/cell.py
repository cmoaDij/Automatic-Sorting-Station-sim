"""V9 gripper in the public MuJoCo station. No device interface."""

import json
import os
import sys
from copy import deepcopy
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from common import ROOT, sha

sys.path[:0] = [
    str(ROOT.parent / x) for x in ("mujoco_sim", "tasks/automatic_sorting_station")
]
from handoff_v5 import station
from mj_station.plan import ArmPath
from mj_station.station import Stop
from vial_task.environment import VialEnv
from vial_task.model import SCENE

MODEL = ROOT / "check/compiled"
SPEC = json.loads((MODEL / "model.json").read_bytes())
ENTRY = SPEC["entry_mm"] * 0.001
ADDRESSES = [r + s + str(i) for r in "AB" for s in "ABCDEFGHJK" for i in range(1, 11)]


def attach(tree, geometry, j):
    body = tree.find(f".//body[@name='Robot_gripper_link{j}']")
    for geom in body.findall("geom"):
        body.remove(geom)
    info = SPEC["jaws"][j - 1]
    matrix = np.asarray(info["inertia_kgm2"])
    inertia = body.find("inertial")
    inertia.attrib.clear()
    inertia.attrib.update(
        pos=station.vector(info["com_m"]),
        mass=str(info["mass_kg"]),
        fullinertia=station.vector(
            [*matrix.diagonal(), matrix[0, 1], matrix[0, 2], matrix[1, 2]]
        ),
    )

    def add(label, points, bearing=False):
        key = f"v9_{j}_{label}"
        ET.SubElement(
            tree.find("asset"), "mesh", name=key, vertex=station.vector(points.ravel())
        )
        props = {
            "name": f"Robot_gripper_link{j}_FingerCAD_{label}",
            "mesh": key,
            "type": "mesh",
            "mass": "0",
            "margin": "0",
            "group": "3",
            "rgba": "0 0 0 0",
            "friction": ".3655 .0001 .00001",
        }
        if bearing:
            # The material pair is the hard PLA surface and cap. Normal contact
            # parameters come from the same defaults as the rest of the fork.
            props.update(priority="1")
        ET.SubElement(body, "geom", **props)

    for name, verts in geometry.items():
        if name.startswith(f"c{j}_"):
            add(name[3:], verts)
    for k in range(1, 5):
        add(f"Bearing_{k}", geometry[f"land{j}_{k}"], True)


def compile_model(geometry, count):
    tree = station.scene_tree("A", False)
    tree.find("compiler").set("assetdir", os.path.relpath(SCENE))
    world = tree.find("worldbody")
    # Each vial is free. The source gets the detailed cap.
    for i in range(station.COUNT, count):
        other = deepcopy(world.find("body[@name='vial_1']"))
        other.set("name", f"vial_{i}")
        other.find("freejoint").set("name", f"free_{i}")
        for g in other.findall("geom"):
            name = g.get("name")
            if name.startswith("tube1_"):
                name = f"tube{i}_" + name[6:]
            else:
                name = name.removesuffix("_1") + f"_{i}"
            g.set("name", name)
        world.append(other)
    lid = world.find(".//body[@name='Box_BLid']")
    angle = 127.0
    R = Rotation.from_euler("y", -angle, degrees=True).as_matrix()
    lid.attrib.update(
        pos=station.vector([0.0, 0.0, 0.061] + station.PIVOT - R @ station.PIVOT),
        quat=station.quat(R),
    )
    lid.find("joint").set("range", station.vector([0.0, np.deg2rad(angle)]))
    for j in (1, 2):
        attach(tree, geometry, j)
    m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))
    for rack in "AB":
        m.key_qpos[0, m.joint(f"Box_{rack}Lid_hinge").qposadr[0]] = 0.0
    m.key_qpos[0, 8:16] = m.key_ctrl[0, 8:16] = station.PARK
    return m, sha(MODEL / "model.npz")


class FullRacks(VialEnv):
    count = 200
    bias_mm = 0.0
    bias_xy_mm = (0.0, 0.0)

    def __init__(self):
        with np.load(MODEL / "model.npz") as data:
            self.geometry = dict(data)
        super().__init__(
            "dense",
            1920,
            tips="v9",
            builder=lambda *a, **kw: compile_model(self.geometry, self.count),
        )
        self.info["jaw"].update(pad_thickness_mm=0.0, command_width_mm=SPEC["entry_mm"])
        assert SPEC["parts"] == 2 and SPEC["material"] == "PLA"
        assert not any(k.startswith("pad") for k in self.geometry)
        # The existing station uses contacts.pad as its force-channel mask.
        # Each channel here refers to a section of the same rigid jaw.
        assert not self.contacts.pad.any()
        for j in (1, 2):
            for k in range(1, 5):
                g = self.model.geom(f"Robot_gripper_link{j}_FingerCAD_Bearing_{k}").id
                self.contacts.pad[g] = j
        lands = self.contacts.pad > 0
        ref = self.model.geom("Robot_gripper_link1_FingerCAD_Toe_0_0").id
        for field in ("geom_solref", "geom_solimp", "geom_condim", "geom_friction"):
            values = getattr(self.model, field)
            assert np.all(values[lands] == values[ref])
        self.rigid = self.contacts.fingers & (self.contacts.pad == 0)
        assert self.model.neq == 0 and np.count_nonzero(self.contacts.pad) == 8
        assert set(self.home) == set(ADDRESSES)
        assert len(self.model.key_qpos[0, self.zero :]) == self.count * 7
        self.ik = ArmPath(self.model, mj.MjData(self.model), self.info)
        camera = np.eye(4)
        camera[:3, :3] = station.CV_TO_GL
        camera[:3, 3] = [0.230, -0.071, 1.220]
        flange = camera @ np.linalg.inv(station.REG["wrist"]["flange_from_cv_m"])
        self.start = self.ik.solve(
            flange, np.array([0.107, 1.067, -1.385, 1.439, 0.0486, 0.0836])
        )

    def initial_state(self, src, dst):
        stock = [src] + [
            s for s in self.home if s != src and (self.count == 200 or s != dst)
        ]
        q = self.model.key_qpos[0].copy()
        half = SPEC["entry_mm"] / 2000.0
        q[:8] = [*self.start, half, -half]
        q[self.zero :].reshape(self.count, 7)[:, :3] = [self.home[s] for s in stock]
        return stock, q

    def pose(self, src):
        frame = np.eye(4)
        frame[:3, :3] = Rotation.from_euler(
            "x", 17, degrees=True
        ).as_matrix() @ np.diag([1.0, -1.0, -1.0])
        # Match the existing 3.70 mm datum. Added tip length is in the mesh.
        z = self.info["geometry"]["rack"]["tube_top_m"] - 3.7 * 0.001
        point = self.info["slots"][src] + np.array([0.0, 0.0, z])
        frame[:3, 3] = point - frame[:3, :3] @ self.info["pinch_in_flange_m"]
        frame[:3, 3] += np.array([*self.bias_xy_mm, self.bias_mm]) * 0.001
        return frame

    def plan_for(self, src, dst):
        frame = self.pose(src)
        q = np.array(self.orders["AF5"]["grasp_joints"])
        path = []
        for h in np.linspace(0.0, 0.036, 19)[:13]:
            target = frame.copy()
            target[2, 3] += h
            q = self.ik.solve(target, q)
            path.append(q)
        if np.max(abs(np.diff(path, axis=0))) > 0.35:
            raise Stop("joint_jump")
        return {"descent": path[::-1]}
