"""Separate M2 transverse rib relief. Build once or run one refined transfer."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from mj_station.station import flange, jaw, routes
from vial_task import model
from vial_task.build_tips import numbers
from vial_task.slim import ENTRY_M
from . import refined


def build(dest, straight):
    # Recover the working coordinates used in vial_task.build_tips.
    doc = ET.parse(model.SLIM_ASSET)
    m, _ = model.model_for("dense", tips="slim")
    d = mj.MjData(m)
    d.qpos[:8] = [*routes()["AF5"]["grasp_joints"], *jaw(ENTRY_M)]
    mj.mj_forward(m, d)
    info = json.loads((model.SCENE/"station.json").read_text())
    f = flange(d)
    origin = f[:3, 3] + f[:3, :3] @ info["pinch_in_flange_m"]
    bend = Rotation.from_euler("x", model.SLIM_BEND_DEG, degrees=True).as_matrix()
    axes = f[:3, :3] @ bend @ np.diag([1., -1., -1.])
    half = model.SLIM_HALF_WIDTH_MM
    for finger in (1, 2):
        body = d.body(f"Robot_gripper_link{finger}")
        rot = body.xmat.reshape(3, 3)
        parts = [f"rib_{bank}_{piece}" for bank in (0, 1) for piece in (0, 1)]
        if straight:
            parts.append("bridge")
        for part in parts:
            name = f"slim_{finger}_{part}"
            mesh = doc.find(f"./asset/mesh[@name='{name}']")
            vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
            xyz = 1000 * (body.xpos + vertices @ rot.T - origin) @ axes
            outer = np.isclose(abs(xyz[:, 1]), half, atol=1e-5, rtol=0.)
            if part == "bridge":
                outer &= np.isclose(xyz[:, 2], 19., atol=1e-5, rtol=0.)
            y, z = xyz[outer, 1], xyz[outer, 2]
            expected = [19., 19.] if part == "bridge" else [-.5, 19.]
            if not np.allclose([min(z), max(z)], expected):
                raise ValueError(f"Unexpected shape for {name}")
            relief = .050 if straight else .050 * (19.-z) / 19.5
            vertices[outer] -= np.outer(np.sign(y)*relief*.001, axes[:, 1] @ rot)
            mesh.set("vertex", numbers(vertices))
    if straight:
        doc.getroot().set("transverse_profile", "straight")
    doc.getroot().set("transverse_relief_mm", "0.050")
    with dest.open("xb") as f:
        doc.write(f, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--build", type=Path)
    group.add_argument("--asset", type=Path)
    p.add_argument("--straight", action="store_true", help="Extend relief to the lower bridge")
    a, rest = p.parse_known_args()
    if a.build:
        if rest:
            p.error("Build takes an output path only")
        build(a.build, a.straight)
        return
    if a.straight:
        p.error("--straight applies to --build only")
    # This entry point is used in a dedicated process. The original input
    # hashing, model cache and matching visual model all read the new asset.
    model.SLIM_ASSET = a.asset.resolve()
    import sys
    sys.argv[1:] = rest
    refined.main()


if __name__ == "__main__":
    main()
