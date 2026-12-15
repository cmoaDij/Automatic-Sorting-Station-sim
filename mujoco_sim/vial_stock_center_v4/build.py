"""Create an isolated simulator tree with an updated MuJoCo registration."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import tarfile
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .plate import extension

ARM = np.array([0., .075, .013])
SCANNER = np.array([0., -.050, 0.])
ARCHIVE_SHA = "b9d0fea9978ec84d31c68228a6fff073499f4f998539d70c5795fcec25509509"


def verify_layout(info):
    if (info.get("layout_shift_m") != dict(arm=ARM.tolist(),scanner=SCANNER.tolist())
            or "seam_y_m" not in info["arm_side_plate"]):
        raise RuntimeError("Source vial_stock_center_v4/env.sh to select the centered seam")


def build(archive, root):
    if sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Expected the original stock-center v1 distribution")
    root.mkdir()
    scene = root/"mujoco_sim/models/m2_registered"
    with tarfile.open(archive) as tar:
        names = [str((scene/name).relative_to(root)) for name in ("station.xml","station.json")]
        tree = ET.parse(tar.extractfile(names[0]))
        info = json.load(tar.extractfile(names[1]))
        tar.extractall(root, members=[m for m in tar if m.name not in names], filter="data")

    world = tree.find("worldbody")
    base = world.find("body[@name='Robot_base_link']")
    adapter = world.find("geom[@name='RobotMount_Adapter']")
    reader = world.find("camera[@name='ReadingView']")
    parts = [g for g in world.findall("geom") if g.get("name","").startswith("BarcodeScanner_")]
    if len(parts) != 32:
        raise ValueError("The scanner assembly changed")
    changes = {}
    for nodes, shift in (([base,adapter], ARM), ([reader,*parts], SCANNER)):
        for node in nodes:
            pos = np.fromstring(node.attrib["pos"],sep=" ")
            new = pos + shift
            node.set("pos"," ".join(format(value, ".15g") for value in new))
            changes[node.attrib["name"]] = dict(before_m=pos.tolist(),after_m=new.tolist())

    info["arm_side_plate"] = extension(scene,tree,changes)
    # The calibrated base is slightly tilted. Apply the table displacement in
    # the base frame when mapping the fixed rack into robot coordinates.
    rot = Rotation.from_quat(np.fromstring(base.attrib["quat"],sep=" "),scalar_first=True)
    rack = np.array(info["geometry"]["base_from_rack"])
    rack[:3,3] -= rot.inv().apply(ARM)
    info["geometry"]["base_from_rack"] = rack.tolist()
    flange = np.array(info["flanges"]["Robot"])
    flange[:3,3] += ARM
    info["flanges"]["Robot"] = flange.tolist()
    info["layout_shift_m"] = dict(arm=ARM.tolist(),scanner=SCANNER.tolist())
    tree.write(scene/"station.xml", encoding="utf-8")
    (scene/"station.json").write_text(json.dumps(info,indent=2))
    (root/"layout.json").write_text(json.dumps(dict(translations=changes,added=info["arm_side_plate"]),indent=2))
    print("Revised",len(changes),"XML positions",scene)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    build(args.archive,args.root)
