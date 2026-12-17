"""Inspect stock V4 runtime, RGB and a reference recording, without policy training."""
import argparse
from pathlib import Path
import json
import importlib.util
import sys

import cv2
import mujoco as mj
import numpy as np
import torch
from PIL import Image

from vial_stock_center_v4.station import Center
from vial_task.model import SCENE, inputs
from vial_rgb_eval_v2.grid import survey, caps
from .sensor import Cameras


def main(folder, recording):
    folder.mkdir()
    s = Center()
    s.reset("AF5", "BF6")
    assert s.verify_inventory(s.order) == 199 and s.tips == "stock"
    eye = Cameras()
    try:
        m = s.model
        cams = [eye.model.cam(i).name for i in range(eye.model.ncam)]
        assert {"SideD415", "wrist", "ReadingView"} <= set(cams)
        assert s.hz == 720 and np.isclose(m.opt.timestep, 1/720)
        assert len([i for i in range(m.njnt) if m.joint(i).name.startswith("free_")]) == 199
        before = dict(python=sys.version, executable=sys.executable, scene=str(SCENE),
                      inputs=inputs("stock"), dynamics=s.model_key, visual=eye.key,
                      packages={k:importlib.util.find_spec(k).origin for k in
                                ("vial_stock_center_v4", "vial_task", "mujoco", "torch", "cv2", "numpy")},
                      mujoco=mj.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(), cv2=cv2.__version__, cameras=cams,
                      inventory=199, tips=s.tips, lid_deg=125-np.rad2deg(s.data.qpos[s.lid_idx]),
                      base=m.body("Robot_base_link").pos, scanner=m.cam("ReadingView").pos,
                      seam=s.info["arm_side_plate"]["seam_y_m"], shift=s.info["layout_shift_m"],
                      dt=m.opt.timestep, control_hz=120, policy_hz=30, survey=s.survey)
        print(before)
        (folder/"runtime.json").write_text(json.dumps(before,indent=2,default=lambda x:x.tolist()))
        report = json.loads((recording/"report.json").read_text())
        assert report["model_key"] == s.model_key
        data = np.load(recording/"states.npz")
        wrist, side = eye.frames(s.data.qpos)
        Image.fromarray(wrist).save(folder/"wrist.png")
        Image.fromarray(side).save(folder/"side.png")
        view = survey(wrist[:,:,::-1])
        print("caps",len(caps(wrist[:,:,::-1])),view["AF5"], view["BF6"])
        for name,e in report["events"].items():
            i = e["step"]//6 - 1
            q = data["actions"][i]
            pose = s.ik.fk(q[:6])
            tcp = pose[:3,3] + pose[:3,:3] @ s.info['pinch_in_flange_m']
            print(name,i+1, np.round(tcp*1e3,5), "width", np.round(q[-1]*1000,6),
                  "bottom", np.round(np.array(e['bottom_m'])*1000,5))
            if name in ("settle","close","hold","brake","support","withdraw"):
                wrist,side = eye.frames(data["qpos"][(i+1)//4-1])
                Image.fromarray(wrist).save(folder/f"{name}_wrist.png")
                Image.fromarray(side).save(folder/f"{name}_side.png")
    finally:
        eye.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips", required=True, choices=["stock"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recording", type=Path, required=True)
    a=p.parse_args()
    main(a.out,a.recording)
