"""Inspect the portable MuJoCo scene and restore the captured home key."""
from argparse import ArgumentParser
from pathlib import Path
import time

import mujoco as mj
import numpy as np


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("take",nargs="?",choices=["A","A_start","B"],default="A")
    parser.add_argument("--check",action="store_true",help="Run a headless reset and settling check")
    parser.add_argument("--camera",default="ExternalReview",help="ExternalReview, Overhead, SideD415, wrist or RobotOpposite_OpticalView")
    args=parser.parse_args()
    xml=Path(__file__).resolve().with_name(f"take_{args.take}.xml")
    model=mj.MjModel.from_xml_path(str(xml))
    data=mj.MjData(model)
    mj.mj_resetDataKeyframe(model,data,model.key("home").id)
    mj.mj_forward(model,data)
    print("MuJoCo",mj.__version__,xml.name,model.nq,"coordinates,",model.ncam,"cameras")
    if args.check:
        mj.mj_step(model,data,nstep=144)
        assert np.isfinite(data.qpos).all() and not data.warning.number.any()
        print("Settled",data.time,"s")
        return
    from mujoco import viewer
    with viewer.launch_passive(model,data) as handle:
        handle.cam.type=mj.mjtCamera.mjCAMERA_FIXED
        handle.cam.fixedcamid=model.camera(args.camera).id
        print("Scene frozen at home. Select a camera with --camera.")
        while handle.is_running():
            handle.sync()
            time.sleep(.033)


if __name__=="__main__":
    main()
