"""Design a common survey pose once from nominal fixture layout."""
import argparse
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from vial_task.environment import VialEnv
from mj_station.station import flange

p = argparse.ArgumentParser()
p.add_argument('--tips', choices=['slim'], required=True)
s = VialEnv(tips=p.parse_args().tips)
s.reset()
m, d = s.model, s.data
mount = np.eye(4)
mount[:3, :3] = d.camera("wrist").xmat.reshape(3, 3)
mount[:3, 3] = d.camera("wrist").xpos
mount = np.linalg.inv(flange(d)) @ mount
start = d.qpos[:6].copy()


def loss(q):
    d.qpos[:6] = q
    mj.mj_kinematics(m, d)
    pose = flange(d) @ mount
    return np.r_[pose[:3, 3] - desired, .2*R.from_matrix(pose[:3, :3] @ orient.T).as_rotvec()]


for yaw in [180, 0]:
    for height in [.36, .33, .29, .24]:
        for x in [.23, .135, .325]:
            desired = np.array([x, -.05 + (.021 if yaw else -.021), .89+height])
            orient = R.from_euler("z", yaw, degrees=True).as_matrix()
            sol = least_squares(loss, start, bounds=s.limits[:6].T)
            print(yaw, height, x, round(1000*np.linalg.norm(sol.fun), 4), sol.x.tolist(), flush=True)
