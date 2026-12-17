"""Inspect the reverse side, then carry a preselected heading into the reader field."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from mj_station.station import Stop
from vial_ppo_stock_v1.motion import VERTICAL
from vial_ppo_stock_v1.scan_route import AIM,CAMERA,CLEARANCE,DISTANCE
from vial_task.motion import Motion

INSPECT_XYZ = (.39,-.19,1.01)
PITCH = 30.
SPEED = .30


def target(arm,tip,initial,xyz,pitch,yaw):
    frame = np.eye(4)
    a = np.deg2rad(yaw)
    axis = np.array([np.sin(a),-np.cos(a),0.])
    frame[:3,:3] = Rotation.from_rotvec(np.deg2rad(pitch)*axis).as_matrix()@VERTICAL
    frame[:3,3] = xyz-frame[:3,:3]@tip
    return arm.solve(frame,initial)


def go(e,dest,rate):
    m = e.plan
    delta = dest-m.q
    n = max(24,int(np.ceil(1.5*120*np.max(np.abs(delta)/np.minimum(rate,m.arm.speed)))))
    t = np.linspace(0,1,n+1)[1:,None]
    path = m.q + delta*t*t*(3.-2.*t)
    e.drive("present",((q,m.u[5]*.001) for q in path))
    m.q = dest.copy()
    m.flange = m.arm.fk(m.q)
    e.wait("present",8)


def inspect(e,views,out):
    e.route = e.plan.travel()
    phase,cmd = next(e.route)
    e.drive(phase,cmd)
    e.wait("brake",16)
    # Clearance waypoint. The band is above the device's viewing cone.
    e.position("present",CLEARANCE,.18)
    e.neutral = e.plan.q.copy()
    e.result["inspect_start"] = e.s.ticks
    e.turn(180.)
    goal = target(e.plan.arm,e.plan.tip,e.neutral,np.array(INSPECT_XYZ),PITCH,90.)
    goal[5] += np.pi
    go(e,goal,SPEED)
    e.result["inspect_step"] = e.s.ticks
    pair = views.pair(e.s.data.qpos)
    for name,frame in zip(("wrist","top"),pair):
        if not cv2.imwrite(str(out/f"{name}.png"),frame[:,:,::-1]):
            raise OSError(f"Cannot save {name}")
    np.save(out/"inspection.npy",e.s.data.qpos)
    return pair


def deliver(e,first):
    """Restore vertical, orient the print and keep that heading through the final move."""
    m = e.plan
    up = e.neutral.copy()
    up[5] += np.pi
    go(e,up,SPEED)
    if first!=180:
        e.turn(first)
    e.result["aligned_step"] = e.s.ticks
    pose = np.eye(4)
    pose[:3,:3] = VERTICAL
    pose[:3,3] = (CAMERA[0]-DISTANCE,CAMERA[1],AIM+m.tip[2])
    path = m.arm.cartesian(e.neutral,pose,feed=.04)
    e.neutral = path[-1].copy()
    path[:,5] += np.deg2rad(first)
    if (path[:,5]<m.arm.limits[0,5]).any() or (path[:,5]>m.arm.limits[1,5]).any():
        raise Stop("scan_out_of_range")
    m.q = path[-1].copy()
    m.flange = m.arm.fk(m.q)
    e.drive("present",((q,m.u[5]*.001) for q in Motion.samples(path)))
    e.wait("present",8)
    e.result["reader_entry"] = e.s.ticks
