"""Physical bracket frame and nominal D415 RGB projection. Distances in mm."""
import numpy as np

# x, y are actual plate-hole center coordinates. The four fixing holes sit at ±25.
SITES = {
    "left_front": (6.5,-409.5),
    "right_front": (481.5,-409.5),
    "left_rear": (6.5,142.5),
    "right_rear": (481.5,117.5),
    "left_mid": (6.5,-259.5),
    "left_far": (6.5,292.5),
    "right_far": (481.5,292.5)
}
AIM = np.array([230.,-50.,903.])
FOV = np.array([69.,42.])
BASE_Z = 773.
CAM_DEPTH = 20.05


def pose(site,post,pitch=None):
    x,y = SITES[site]
    top = np.array([x,y,BASE_Z+10+post])
    delta = AIM-top
    # RGB lies 35 mm to camera left. Aim this optical center at the work volume.
    yaw = np.arctan2(delta[1],delta[0]) - np.arcsin(35/np.linalg.norm(delta[:2]))
    u = np.array([np.cos(yaw),np.sin(yaw),0.])
    v = np.array([-u[1],u[0],0.])
    z = np.array([0.,0.,1.])
    back = top+58*u+33*z
    if pitch is None:
        pitch = round(float(np.rad2deg(np.arctan2(back[2]-AIM[2],(AIM-back)@u))))
    angle = np.deg2rad(pitch)
    forward = np.cos(angle)*u-np.sin(angle)*z
    up = np.sin(angle)*u+np.cos(angle)*z
    eye = back+35*v+CAM_DEPTH*forward
    R = np.stack([-v,up,-forward],axis=1)
    return dict(site=site,post_mm=post,pitch_deg=pitch,yaw_deg=float(np.rad2deg(yaw)),
                top=top,face_center=back,eye=eye,u=u,v=v,z=z,up=up,forward=forward,R=R)


def project(p, xyz):
    cam = (np.asarray(xyz)-p["eye"])@p["R"]
    return cam[...,:2]/(-cam[...,2:3]*np.tan(np.deg2rad(FOV/2)))
