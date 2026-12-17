"""Synchronized camera rendering and image-only scene registration."""
import cv2
import mujoco as mj
import numpy as np

from mj_station.station import Stop
from vial_ppo_v1.vision import address
from vial_rgb_eval_v2.grid import Camera, NAMES, PITCH, CAP_Z, MOUTH_Z, survey
from vial_stock_center_v1.station import visual_model
from vial_track_v2.tracker import CELLS, Grid, MOUNT, FLIP, refine
from vial_rgb_eval_v2.grid import F, PRINCIPAL


class Cameras:
    def __init__(self):
        cv2.setNumThreads(1)
        self.model, self.key = visual_model()
        self.data = mj.MjData(self.model)
        self.wrist = mj.Renderer(self.model, 480, 640, max_geom=3500)
        self.side = mj.Renderer(self.model, 360, 640, max_geom=3500)

    def frames(self, qpos):
        self.data.qpos[:] = qpos
        mj.mj_fwdKinematics(self.model, self.data)
        self.wrist.update_scene(self.data, camera="wrist")
        self.side.update_scene(self.data, camera="SideD415")
        return self.wrist.render(), self.side.render()

    def close(self):
        self.side.close()
        self.wrist.close()


def locate(wrist, source, destination):
    """Fit both complete rack lattices before hand occlusion. Positions in mm."""
    bgr = cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR)
    cells = survey(bgr)
    if cells[source]["state"] != "occupied" or cells[destination]["state"] != "empty":
        raise Stop("rgb_order_unverified")
    cam = Camera.view(0)
    found = {}
    for slot in (source, destination):
        ids = [slot[0] + name for name in NAMES]
        visible = np.array([cells[k]["state"] == "occupied" for k in ids])
        # Average two complementary image measurements. Component centers
        # see the visible top face. Radial gradients align the full rim.
        scale = cam.eye[2] - CAP_Z
        origin = (cells[ids[0]]["xy"]-cam.eye[:2])*[1,-1]/scale
        fit = refine(bgr, Grid(cam.axes, PITCH/scale, origin, CELLS[visible]))
        ray = np.r_[(fit.origin+fit.step*CELLS[ids.index(slot)])*[1,-1], -1.]
        rim = cam.eye + (ray*PITCH/fit.step) @ fit.axes @ cam.axes.T
        found[slot] = (rim[:2] + cells[slot]["xy"])/2
    return found


def shaft_profile(side, xy):
    """Sample the expected exposed shaft and two flanks on the calibrated D415 image."""
    axes = np.array([[.86251014,.50603978,0.],[.25301989,-.43125507,-.8660254],
                     [-.4382433,.7469557,-.5]])
    eye = np.array([413.17505969,-362.20934245,1105.975])
    f = 180/np.tan(np.deg2rad(21))
    # Look above neighboring caps, below the fingers, after the requested 36 mm lift.
    line = np.c_[np.tile(xy,(8,1)),CAP_Z + np.linspace(2.,21.,8)]
    v = (line-eye) @ axes.T
    uv = v[:,:2]/v[:,2:]*f+[319.5,179.5]
    samples = np.repeat(uv[:,None,:],3,axis=1)
    samples[:,:,0] += (9.*f/v[:,2:])*np.array([-1.,0.,1.])
    rgb = cv2.remap(side,samples.astype(np.float32),None,cv2.INTER_LINEAR)
    # White plastic has a higher minimum channel than red caps and dark fingers.
    return rgb.min(-1).mean(0)


def held_in_view(before, after):
    """Require a new, locally brighter shaft before dispatching a loaded move."""
    return bool(after[1] > before[1] and after[1] > (after[0]+after[2])/2)


def wrist_uv(xy, z, flange):
    """Project the stored RGB estimate with commanded FK and fixed hand-eye calibration."""
    mount = np.array([-.010667902, -.078679104, .03858773-.00026])
    eye = flange[:3,3] + flange[:3,:3] @ mount
    axes = flange[:3,:3] @ MOUNT.as_matrix() @ FLIP
    ray = (np.r_[xy,z]*.001-eye) @ axes
    return PRINCIPAL + F*ray[:2]/ray[2]


def images(frames, uv):
    """Two full streams, plus the addressed crop predicted from the initial RGB fit."""
    wrist, side = frames
    rgb = np.concatenate([cv2.resize(frame,(96,96),interpolation=cv2.INTER_AREA)
                          for frame in (wrist,side)],axis=-1)
    crop = cv2.getRectSubPix(wrist,(96,96),tuple(uv.astype(np.float32)))
    return rgb,crop


def observation(frames, motion):
    slot = motion.src if motion.pick else motion.dst
    z = CAP_Z if motion.pick else MOUTH_Z
    uv = wrist_uv(motion.xy[slot], z, motion.flange)
    rgb,crop = images(frames,uv)
    return dict(rgb=rgb, crop=crop,
                addr=np.array(address(motion.src)+address(motion.dst),np.int64),
                command=motion.history())
