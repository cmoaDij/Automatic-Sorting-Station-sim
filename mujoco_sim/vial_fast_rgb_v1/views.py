"""Persistent EGL resources for the fixed V4 vision pipeline."""
import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from vial_ppo_stock_v1.reader import Reader, print_tile


def fixed_camera(model, name):
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = model.cam(name).id
    return cam


class StationViews:
    """One worker, one EGL context. No GL objects exist in the fork parent."""

    def __init__(self, model):
        cv2.setNumThreads(1)
        self.model = model
        self.data = mj.MjData(model)
        self.scene = mj.MjvScene(model, maxgeom=3500)
        self.opt = mj.MjvOption()
        self.gl = mj.GLContext(640, 480)
        self.gl.make_current()
        self.context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        self.wrist = fixed_camera(model, 'wrist')
        self.side = fixed_camera(model, 'SideD415')
        self.single = mj.MjrRect(0, 0, 640, 480)
        self.side_rect = mj.MjrRect(0, 0, 640, 360)
        self.buffer = np.empty((480, 640, 3), np.uint8)

    def set_pose(self, qpos):
        self.data.qpos[:] = qpos
        mj.mj_fwdKinematics(self.model, self.data)

    def draw(self, camera, rect):
        mj.mjv_updateScene(self.model, self.data, self.opt, None, camera,
                          mj.mjtCatBit.mjCAT_ALL, self.scene)
        mj.mjr_render(rect, self.scene, self.context)

    def frames(self, qpos):
        # Both viewports start at (0, 0) to preserve subpixel rasterization.
        self.set_pose(qpos)
        wrist = self.image(self.wrist)
        self.draw(self.side, self.side_rect)
        mj.mjr_readPixels(self.buffer[:360], None, self.side_rect, self.context)
        return wrist, self.buffer[359::-1].copy()

    def image(self, cam):
        self.draw(cam, self.single)
        mj.mjr_readPixels(self.buffer[:480], None, self.single, self.context)
        return self.buffer[479::-1].copy()

    def close(self):
        self.context.free()
        self.gl.free()


class InspectionViews:
    def __init__(self, views):
        self.views = views
        self.top = fixed_camera(views.model, 'Overhead')

    def pair(self, qpos):
        v = self.views
        v.set_pose(qpos)
        return v.image(v.wrist), v.image(self.top)


class ScannerOptics:
    """Internal optical buffer accessed by the existing CodePort decoder only."""

    def __init__(self, views):
        self.views = views
        self.cam = fixed_camera(views.model, 'ReadingView')
        self.tag = views.model.geom('tube0_QRCode')
        self.tag.sameframe[0] = mj.mjtSameFrame.mjSAMEFRAME_NONE
        self.offset = self.tag.pos.copy()
        self.rotation = Rotation.from_quat(np.roll(self.tag.quat, -1))
        self.texture = views.model.texture('print')

    install = Reader.install

    def configure(self, payload, angle):
        tile = print_tile(payload)
        start = int(self.texture.adr[0])
        model = self.views.model
        model.tex_data[start:start+3*tile.size].reshape(*tile.shape, 3)[:] = tile[:, :, None]
        mj.mjr_uploadTexture(model, self.views.context, self.texture.id)
        self.install(angle)

    def frame(self, qpos):
        self.views.set_pose(qpos)
        return self.views.image(self.cam)
