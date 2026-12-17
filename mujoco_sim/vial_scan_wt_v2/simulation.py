"""Sensor adapters for V4. Only the simulated device sees its internal optical buffer."""
import cv2
import mujoco as mj

from vial_ppo_stock_v1.scan_pixels import read_rgb
from vial_ppo_stock_v1.sensor import Cameras


class CodePort:
    """The supervisor can poll for a barcode string. No other data leaves this port."""

    def __init__(self, reader):
        self._reader = reader
        self._detector = cv2.QRCodeDetector()

    def poll(self, qpos):
        return read_rgb(self._reader.frame(qpos), self._detector)["decoded"]


class ScanViews:
    """Synchronous wrist and top RGB exposed only after the presentation move."""

    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.camera = mj.Renderer(model,480,640,max_geom=3500)

    def _render(self, name):
        self.camera.update_scene(self.data,camera=name)
        return self.camera.render()

    def wrist(self, qpos):
        self.data.qpos[:] = qpos
        mj.mj_fwdKinematics(self.model,self.data)
        return self._render("wrist")

    def pair(self, qpos):
        return self.wrist(qpos),self._render("Overhead")

    def close(self):
        self.camera.close()


class TransferViews(Cameras):
    """Keep the original wrist and D415 for the separate pick and place heads."""

    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.wrist = mj.Renderer(model,480,640,max_geom=3500)
        self.side = mj.Renderer(model,360,640,max_geom=3500)
