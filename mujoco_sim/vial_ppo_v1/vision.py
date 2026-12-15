"""M2 wrist images. Only RGB, address and commanded heading enter tracking."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from vial_rgb_eval_v2.grid import ROWS
from vial_track_v2.tracker import Address, CapFlow


def address(name):
    return ["AB".index(name[0]), ROWS.index(name[1]), int(name[2:]) - 1]


class PickFlow(CapFlow):
    # v2's narrow Lucas-Kanade window reduces interference from moving fingers.
    window = 17


class PickRGB:
    """One tracker per lane. Seed from an unobstructed, upright pregrasp RGB."""

    def __init__(self, source, yaw):
        self.grid = Address(source, yaw, depth=0)
        self.flow = None

    def seed(self, rgb):
        self.grid.previous = None
        uv, _, _ = self.grid.update(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if uv is None:
            raise ValueError("Pregrasp RGB did not resolve the source lattice")
        self.reset(self.grid.previous)
        return uv

    def reset(self, origin):
        self.grid.previous = origin.copy()
        self.flow = None

    def update(self, rgb):
        context = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if self.flow is None:
            uv, _, _ = self.grid.update(bgr)
            if uv is not None:
                self.flow = PickFlow(uv, bgr)
        else:
            uv = self.flow.update(bgr)
        # An unresolved track has no crop. Do not substitute a projected
        # target, a stored pixel location or an annotation in either image.
        if uv is None or not ((uv >= 0) & (uv < rgb.shape[1::-1])).all():
            return context, np.zeros_like(context), np.full(2, np.nan)
        crop = cv2.getRectSubPix(rgb, (96, 96), tuple(uv))
        return context, crop, uv


class Wrist:
    """Serial EGL renderer over independent live states, no simulation stepping."""

    def __init__(self, count, tips, source="AF5", destination="BF6", yaw=180.):
        import mujoco as mj
        from vial_task.model import model_for

        if tips != "slim":
            raise ValueError("Pick PPO requires --tips slim")
        source, destination = source.replace("/", ""), destination.replace("/", "")
        cv2.setNumThreads(1)
        self.model, self.key = model_for("dense", visual=True, tips=tips)
        self.data = mj.MjData(self.model)
        self.renderer = mj.Renderer(self.model, 480, 640, max_geom=3500)
        self.pool = ThreadPoolExecutor(max_workers=min(2, count))
        self.addr = np.array(address(source) + address(destination), dtype=np.int64)
        self.trackers = [PickRGB(source, yaw) for _ in range(count)]
        self.frames = [None] * count
        self.uv = np.full((count, 2), np.nan)
        self.timestamps = np.full(count, np.nan)
        self.render_count = 0

    def render(self, qpos):
        import mujoco as mj

        # A dedicated visual model has the same qpos layout. Recompute poses
        # after integration, rather than use the previous tick's transforms.
        self.data.qpos[:] = qpos
        mj.mj_fwdKinematics(self.model, self.data)
        self.renderer.update_scene(self.data, camera="wrist")
        self.render_count += 1
        return self.renderer.render()

    def seed(self, qpos):
        # All curriculum lanes branch from one physical pregrasp approach.
        uv = self.trackers[0].seed(self.render(qpos))
        self.origin = self.trackers[0].grid.previous.copy()
        self.reset()
        return uv

    def reset(self, ids=None):
        for i in range(len(self.trackers)) if ids is None else ids:
            self.trackers[i].reset(self.origin)
            self.uv[i] = np.nan
            self.timestamps[i] = np.nan
            self.frames[i] = None

    def observe(self, data, ids=None):
        ids = range(len(self.trackers)) if ids is None else ids
        rgb = np.empty((len(ids), 96, 96, 3), dtype=np.uint8)
        crop = np.empty_like(rgb)
        # Only the owner thread touches EGL. CPU optical flow for one lane
        # runs while the next lane renders, before the next policy decision.
        jobs = []
        for i in ids:
            self.frames[i] = self.render(data[i].qpos)
            self.timestamps[i] = data[i].time
            jobs.append(self.pool.submit(self.trackers[i].update, self.frames[i]))
        for k, (i, job) in enumerate(zip(ids, jobs)):
            rgb[k], crop[k], self.uv[i] = job.result()
        return dict(rgb=rgb, crop=crop, addr=np.tile(self.addr, (len(ids), 1)))

    def close(self):
        self.pool.shutdown()
        self.renderer.close()
