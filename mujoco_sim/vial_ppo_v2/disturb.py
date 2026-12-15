"""Single-factor RGB transport probes. No simulation state or scoring inputs."""
from collections import deque

import cv2
import numpy as np

from vial_ppo_v1.vision import PickRGB, PickFlow
from vial_rgb_eval_v2.grid import PRINCIPAL

# Image-space biases use the earlier v2 calibration study. Exposure factors
# match the station's light sweep, applied here as a digital image gain.
PROBES = {
    "clean": "Unmodified RGB",
    "cy": "Principal y shifted by -0.25 pixel",
    "fx": "Horizontal focal length +0.1 percent about calibrated principal point",
    "dark": "8-bit RGB gain x0.85",
    "bright": "8-bit RGB gain x1.15 with saturation",
    "delay": "One policy period delay (33.3 ms), duplicate initial frame",
    "drop": "Drop three consecutive frames from step 30, repeat last received",
    "early_drop": "Drop three consecutive frames from step 2, repeat last received",
    "blackout": "Entire wrist frame obscured on steps 60 through 65",
    "patch": "96 px opaque gray square on last RGB estimate on steps 60 through 65",
    "early_patch": "96 px opaque gray square on last RGB estimate on steps 1 through 6",
}
OCCLUSION = {"blackout": 60, "patch": 60, "early_patch": 1}
DROPS = {"drop": 30, "early_drop": 2}


def perturb(rgb, case):
    if case in ("cy","fx"):
        scale = 1.001 if case == "fx" else 1.
        dy = -.25 if case == "cy" else 0.
        matrix = np.array([[scale, 0., PRINCIPAL[0]*(1-scale)], [0.,1.,dy]])
        return cv2.warpAffine(rgb,matrix,rgb.shape[1::-1],borderMode=cv2.BORDER_REPLICATE)
    if case in ("dark","bright"):
        return cv2.convertScaleAbs(rgb,alpha=.85 if case=="dark" else 1.15)
    return rgb


class Stream:
    """Single-lane wrist receiver with visual tracking across a visibility gap."""

    def __init__(self, case, seed_rgb, source, yaw, history=False):
        self.case = case
        self.detector = PickRGB(source, yaw)
        self.detector.seed(perturb(seed_rgb,case))
        self.queue = deque(maxlen=2)
        self.last_uv = None
        self.history = history
        self.last_crop = None
        self.last_crop_frame = None
        self.crop_age = None

    def receive(self, step, rgb):
        index,frame,context,crop,uv = self._track(step,rgb)
        self.crop_age = None
        if np.isfinite(uv).all():
            self.last_uv = uv.copy()
            self.last_crop = crop
            self.last_crop_frame = index
            self.crop_age = step-index
        elif self.history and self.last_crop is not None and step-self.last_crop_frame<=6:
            # Reuse only what the wrist previously saw. Keep UV invalid until
            # optical flow actually recovers, so audit losses remain visible.
            crop = self.last_crop
            self.crop_age = step-self.last_crop_frame
        return index,frame,context,crop,uv

    def _track(self, step, rgb):
        frame = perturb(rgb,self.case)
        if self.case in OCCLUSION and step in range(OCCLUSION[self.case], OCCLUSION[self.case]+6):
            if self.case == "blackout":
                frame = np.zeros_like(rgb)
            else:
                # Last available RGB center is fixed for the entire interruption.
                u,v = np.rint(self.last_uv).astype(int)
                frame = frame.copy()
                frame[max(0,v-48):v+48,max(0,u-48):u+48] = 127
        if self.case not in DROPS or step not in range(DROPS[self.case], DROPS[self.case]+3):
            self.queue.append((step,frame))
        index, frame = self.queue[0 if self.case=="delay" else -1]
        # A flat optical-flow window provides no displacement information.
        # Preserve the last valid feature template until texture returns.
        if self.last_uv is not None:
            patch = cv2.getRectSubPix(frame,(PickFlow.window,)*2,tuple(self.last_uv))
            if not np.ptp(patch,axis=(0,1)).any():
                context = cv2.resize(frame,(96,96),interpolation=cv2.INTER_AREA)
                return index,frame,context,np.zeros_like(context),np.full(2,np.nan)
        context,crop,uv = self.detector.update(frame)
        return index,frame,context,crop,uv
