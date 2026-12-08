"""Associate wrist LK tracks with the observed divider plane of one addressed slot."""

import cv2
import numpy as np

from station_geometry import MotionError
from vision import red_mask, slot_indices


def paint(frame, pixel, radius, outline=None):
    image = frame.copy()
    # The inherited encoder uses excess green as an unambiguous goal channel.
    image[:, :, 1] = np.minimum(image[:, :, 1], np.maximum(image[:, :, 0], image[:, :, 2]))
    if pixel is not None:
        center = tuple(np.rint(pixel).astype(int))
        if outline is None:
            cv2.circle(image, center, radius, (35, 230, 45), 3, cv2.LINE_AA)
        else:
            ink = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.circle(ink, center, radius, 255, 3, cv2.LINE_AA)
            corners = np.rint(outline).astype(np.int32)
            cv2.polylines(ink, [corners], True, 255, 2, cv2.LINE_AA)
            # The addressed hole can project onto a cap in a nearer row.
            # Paint only the visible parts of its aperture in that case.
            ink[red_mask(frame)] = 0
            image[ink > 0] = (35, 230, 45)
    rgb = cv2.cvtColor(cv2.resize(image, (80, 60), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return rgb, image


class SlotFlow:
    def __init__(self, vision, rack, slot, nominal):
        self.vision = vision
        self.axes = rack[:3, :2]
        self.nominal = nominal.copy()
        self.center = nominal.copy()
        self.pitch = vision.rack["pitch_m"]
        row, col = slot_indices(slot)
        offsets = sorted(((r,c) for r in range(-2,3) for c in range(-2,3) if r*r+c*c <= 4),
                         key=lambda pair: pair[0]**2 + pair[1]**2)
        self.neighbors = [(dr, dc) for dr, dc in offsets
                          if 0 <= row + dr < 10 and 0 <= col + dc < 10]
        self.far_cells = sorted(((r - row, c - col) for r in range(10) for c in range(10)
                                 if (r - row, c - col) not in self.neighbors),
                                key=lambda pair: pair[0]**2 + pair[1]**2)
        self.support = []
        self.wide_grid = False
        self.points = self.gray = self.anchors = None
        self.pixel = None
        self.frames = self.lk_frames = self.grid_frames = 0
        self.log = []
        self.inverse_k = np.linalg.inv(vision.K)
        self.timestamp = None
        self.outline = None

    def on_plane(self, pixels, flange):
        camera = flange @ self.vision.flange_from_camera
        rays = np.column_stack((pixels, np.ones(len(pixels)))) @ self.inverse_k.T @ camera[:3, :3].T
        normal = np.cross(*self.axes.T)
        distances = ((self.nominal - camera[:3, 3]) @ normal) / (rays @ normal)
        return camera[:3, 3] + rays * distances[:, None]

    def measure_dividers(self, frame):
        for wide, cells in ((False, self.neighbors), (True, self.far_cells)):
            candidates, support = [], []
            for dr, dc in cells:
                offset = self.pitch * (self.axes @ [dr, dc])
                try:
                    found, _ = self.vision.opening_center(frame.bgr, frame.world_from_flange,
                        self.nominal + offset, self.axes, check_occupancy=False)
                except MotionError:
                    continue
                found -= offset
                if np.linalg.norm(found - self.nominal) > .0025:
                    continue
                candidates.append(found)
                support.append((dr, dc))
                if len(candidates) >= 3 and (not wide or np.linalg.matrix_rank(np.array(support) - support[0]) == 2):
                    break
            else:
                if wide or not candidates:
                    continue
            # Distant lines may all belong to a single divider. Require support
            # across rows and columns before recovering a hidden neighborhood.
            self.support, self.wide_grid = support, wide
            local_grid = np.median(np.stack(candidates), axis=0)
            return .5 * (self.nominal + local_grid)

    def seed(self, frame, gray):
        mask = np.zeros_like(gray)
        # Sample real rack junctions, including immediate neighbors when the tube covers the target.
        for dr, dc in dict.fromkeys([*self.support, *self.neighbors[:9]]):
            corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]) + [dr, dc]
            uv = self.vision.project(self.center + self.pitch * corners @ self.axes.T, frame.world_from_flange)
            cv2.polylines(mask, [np.rint(uv).astype(np.int32)], True, 255, 4)
        mask[red_mask(frame.bgr)] = 0
        pts = cv2.goodFeaturesToTrack(gray, 48, .025, 3, mask=mask)
        self.points = pts if pts is not None and len(pts) >= 4 else None
        if self.points is not None:
            self.anchors = self.on_plane(self.points[:, 0], frame.world_from_flange)
            self.seed_center = self.center.copy()

    def track(self, frame, gray):
        if self.points is None:
            return None, 0
        options = dict(winSize=(21, 21), maxLevel=3)
        nxt, fwd, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, **options)
        if nxt is None:
            return None, 0
        rev, bwd, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, nxt, None, **options)
        if rev is None:
            return None, 0
        uv = nxt[:, 0]
        good = (fwd[:, 0] != 0) & (bwd[:, 0] != 0) & (np.linalg.norm(rev[:, 0] - self.points[:, 0], axis=1) < 1.)
        good &= np.all((uv >= 0) & (uv < np.array(gray.shape[::-1]) - 1), axis=1)
        measured = self.on_plane(uv, frame.world_from_flange)
        shift = measured - self.anchors
        good &= np.linalg.norm(shift, axis=1) <= .0025
        if good.sum() < 4:
            return None, int(good.sum())
        self.points, self.anchors = nxt[good], self.anchors[good]
        center = self.seed_center + np.median(shift[good], axis=0)
        return (center if np.linalg.norm(center - self.nominal) <= .0025 else None), int(good.sum())

    def update(self, frame):
        if self.timestamp == frame.captured_at:
            return
        self.timestamp = frame.captured_at
        gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
        center, count = self.track(frame, gray)
        binding = "unresolved"
        if center is not None:
            binding = "lk"
            self.lk_frames += 1
        if center is None or self.frames % 8 == 0:
            measured = self.measure_dividers(frame)
            if measured is not None:
                center, binding = measured, ("wide_dividers" if self.wide_grid else "dividers")
                self.grid_frames += 1
        self.pixel = None
        self.outline = None
        if center is not None:
            self.center = center
            uv = self.vision.project(center[None], frame.world_from_flange)[0]
            if np.all((uv >= 0) & (uv < gray.shape[::-1])):
                self.pixel = uv
                corners = np.array([[-1,-1],[1,-1],[1,1],[-1,1]]) * self.vision.rack["clear_width_m"] / 2.
                self.outline = self.vision.project(center + corners @ self.axes.T, frame.world_from_flange)
        if self.pixel is None:
            self.points = None
        elif binding in ("dividers", "wide_dividers") or count < 8:
            self.seed(frame, gray)
        self.gray = gray
        self.frames += 1
        self.log.append(dict(time_s=frame.captured_at, binding=binding, features=count,
                             pixel=None if self.pixel is None else self.pixel.tolist()))
