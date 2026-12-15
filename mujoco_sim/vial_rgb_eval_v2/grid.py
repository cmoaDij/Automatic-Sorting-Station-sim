"""Unmarked wrist BGR + known survey sequence and calibration -> addressed lattice."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

PITCH = 12.545
CAP_Z, MOUTH_Z = 890., 875.
ROWS = "ABCDEFGHJK"
NAMES = [r + str(c) for r in ROWS for c in range(1, 11)]
LATTICE = (np.stack(np.meshgrid(np.arange(10), -np.arange(10)), axis=-1).reshape(-1, 2)
           - [4.5, -4.5])*PITCH
# Native square-pixel raster from the static M2 camera frustum, OpenCV centers.
F = 616.990845
PRINCIPAL = np.array([319.5 + 5.299713*F/617.526306, 239.5 - 8.912491])
# Optical-center lever relative to flange in the first downward view (mm).
LEVER = np.array([-12.62318918, 86.84390492, 8.48597077])


@dataclass
class Camera:
    eye: np.ndarray
    axes: np.ndarray

    @classmethod
    def view(cls, frame):
        # Known sequence of commanded views, no runtime robot feedback.
        if frame in (3, 4):
            return cls(np.array([135. if frame == 3 else 325., -71., 1220.]), np.diag([1., -1., -1.]))
        side = (0, -1, 1)[frame]
        rotation = Rotation.from_euler('xz', np.array([.7, .9])*side, degrees=True)
        eye = [230., -71., 1220.] + np.array([5., -6., 0.])*side + rotation.apply(LEVER) - LEVER
        return cls(eye, rotation.as_matrix() @ np.diag([1., -1., -1.]))

    def on_plane(self, uv, z):
        rays = np.column_stack(((uv-PRINCIPAL)/F, np.ones(len(uv)))) @ self.axes.T
        return self.eye[:2] + rays[:, :2]*((z-self.eye[2])/rays[:, 2:])

    def project(self, xy, z):
        points = (np.column_stack((xy, np.broadcast_to(z, len(xy))))-self.eye) @ self.axes
        return PRINCIPAL + F*points[:, :2]/points[:, 2:]


def caps(bgr, level=.75):
    # All tubes share one appearance. Extract local bright circular faces while
    # rejecting the darker cylindrical walls and long connected housing edges.
    b, g, r = cv2.split(bgr)
    diameter = round(9*F/(1220-CAP_Z))
    peak = cv2.dilate(r, np.ones((diameter, diameter), np.uint8))
    face = (r > level*peak) & (b < .2*r) & (g < .2*r) & (r > 48)
    _, _, stats, centers = cv2.connectedComponentsWithStats(face.astype(np.uint8))
    area = np.pi*(diameter/2)**2
    keep = (stats[:, 4] > area/3) & (stats[:, 4] < area*1.3) & (stats[:, 2:4] < PITCH*F/330).all(1)
    return centers[keep]


def fit(points, template):
    center = template.mean(0)
    u, _, vt = np.linalg.svd((template-center).T @ (points-points.mean(0)))
    return (LATTICE-center) @ (u @ vt) + points.mean(0)


def grids(xy, frame):
    # A single survey contains both racks in their known left-to-right order.
    # An edge must have another observed cap one pitch away. Work entirely
    # from the two clouds, without a stored pixel, cell or rack origin.
    if len(xy) < 6:
        return []
    distances, _ = cKDTree(xy).query(xy, k=3)
    xy = xy[distances[:, 2] < 1.4*PITCH]
    if len(xy) < 6:
        return []
    xs = np.argsort(xy[:, 0])
    split = np.diff(xy[xs, 0]).argmax()+1
    result = []
    groups = np.split(xs, [split])
    if frame in (3, 4):
        groups = [groups[frame-3]]
    for idx in groups:
        cloud = xy[idx]
        if len(cloud) < 3:
            return []
        indices = np.rint((cloud - (cloud.min(0) + cloud.max(0))/2) * [1., -1.] / PITCH + 4.5).astype(int)
        if (indices < 0).any() or (indices > 9).any():
            return []
        cells = indices[:, 0] + 10*indices[:, 1]
        if len(np.unique(cells)) != len(cells) or any(len(np.unique(v)) != 10 for v in indices.T):
            return []
        result.append(fit(cloud, LATTICE[cells]))
    return result


def content(bgr, uv, mouth_uv, faces):
    # CommissioningVision.inspect_both's 30%-pitch disk, with a separate
    # exposed neutral insert test so loss of red alone never asserts vacancy.
    delta = np.mgrid[-7:8, -7:8].reshape(2, -1).T
    offsets = delta[np.linalg.norm(delta, axis=1) <= .30*PITCH*F/330]
    coords = uv[:, None, :] + offsets
    sampled = cv2.remap(bgr, coords.astype(np.float32), None, cv2.INTER_LINEAR)
    h, s, v = cv2.split(cv2.cvtColor(sampled, cv2.COLOR_BGR2HSV))
    red = (((h <= 12) | (h >= 168)) & (s >= 80) & (v >= 40)).mean(1)
    has_face = cKDTree(faces).query(uv)[0] < .30*PITCH*F/330
    core = delta[np.linalg.norm(delta, axis=1) <= .15*PITCH*F/330]
    # A high outer wall can hide the center of an open corner. Test the
    # center and four inner quadrants separately, inside the same cell.
    shifts = np.array([[0, 0], [1, 1], [1, -1], [-1, 1], [-1, -1]]) * (.2*PITCH*F/345)
    coords = mouth_uv[:, None, None, :] + shifts[None, :, None, :] + core
    mouth = cv2.remap(bgr, coords.reshape(len(uv), -1, 2).astype(np.float32), None, cv2.INTER_LINEAR)
    _, sat, val = cv2.split(cv2.cvtColor(mouth, cv2.COLOR_BGR2HSV))
    neutral = ((sat < 80) & (val >= 40)).reshape(len(uv), len(shifts), -1).mean(2).max(1)
    return np.where(has_face & (red > .6), 'occupied',
                    np.where(~has_face & (neutral > .6), 'empty', 'unknown'))


def survey(bgr, frame=0, *, adaptive=True):
    cam = Camera.view(frame)
    # High exposure can merge neighboring caps. Retain the segmentation
    # with most distinct image components admitting a two-rack lattice.
    seen = []
    best = 0
    for level in ((.75, .80, .87) if adaptive else (.75,)):
        candidate = caps(bgr, level)
        fitted = grids(cam.on_plane(candidate, CAP_Z), frame)
        if fitted and len(candidate) > best:
            seen, faces, best = fitted, candidate, len(candidate)
    racks = "AB" if frame < 3 else "AB"[frame-3]
    results = {}
    if not seen:
        return {r + a: dict(state="unknown", uv=None, xy=None) for r in racks for a in NAMES}
    for rack, grid in zip(racks, seen):
        states = content(bgr, cam.project(grid, CAP_Z), cam.project(grid, MOUTH_Z), faces)
        pixels = cam.project(grid, np.where(states == "empty", MOUTH_Z, CAP_Z))
        for name, state, uv, xy in zip(NAMES, states, pixels, grid):
            results[rack+name] = dict(state=str(state), uv=uv, xy=xy)
    return results


def fuse(views):
    """Combine repeated visual registration. Disagreement requires reobservation."""
    output = {}
    for a in views[0]:
        usable = [view[a] for view in views if a in view and view[a]['xy'] is not None]
        votes = {r['state'] for r in usable} - {'unknown'}
        if len(votes) != 1:
            output[a] = dict(state='unknown', uv=None, xy=None)
            continue
        state = votes.pop()
        xy = np.mean([v['xy'] for v in usable], axis=0)
        uv = Camera.view(0).project(xy[None], CAP_Z if state == 'occupied' else MOUTH_Z)[0]
        output[a] = dict(state=state, uv=uv, xy=xy)
    return output
