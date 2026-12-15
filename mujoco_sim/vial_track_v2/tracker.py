"""Image-only local address tracking given the wrist command heading and order."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from vial_rgb_eval_v2.grid import F, PRINCIPAL, PITCH, ROWS

CELLS = np.array([[c, r] for r in range(10) for c in range(10)])
# Static wrist calibration expressed in the nominal upright tool frame.
MOUNT = Rotation.from_quat([.962595869105,.00914223610645,-.0123619029413,.270504705424])
BEND = Rotation.from_euler('x', -7, degrees=True)
FLIP = np.diag([1., -1., -1.])


def heading(yaw):
    return Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ FLIP @ (BEND*MOUNT).as_matrix() @ FLIP


def normalized(uv, axes):
    rays = np.column_stack(((uv - PRINCIPAL) / F, np.ones(len(uv)))) @ axes.T
    return rays[:, :2] / -rays[:, 2:] * [1,-1]


def caps(bgr):
    # All caps have the same color. Segment the bright faces, not the dark ribs.
    b,g,r = cv2.split(bgr)
    mask = (r > 190) & (b < 64) & (g < 64)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    x,y,w,h,area = stats.T
    ok = ((x > 0) & (y > 0) & (x+w < bgr.shape[1]) & (y+h < bgr.shape[0]) &
          (area > 100) & (w < 100) & (h < 100) & (w > 12) & (area > .4*w*h))
    return centers[ok]


@dataclass
class Grid:
    axes: np.ndarray
    step: float
    origin: np.ndarray
    seen: np.ndarray

    def project(self, rc, depth=0.):
        points = (self.origin + rc*self.step) * [1,-1]
        optical = np.column_stack((points, np.full(len(rc), -1.-depth*self.step/PITCH))) @ self.axes
        return PRINCIPAL + F * optical[:, :2] / optical[:, 2:]

    def target(self, name, depth):
        cell = np.array([[int(name[2:])-1, ROWS.index(name[1])]])
        return self.project(cell, depth)[0]


def local_grid(bgr, axes):
    """Rectify the tilted view; fit pitch and offset up to a lattice translation."""
    uv = caps(bgr)
    if len(uv) < 4:
        return
    xy = normalized(uv, axes)
    distances, _ = cKDTree(xy).query(xy, k=3)
    step = np.median(distances[:,1:])
    # Circular phase is independent of which cells happen to be visible.
    offset = np.angle(np.mean(np.exp(2j*np.pi*xy/step), axis=0))*step/(2*np.pi)
    for relative in (.22,.12,.08):
        idx = np.rint((xy-offset)/step).astype(int)
        err = np.linalg.norm(xy-offset-step*idx, axis=1)
        good = err < relative*step
        if good.sum() < 4:
            return
        seen = idx[good]
        delta = seen - seen.mean(0)
        if np.linalg.matrix_rank(delta) < 2:
            return
        step = np.sum(delta * xy[good]) / np.sum(delta**2)
        offset = np.mean(xy[good] - seen * step, axis=0)
    return Grid(axes, step, offset, seen)


def register(grid, img):
    """Break repetition using projected rim contrast and the visible footprint."""
    low, high = grid.seen.max(0)-9, grid.seen.min(0)
    if np.any(low > high):
        return
    offsets = np.mgrid[low[0]:high[0]+1,low[1]:high[1]+1].reshape(2,-1).T
    uv = grid.project((CELLS[None]+offsets[:,None]).reshape(-1,2)).reshape(len(offsets),100,2)
    visible = np.sum(((uv > 0) & (uv < np.array(img.shape[1::-1])-1)).all(2),axis=1)
    t = np.linspace(-.5,9.5,160)
    wall = np.ones_like(t)*6.5475/PITCH
    edge = np.stack([np.c_[-wall,t], np.c_[9+wall,t], np.c_[t,-wall], np.c_[t,9+wall]])
    out = np.array([[-1,0],[1,0],[0,-1],[0,1]])[:,None,:]
    samples = []
    for sign in (-1,1):
        points = edge[None] + offsets[:,None,None,:] + sign*out/PITCH
        uv = grid.project(points.reshape(-1,2),-3)
        patch = cv2.remap(img.astype('f'), uv.astype('f').reshape(-1,len(t),2), None,
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(np.nan,)*3)
        samples.append(patch.reshape(len(offsets),4,len(t),3))
    contrast = np.nan_to_num(samples[0]-samples[1]).mean(2)
    scores = np.linalg.norm(contrast,axis=-1).sum(1)/visible
    winner = offsets[scores==scores.max()]
    if len(winner)==1:
        return winner[0]

def refine(img, grid):
    """Align known 4.5 mm face outlines by robust radial reprojection."""
    angles = np.arange(32) * (2*np.pi/32)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    scale = PITCH/grid.step
    center = grid.seen.mean(0)
    point = np.r_[(grid.origin + center*grid.step)*[1,-1]*scale, -scale]
    axes = grid.axes
    offsets = ((grid.seen-center)*[1,-1]*PITCH)[:,None,:] + 4.5*rays
    flat = np.column_stack((offsets.reshape(-1, 2), np.zeros(offsets.size//2)))
    norm = np.tile(rays, (len(grid.seen), 1))
    red = img[:,:,2].astype(np.float32)
    for width in (.9,.55,.4,.32):
        xyz = flat + point
        r = np.linspace(-width,width,13)
        samples = xyz[:,None,:] + np.column_stack((norm, np.zeros(len(norm))))[:,None,:]*r[None,:,None]
        uvw = samples @ axes
        uv = PRINCIPAL + F*uvw[:,:,:2]/uvw[:,:,2:]
        profile = cv2.remap(red, uv.astype('f'), None, cv2.INTER_LINEAR)
        grad = profile[:,:-1]-profile[:,1:]
        strength = np.clip(grad,0,None)**2
        # Reject uninformative rays and downweight occlusion edges.
        w = np.clip(profile[:,:3].mean(1)-profile[:,-3:].mean(1),0,80)
        displacement = strength @ ((r[:-1]+r[1:])/2) / (strength.sum(1) + 1e-6)
        # In-plane displacement per small rigid pose correction around the cloud center.
        jac = np.column_stack((norm, -(norm*xyz[:,:2]).sum(1)/xyz[:,2]))
        jac = np.column_stack((jac,np.cross(flat,jac)))
        update = np.linalg.lstsq(jac*w[:,None],displacement*w,rcond=None)[0]
        delta = Rotation.from_rotvec(update[3:]).as_matrix().T
        point = delta @ (point+update[:3])
        axes = delta @ axes
    return Grid(axes, -PITCH/point[2], (point[:2]*[1,-1]-center*PITCH)/-point[2], grid.seen)

class Address:
    """Carry the integer grid origin across vertical motion at a commanded heading."""

    def __init__(self, address, yaw, depth):
        self.address = address
        self.axes = heading(yaw)
        self.depth = depth
        self.previous = None

    def update(self, img):
        fit = local_grid(img, self.axes)
        if fit is None:
            return None, None, 0
        refined = refine(img,fit)
        if self.previous is None:
            offset = register(refined, img)
            if offset is None:
                return None, None, len(fit.seen)
        else:
            offset = np.rint(self.previous - refined.origin/refined.step).astype(int)
        refined.origin += refined.step * offset
        fit.origin += fit.step * offset
        self.previous = refined.origin/refined.step
        return refined.target(self.address,self.depth), fit.target(self.address,self.depth), len(fit.seen)


class CapFlow:
    """Follow the selected cap separately from the grid, including during travel."""

    window = 21

    def __init__(self, center, bgr):
        self.center = center
        self.gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    def update(self,bgr):
        gray = cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
        opts = dict(winSize=(self.window,self.window),maxLevel=2)
        angles = np.arange(12)*(2*np.pi/12)
        points = self.center + np.column_stack((np.cos(angles),np.sin(angles)))*9
        points = points.astype('f')[:,None,:]
        to,ok,_ = cv2.calcOpticalFlowPyrLK(self.gray,gray,points,None,**opts)
        back,rev,_ = cv2.calcOpticalFlowPyrLK(gray,self.gray,to,None,**opts)
        good = (ok[:,0] > 0) & (rev[:,0] > 0) & (np.linalg.norm((back-points)[:,0],axis=1)<1.)
        if not good.any():
            return
        self.center = self.center + np.median((to-points)[good,0],axis=0)
        self.gray = gray
        return self.center
