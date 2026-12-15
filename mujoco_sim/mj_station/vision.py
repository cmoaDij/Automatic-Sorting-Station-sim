"""Calibrated M1 wrist images, M2 registration and local RGB-D measurements."""

from pathlib import Path

import cv2
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from perception.center_marker import register_center
from perception.vision import WristVision, red_mask, slot_center
from station_geometry import MotionError, apply
from .station import flange


class Wrist:
    def __init__(self, station, folder):
        self.m = station.model
        self.v = WristVision(station.info["geometry"])
        self.height = station.info["height"]
        self.folder = Path(folder)
        self.renderer = mj.Renderer(self.m, 960, 1280, max_geom=3500)
        self.frames = []

    def close(self):
        self.renderer.close()

    def capture(self, d, name):
        # Encoder kinematics and rendered colors/depth are the entire perception input.
        mj.mj_kinematics(self.m, d)
        mj.mj_camlight(self.m, d)
        f = flange(d)
        self.camera = f @ self.v.flange_from_camera
        r = self.renderer
        r.update_scene(d, camera="wrist")
        rgb = r.render()
        r.enable_depth_rendering()
        self.depth = r.render()
        r.disable_depth_rendering()
        self.bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        small = cv2.resize(self.bgr, (640, 480), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(self.folder / (name+".png")), small):
            raise OSError("Could not write wrist frame")
        self.frames.append(dict(name=name, encoders=d.qpos[:6].tolist()))
        return small, f

    def register(self, d, addr):
        image, f = self.capture(d, addr+"_survey")
        tf, rms = register_center(self.v, image, f)
        if rms > 1:
            raise MotionError("center_marker_reprojection")
        local = slot_center(self.v.rack, "Rack_"+addr[0], addr[1:])
        self.frames[-1].update(marker_rms_px=rms)
        return apply(tf, local), tf[:3, :2]

    def cloud(self, center, half):
        # Pixel centers at the 2x sampling resolution, in the optical convention.
        f = self.camera
        xy = (center - f[:3, 3]) @ f[:3, :3]
        K = self.v.K
        uv = 2*(K @ xy)[:2]/xy[2]
        extent = int(np.ceil(2*K[0,0]*half / xy[2]))
        lo = np.maximum(0, np.floor(uv-extent).astype(int))
        hi = np.minimum([1280, 960], np.ceil(uv+extent).astype(int))
        if (hi <= lo).any():
            raise MotionError("target_out_of_view")
        crop = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        z = self.depth[crop]
        red = red_mask(self.bgr[crop])
        y, x = np.indices(z.shape)
        rays = np.column_stack(((x.ravel()+lo[0]+.5)/2, (y.ravel()+lo[1]+.5)/2, np.ones(z.size)))
        return apply(f, (rays @ np.linalg.inv(K).T) * z.reshape(-1, 1)), red.ravel(), xy[2]/(2*K[0,0])

    def cap(self, predicted_top):
        """Recover center and normal of the 4.5 mm flat annulus from depth."""
        xyz, red, pixel = self.cloud(predicted_top, .010)
        delta = xyz[red] - predicted_top
        radius = self.v.rack["vial_rim_radius_m"]
        # Keep the requested rim, excluding adjacent caps and the recessed socket.
        candidates = delta[(np.linalg.norm(delta[:, :2], axis=1) < radius+.0015)
                           & (abs(delta[:, 2]) < .0015)]
        if len(candidates)<8:
            raise MotionError("cap_occluded")
        z = np.sort(candidates[:, 2])
        end = np.searchsorted(z, z+.00016)
        best = np.argmax(end-np.arange(len(z)))
        center_z = np.median(z[best:end[best]])
        ring = candidates[abs(candidates[:, 2]-center_z) < .00016]
        if len(ring) < 8:
            raise MotionError("cap_plane_missing")
        design = np.column_stack([ring[:, :2],np.ones(len(ring))])
        plane = least_squares(lambda x: design @ x-ring[:,2], [0,0,center_z],
                              loss="soft_l1",f_scale=1e-5).x
        normal = np.r_[-plane[:2], 1.]
        normal /= np.linalg.norm(normal)
        top = candidates[abs(candidates[:, 2]-candidates[:, :2] @ plane[:2]-plane[2]) < .000022]
        if len(top) < 8:
            raise MotionError("rim_not_resolved")
        hull = cv2.convexHull(top[:, :2].astype(np.float32)).reshape(-1, 2)
        if cv2.pointPolygonTest(hull, (0., 0.), False) < 0:
            raise MotionError("rim_partially_occluded")
        fit = least_squares(lambda x: np.linalg.norm(hull.astype(float)-x[:2],axis=1)-x[2],
                            [0,0,radius],loss="soft_l1",f_scale=2e-5)
        if abs(fit.x[2]-radius)>pixel:
            raise MotionError("rim_radius_mismatch")
        xy = fit.x[:2]
        cap = predicted_top + np.r_[xy, xy @ plane[:2]+plane[2]]
        pose = np.eye(4)
        pose[:3, :3] = Rotation.align_vectors([normal], [[0.,0.,1.]])[0].as_matrix()
        pose[:3, 3] = cap-self.height*normal
        self.frames[-1].update(tip_m=pose[:3, 3].tolist(), axis=normal.tolist(),
                               fitted_radius_mm=fit.x[2]*1000)
        return pose

    def aperture(self, anchor, axes, depth, faces):
        """Resolve an empty floor and both orthogonal walls; reject occluded views."""
        xyz, _, pixel = self.cloud(anchor, .05)
        local = xyz-anchor
        xy = local @ axes
        height = local @ np.cross(axes[:,0], axes[:,1])
        floor = ((abs(height+depth)<pixel) & (np.linalg.norm(xy,axis=1) <
                 self.v.rack["shaft_radius_m"]-pixel))
        if floor.sum()<4:
            raise MotionError("empty_floor_not_visible")
        half = self.v.rack["clear_width_m"]/2
        wall = xy[(height < -.0005) & (height > -2*half)]
        viewpoint = (self.camera[:3,3]-anchor) @ axes
        offsets = []
        for i in (0,1):
            band = wall[abs(wall[:,1-i]) < half*.7,i]
            candidates = []
            for pair in faces[i]:
                obs = np.sort(band[(band>min(pair)-.0015) & (band<max(pair)+.0015)])
                if len(obs)<4:
                    continue
                end = np.searchsorted(obs, obs+.00009)
                start = np.argmax(end-np.arange(len(obs)))
                peak = obs[start:end[start]]
                if len(peak)<4 or len(peak)*2 < len(obs):
                    continue
                center = np.median(peak)
                face = min(pair) if viewpoint[i]<center else max(pair)
                candidates.append(center-face)
            if not candidates:
                raise MotionError("slot_wall_hidden")
            offsets.append(float(np.median(candidates)))
        center = anchor + axes @ offsets
        self.frames[-1].update(opening_m=center.tolist(), floor_pixels=int(floor.sum()))
        return center
