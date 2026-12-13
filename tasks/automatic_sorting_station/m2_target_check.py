"""Independent slot-address check using live box poses after the actor image is produced."""

import numpy as np
from m2_layout import ROOT, SLOTS, positions
from scipy.spatial.transform import Rotation


class SlotCheck:
    def __init__(self, station, intrinsics, eye):
        from motion import pose
        from pxr import Usd

        stage = Usd.Stage.Open(station.scene)
        self.inverse_k = np.linalg.inv(intrinsics)
        self.eye = eye
        self.station = station
        self.lanes = station.arm_lanes["primary"].cpu().numpy()
        cells = positions(stage)
        self.local = {}
        self.loaded = {}
        self.boxes = {}
        for rack in "AB":
            base = pose(stage, ROOT + "/Box_" + rack)
            self.boxes[rack] = next(
                (v, lanes.cpu().numpy())
                for v, lanes, *_ in station.props
                if v.name == "reset_Box_" + rack
            )
            for i, (key, r, c, slot) in enumerate(SLOTS):
                if rack != key:
                    continue
                self.local[rack, slot] = (cells[i] - base[:3, 3]) @ base[:3, :3]
                self.loaded[rack, slot] = bool(
                    stage.GetPrimAtPath(
                        f"/World/Tubes/Rack_{rack}_R{r + 1:02d}_C{c + 1:02d}"
                    )
                )

    def frames(self):
        frames = {}
        origins = self.station.origins.cpu().numpy()
        for rack, (view, lanes) in self.boxes.items():
            p, q = view.get_world_poses()
            rot = Rotation.from_quat(q.cpu().numpy()[:, [1, 2, 3, 0]]).as_matrix()
            frames[rack] = {
                e: (xyz, r)
                for e, xyz, r in zip(
                    lanes, p.cpu().numpy() - origins[lanes], rot, strict=True
                )
            }
        return frames

    def target_planes(self, cases, geometry, pick):
        frames = self.frames()
        centers, axes = [], []
        for lane, (rack, _, _, slot) in enumerate(cases):
            origin, rot = frames[rack][self.lanes[lane]]
            center = self.local[rack, slot].copy()
            if pick[lane]:
                center[2] += geometry["tube_top_m"]
            centers.append(origin + rot @ center)
            axes.append(rot[:, :2])
        return np.asarray(centers), np.asarray(axes)

    def measure(self, cases, flanges, uv, geometry, pick):
        frames = self.frames()
        result = []
        for lane, (rack, _, _, slot) in enumerate(cases):
            b, R = frames[rack][self.lanes[lane]]
            center = self.local[rack, slot].copy()
            if pick[lane]:
                center[2] += geometry["tube_top_m"]
            camera = flanges[lane] @ self.eye
            ray = R.T @ camera[:3, :3] @ self.inverse_k @ np.r_[uv[lane], 1.0]
            cam = R.T @ (camera[:3, 3] - b)
            t = (center[2] - cam[2]) / ray[2]
            delta = cam[:2] + t * ray[:2] - center[:2]
            result.append(
                {
                    "ray_error_xy_mm": (delta * 1000).tolist(),
                    "correct_address": bool(
                        t > 0 and (np.abs(delta) < geometry["pitch_m"] / 2).all()
                    ),
                    "inside_opening": bool(
                        t > 0 and (np.abs(delta) < geometry["clear_width_m"] / 2).all()
                    ),
                    "reference_slot_occupied": self.loaded[rack, slot],
                }
            )
        return result


def constrain_bias(
    K, cameras, centers, axes, width, estimated, registered_axes, request
):
    """Clip an episode bias along its requested direction for every supplied view.

    Camera shape is (views, lanes, 4, 4). All four pixel corners around the peak must
    project inside the physical opening. Only the reset sampler sees physical geometry.
    """
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * (width / 2)
    corners = centers[:, None] + square @ axes.transpose(0, 2, 1)
    camera_axes = cameras[:, :, :3, :3]
    origin = cameras[:, :, :3, 3]
    poly = ((corners[None] - origin[:, :, None]) @ camera_axes) @ K.T
    if np.any(poly[..., 2] <= 0):
        raise ValueError("A planned wrist view puts a target opening behind the camera")
    uv = poly[..., :2] / poly[..., 2:]
    edges = np.roll(uv, -1, axis=2) - uv
    normals = np.stack((-edges[..., 1], edges[..., 0]), axis=-1)
    normals *= np.sign(
        ((uv.mean(2, keepdims=True) - uv) * normals).sum(-1, keepdims=True)
    )
    # Retain the complete sensor pixel, including float32 rasterization precision.
    limits = (normals * uv).sum(-1) + 0.501 * np.abs(normals).sum(-1)
    rot = camera_axes.transpose(0, 1, 3, 2)
    p = (K @ rot @ (estimated - origin)[..., None])[..., 0]
    shift = registered_axes @ request[..., None]
    dp = (K @ rot @ shift)[..., 0]

    def clearance(h):
        return (normals * h[:, :, None, :2]).sum(-1) - limits * h[:, :, 2, None]

    initial = clearance(p)
    change = clearance(dp)
    valid = (initial.min(axis=(0, 2)) > 0) & (p[:, :, 2].min(axis=0) > 0)
    ratio = np.divide(
        initial, -change, out=np.full_like(initial, np.inf), where=change < 0
    )
    fraction = np.clip(ratio.min(axis=(0, 2)), 0, 1)

    # The maximum of the sampled Gaussian is at the nearest integer pixel.
    # A fractional peak can satisfy the half-pixel bound while rounding places
    # an outer pixel corner across a tilted slot edge.
    def raster_inside(h):
        peak = np.rint(h[..., :2] / h[..., 2:3])
        return ((normals * peak[:, :, None]).sum(-1) > limits).all(axis=(0, 2))

    valid &= raster_inside(p)
    failed = ~raster_inside(p + dp * fraction[None, :, None])
    if failed.any():
        extra = 0.5 * np.abs(normals).sum(-1)
        initial_guard = initial - extra * p[:, :, 2, None]
        change_guard = change - extra * dp[:, :, 2, None]
        distance = np.divide(
            initial_guard,
            -change_guard,
            out=np.full_like(initial, np.inf),
            where=change_guard < 0,
        )
        safe_fraction = distance.min(axis=(0, 2)).clip(0, 1)
        safe_fraction[initial_guard.min(axis=(0, 2)) <= 0] = 0
        fraction[failed] = safe_fraction[failed]
    return request * fraction[:, None], valid


def bounded_close_hint(vision, flange, center, physical_axes, anchor, axes, requested):
    """Choose one simulated bias for both the initial view and possible reobservations."""
    from perception.active_target import view_offsets

    offsets = view_offsets(vision.rack["pitch_m"])
    cameras = np.tile(flange @ vision.flange_from_camera, (len(offsets), 1, 1))
    cameras[:, :3, 3] += offsets[:, :2] @ axes.T
    cameras[:, 2, 3] += offsets[:, 2]
    bias, valid = constrain_bias(
        vision.K,
        cameras[:, None],
        center[None],
        physical_axes[None],
        vision.rack["clear_width_m"],
        anchor[None],
        axes[None],
        requested[None],
    )
    return anchor + axes @ bias[0], bias[0], bool(valid[0])
