"""Depth-tested SDGS rasterization with the live RTX mesh color and depth buffers."""

import numpy as np
import torch
import warp as wp
from gsplat.cuda._wrapper import (
    fully_fused_projection,
    isect_offset_encode,
    isect_tiles,
    spherical_harmonics,
)
from plyfile import PlyData


@wp.kernel
def composite(
    centers: wp.array(dtype=wp.vec2),
    conics: wp.array(dtype=wp.vec3),
    depth: wp.array(dtype=float),
    opacity: wp.array(dtype=float),
    color: wp.array(dtype=wp.vec3),
    indices: wp.array(dtype=int),
    offsets: wp.array(dtype=int),
    mesh_depth: wp.array2d(dtype=float),
    mesh_color: wp.array2d(dtype=wp.vec3),
    out: wp.array2d(dtype=wp.vec3),
):
    y, x = wp.tid()
    tiles_x = (out.shape[1] + 15) // 16
    tile = y // 16 * tiles_x + x // 16
    z = mesh_depth[y, x]
    end = indices.shape[0]
    if tile + 1 < offsets.shape[0]:
        end = offsets[tile + 1]
    rgb = wp.vec3(0.0)
    remaining = float(1.0)  # noqa: UP018 - Warp requires a mutable loop accumulator.
    for i in range(offsets[tile], end):
        j = indices[i]
        if z > 0.0 and depth[j] >= z:
            break
        d = centers[j] - wp.vec2(float(x) + 0.5, float(y) + 0.5)
        c = conics[j]
        sigma = 0.5 * (c[0] * d[0] * d[0] + c[2] * d[1] * d[1]) + c[1] * d[0] * d[1]
        a = wp.min(0.999, opacity[j] * wp.exp(-sigma))
        if sigma >= 0.0 and a >= 1.0 / 255.0:
            rgb += remaining * a * color[j]
            remaining *= 1.0 - a
            if remaining < 0.0001:
                break
    out[y, x] = rgb + remaining * mesh_color[y, x]


class GaussianField:
    def __init__(self, path):
        table = PlyData.read(path)["vertex"]

        def columns(names):
            return torch.as_tensor(
                np.stack([table[n] for n in names], axis=1), device="cuda"
            )

        def group(prefix, size):
            return columns([f"{prefix}_{i}" for i in range(size)])

        self.means = columns(["x", "y", "z"])
        self.quats = group("rot", 4)
        self.scales = group("scale", 3).exp()
        self.opacity = columns(["opacity"]).flatten().sigmoid()
        self.sh = torch.cat(
            [
                group("f_dc", 3)[:, None],
                group("f_rest", 9).reshape(-1, 3, 3).transpose(1, 2),
            ],
            dim=1,
        )
        wp.init()

    @torch.no_grad()
    def render(self, world_from_optical, intrinsics, mesh_bgr, mesh_depth, clip):
        h, w = mesh_depth.shape

        def tensor(a):
            return torch.as_tensor(a, dtype=torch.float32, device=self.means.device)

        view = tensor(np.linalg.inv(world_from_optical))[None]
        radii, xy, z, conics, _ = fully_fused_projection(
            self.means,
            None,
            self.quats,
            self.scales,
            view,
            tensor(intrinsics)[None],
            w,
            h,
            near_plane=clip[0],
            far_plane=clip[1],
        )
        rgb = (
            spherical_harmonics(
                1, self.means - tensor(world_from_optical[:3, 3]), self.sh
            )
            + 0.5
        ).clamp_min(0)
        tx, ty = (w + 15) // 16, (h + 15) // 16
        _, ids, indices = isect_tiles(xy, radii, z, 16, tx, ty)
        offsets = isect_offset_encode(ids, 1, tx, ty).flatten()
        color = tensor(mesh_bgr[:, :, ::-1].copy()) / 255.0
        out = torch.empty_like(color)
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
            wp.launch(
                composite,
                dim=(h, w),
                device="cuda:0",
                inputs=[
                    wp.from_torch(xy[0], wp.vec2),
                    wp.from_torch(conics[0], wp.vec3),
                    wp.from_torch(z[0]),
                    wp.from_torch(self.opacity),
                    wp.from_torch(rgb, wp.vec3),
                    wp.from_torch(indices),
                    wp.from_torch(offsets),
                    wp.from_torch(tensor(mesh_depth)),
                    wp.from_torch(color, wp.vec3),
                    wp.from_torch(out, wp.vec3),
                ],
            )
        return (out.clamp(0, 1) * 255).round().byte().cpu().numpy()


def capture(camera, stage, field, frames, world_from_camera=None):
    from motion import pose
    from pxr import UsdGeom

    usd_camera = UsdGeom.Camera.Get(stage, camera.path)
    w, h = camera.resolution
    f = usd_camera.GetFocalLengthAttr().Get()
    horiz = usd_camera.GetHorizontalApertureAttr().Get()
    vert = usd_camera.GetVerticalApertureAttr().Get()
    K = np.array(
        [
            [
                w * f / horiz,
                0,
                w * (0.5 - usd_camera.GetHorizontalApertureOffsetAttr().Get() / horiz),
            ],
            [
                0,
                h * f / vert,
                h * (0.5 + usd_camera.GetVerticalApertureOffsetAttr().Get() / vert),
            ],
            [0, 0, 1],
        ]
    )
    bgr, depth = camera.capture_rgbd(frames)
    if world_from_camera is None:
        world_from_camera = pose(stage, camera.path)
    rgb = field.render(
        world_from_camera @ np.diag([1, -1, -1, 1]),
        K,
        bgr,
        depth,
        usd_camera.GetClippingRangeAttr().Get(),
    )
    return rgb, bgr[:, :, ::-1]
