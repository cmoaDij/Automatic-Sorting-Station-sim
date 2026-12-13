"""Batched calibrated wrist projection from measured rack registration and encoder feedback."""

import torch


class TargetObservation:
    def __init__(
        self, intrinsics, flange_from_optical, count, device, side=160, sigma_px=10.0
    ):
        self.K = torch.as_tensor(intrinsics, device=device, dtype=torch.float32)
        self.eye = torch.as_tensor(
            flange_from_optical, device=device, dtype=torch.float32
        )
        self.side, self.sigma = side, sigma_px
        self.axis = torch.arange(side, device=device)
        self.history = torch.zeros((count, 4, side, side), device=device)
        self.fresh = torch.ones(count, dtype=torch.bool, device=device)
        self.rack = torch.zeros((count, 4, 4), device=device)
        self.point = torch.zeros((count, 3), device=device)
        self.crop_origin = torch.zeros((count, 2), device=device, dtype=torch.long)
        self.registered = torch.zeros_like(self.fresh)

    def reset(self, ids, rack_from_survey, target_in_rack, teach_uv, bias_xy_m):
        """Set an episode from an RGB survey and an order. Bias remains fixed between frames."""
        if not torch.all(torch.linalg.vector_norm(bias_xy_m, dim=1) < 0.006):
            raise ValueError(
                "The episode target bias must be shorter than the 6 mm half-pitch bound"
            )
        self.rack[ids] = rack_from_survey
        self.point[ids] = target_in_rack
        self.point[ids, :2] += bias_xy_m
        self.crop_origin[ids] = torch.round(teach_uv).long() - self.side // 2
        self.fresh[ids] = True
        self.registered[ids] = True

    def invalidate(self, ids):
        self.registered[ids] = False
        self.fresh[ids] = True

    def observe(self, rgb, world_from_flange, *, ids=None):
        """Project the supplied frames, which are already indexed by ids when provided."""
        lanes = slice(None) if ids is None else ids
        camera = world_from_flange @ self.eye
        rack = self.rack[lanes]
        world = (rack[:, :3, :3] @ self.point[lanes, :, None]).squeeze(-1) + rack[
            :, :3, 3
        ]
        xyz = (
            camera[:, :3, :3].transpose(-1, -2) @ (world - camera[:, :3, 3])[:, :, None]
        ).squeeze(-1)
        homogeneous = xyz @ self.K.T
        uv = homogeneous[:, :2] / homogeneous[:, 2:3].clamp_min(1e-8)
        h, w = rgb.shape[1:3]
        origin = (
            self.crop_origin[lanes]
            .clamp_min(0)
            .minimum(self.crop_origin.new_tensor([w - self.side, h - self.side]))
        )
        dx = self.axis[None, :] + origin[:, 0, None]
        dy = self.axis[None, :] + origin[:, 1, None]
        batch = torch.arange(len(rgb), device=rgb.device)
        patch = (
            rgb[batch[:, None, None], dy[:, :, None], dx[:, None, :], :3]
            .permute(0, 3, 1, 2)
            .float()
            / 255
        )
        dist2 = (dx - uv[:, 0, None]).square()[:, None, :] + (
            dy - uv[:, 1, None]
        ).square()[:, :, None]
        visible = (
            self.registered[lanes]
            & (xyz[:, 2] > 0)
            & (uv >= origin).all(1)
            & (uv < origin + self.side).all(1)
        )
        heat = torch.exp(-dist2 / (2 * self.sigma**2)) * visible[:, None, None]
        current = torch.cat((patch, heat[:, None]), 1)
        previous = torch.where(
            self.fresh[lanes, None, None, None], current, self.history[lanes]
        )
        self.history[lanes] = current
        self.fresh[lanes] = False
        return torch.cat((previous, current), 1), uv, visible


def flange_fk(model, joints, *, with_jacobian=False):
    """Batched forward kinematics in station coordinates using the imported joint axes."""
    device, dtype = joints.device, joints.dtype
    tensor = lambda x: torch.as_tensor(x, device=device, dtype=dtype)
    result = tensor(model.world_from_base).expand(len(joints), 4, 4)
    directions, origins = [], []
    for i, joint in enumerate(model.arm):
        x, y, z = joint.axis
        skew = tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        angle = joints[:, i, None, None]
        rot = torch.eye(4, device=device, dtype=dtype).repeat(len(joints), 1, 1)
        rot[:, :3, :3] += torch.sin(angle) * skew + (1 - torch.cos(angle)) * (
            skew @ skew
        )
        frame = result @ tensor(joint.parent_from_joint)
        if with_jacobian:
            directions.append(frame[:, :3, :3] @ tensor(joint.axis))
            origins.append(frame[:, :3, 3])
        result = frame @ rot @ tensor(joint.joint_from_child)
    flange = result @ tensor(model.end_from_flange)
    if with_jacobian:
        axes = torch.stack(directions, dim=1)
        lever = flange[:, None, :3, 3] - torch.stack(origins, dim=1)
        jacobian = torch.cat((torch.linalg.cross(axes, lever), axes), dim=2).transpose(
            1, 2
        )
        return flange, jacobian
    return flange
