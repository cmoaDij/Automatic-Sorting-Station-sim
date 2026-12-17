"""Signed foot distances for every vial against its live rack. No writes to the simulator."""

import torch


def rotate(q, v):
    """Rotate by a normalized XYZW quaternion, broadcasting over rows."""
    cross = torch.linalg.cross(q[..., :3], v)
    return v + 2 * (q[..., 3:] * cross + torch.linalg.cross(q[..., :3], cross))


class FootPlanes:
    """The same 576-vertex projection as m2_startup.gap_um, in double precision."""

    def __init__(self, device, body_idx, rack, vertices, height):
        self.vials = torch.as_tensor(body_idx[:, :-4], device=device)
        self.boxes = torch.as_tensor(body_idx[:, -4:-2], device=device)
        self.rack = torch.as_tensor(rack, device=device)
        self.lane = torch.arange(len(rack), device=device)[:, None]
        self.vertices = torch.as_tensor(vertices.T.copy(), dtype=torch.float64, device=device)
        self.heights = torch.as_tensor(height, dtype=torch.float64, device=device)
        self.z = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float64).reshape(1, 1, 3)

    def gap_um(self, raw):
        b = raw[self.boxes].double()
        v = raw[self.vials].double()
        bq = b[..., 3:] / torch.linalg.vector_norm(b[..., 3:], dim=-1, keepdim=True)
        vq = v[..., 3:] / torch.linalg.vector_norm(v[..., 3:], dim=-1, keepdim=True)
        up = rotate(bq, self.z)[self.lane, self.rack]
        center = ((v[..., :3] - b[self.lane, self.rack, :3]) * up).sum(dim=-1)
        # Conjugate rotation of each support normal into the measured vial frame.
        cross = torch.linalg.cross(vq[..., :3], up)
        local = up + 2 * (torch.linalg.cross(vq[..., :3], cross) - vq[..., 3:] * cross)
        minimum = (local @ self.vertices).amin(dim=-1)
        return 1e6 * (center - self.heights + minimum)
