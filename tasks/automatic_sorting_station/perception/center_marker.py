"""Register a horizontally mounted December fixture from the small central ID 4 print."""

import numpy as np
from station_geometry import MotionError

# Ink plane and corner order in RackFrame from the nominal dock CAD and print layout.
CENTER_IN_RACK = np.array([0.015, 0.1575, 0.0162])
CORNERS_XY = np.array([[1, -1], [-1, -1], [-1, 1], [1, 1]])


def rays_on_plane(quad, camera, K, height):
    pixels = np.column_stack((quad.reshape(4, 2), np.ones(4)))
    directions = np.linalg.solve(K, pixels.T).T @ camera[:3, :3].T
    distance = (height - camera[2, 3]) / directions[:, 2]
    return camera[:3, 3] + directions * distance[:, None]


def is_central(vision, quad, camera):
    rack = vision.rack

    def error(height, side):
        corners = rays_on_plane(quad, camera, vision.K, height)
        lengths = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
        return abs(lengths.mean() / side - 1)

    return error(rack["center_marker_world_z_m"], rack["center_marker_side_m"]) < error(
        rack["outer_marker_world_z_m"], rack["marker_side_m"]
    )


def register_center(vision, image, flange):
    quads, ids, _ = vision.markers.detectMarkers(image)
    camera = flange @ vision.flange_from_camera
    matches = (
        []
        if ids is None
        else [
            q.reshape(4, 2)
            for q, tag in zip(quads, ids.ravel(), strict=True)
            if tag == 4 and is_central(vision, q, camera)
        ]
    )
    if len(matches) != 1:
        raise MotionError("The wrist must resolve the small center ID 4 marker.")
    observed = matches[0]
    height = vision.rack["center_marker_world_z_m"]
    xy = rays_on_plane(observed, camera, vision.K, height)[:, :2]
    local = CORNERS_XY * (vision.rack["center_marker_side_m"] / 2)
    # Only planar translation and yaw vary in this fixture installation.
    cov = local.T @ (xy - xy.mean(0))
    angle = np.arctan2(cov[0, 1] - cov[1, 0], cov.trace())
    co, si = np.cos(angle), np.sin(angle)
    rotation = np.array([[co, -si], [si, co]])
    rack = np.eye(4)
    rack[:2, :2] = rotation
    rack[:2, 3] = xy.mean(0) - rotation @ CENTER_IN_RACK[:2]
    rack[2, 3] = height - CENTER_IN_RACK[2]
    corners = np.column_stack((local @ rotation.T + xy.mean(0), np.full(4, height)))
    rms = np.sqrt(
        np.mean(np.sum((vision.project(corners, flange) - observed) ** 2, axis=1))
    )
    return rack, float(rms)
