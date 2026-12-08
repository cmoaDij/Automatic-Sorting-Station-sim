"""Rigid transforms shared by the camera and motion backends."""

import numpy as np

from station_skills import StationError


class MotionError(StationError):
    pass


class BoxPoseUnavailable(MotionError):
    """Fresh robot feedback was available, but the cameras could not localize the box."""


def transform(rotation, position):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = position
    return matrix


def apply(matrix, points):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def inside_slot_opening(points, center, rack_axes, clear_width_m):
    """Test membership between the four inner faces of a square rack cell."""
    local_xy = (np.asarray(points) - center) @ rack_axes
    return np.all(np.abs(local_xy) < clear_width_m / 2, axis=-1)


def opposed_load(jacobian, compensated_effort_nm, inward, *, yaw_jacobian=None, angular_jacobian=None):
    """Estimate squeeze, vertical load and optional yaw moment at the pad center."""
    basis = np.column_stack((inward, [0., 0., 1.]))
    mapping = jacobian.T @ basis
    moment_arm_m = .06
    if angular_jacobian is not None:
        # Two fingertips can also transmit a moment about the pad. Resolve it only at full rank.
        axes = np.column_stack((basis, np.cross(basis[:, 0], basis[:, 1])))
        full = np.column_stack((jacobian.T @ axes, moment_arm_m * angular_jacobian.T @ axes))
        if not np.isfinite(full).all() or not np.isfinite(compensated_effort_nm).all():
            raise MotionError("Opposed load estimation received nonfinite encoder or effort data.")
        wrench, _, rank, _ = np.linalg.lstsq(full, compensated_effort_nm, rcond=.035)
        if rank == 6:
            return np.array([wrench[0], wrench[1], moment_arm_m * wrench[4]])
        if yaw_jacobian is None:
            yaw_jacobian = angular_jacobian[2]
    if yaw_jacobian is not None:
        # Scale the moment column to comparable units for the conditioning check.
        mapping = np.column_stack((mapping, moment_arm_m * yaw_jacobian))
    if not np.isfinite(mapping).all() or not np.isfinite(compensated_effort_nm).all():
        raise MotionError("Opposed load estimation received nonfinite encoder or effort data.")
    load, _, rank, singular_values = np.linalg.lstsq(mapping, compensated_effort_nm, rcond=.035)
    if rank != mapping.shape[1] or singular_values[-1] < .025:
        raise MotionError("The arm configuration cannot resolve the pad load from effort.")
    if yaw_jacobian is not None:
        load[2] *= moment_arm_m
    return load
