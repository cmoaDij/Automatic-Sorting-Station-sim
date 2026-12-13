"""Plan a guided K-row lift with the measured contact line and the existing arm."""

from dataclasses import dataclass

import numpy as np
from m2_jaw import smooth_fraction
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class GuideExit:
    """A measured K-row maneuver, expressed in rack and robot flange frames."""

    axis_in_rack: np.ndarray
    pinch_in_flange_m: np.ndarray
    lean_rad: float
    brake_m: float
    follow_rad: float

    def mirrored(self):
        # Reflect rack Y and swap fingers. A rotation axis is an axial vector.
        return GuideExit(
            self.axis_in_rack * [-1, 1, -1],
            self.pinch_in_flange_m * [-1, 1, 1],
            self.lean_rad,
            self.brake_m,
            self.follow_rad,
        )

    def lift(self, model, straight, foot, rack_rotation):
        """Return joint targets. Replay the full CAD path and loaded widths before use."""
        path = np.array(straight, dtype=float)
        first = model.flange(path[0])[:3, 3]
        axis = rack_rotation @ self.axis_in_rack
        # Original 36 mm trajectory, 19 waypoints. Keep the first 14 mm unchanged.
        if len(path) != 19 or not np.allclose(
            [model.flange(q)[2, 3] - first[2] for q in path],
            np.arange(19) * 0.002,
            atol=1e-6,
        ):
            raise ValueError("Guide exit requires the 2 mm vertical pickup path")

        def turn(i, frame, pivot, angle):
            rotation = Rotation.from_rotvec(axis * angle).as_matrix()
            path[i] = model.solve(
                pivot + rotation @ (frame[:3, 3] - pivot),
                rotation @ frame[:3, :3],
                path[i],
            )

        # Rotate about the rising foot while the straight shaft is inside the guide.
        for i in range(8, len(path)):
            frame = model.flange(path[i])
            pivot = foot + frame[:3, 3] - first
            turn(i, frame, pivot, self.lean_rad * smooth_fraction(min(1, (i - 7) / 4)))
        # Decelerate toward the outer edge as the rounded foot loses side support.
        offset = rack_rotation[:, 0] * self.brake_m
        for i in range(10, len(path)):
            frame = model.flange(path[i])
            goal = frame[:3, 3] + offset * smooth_fraction(min(1, (i - 9) / 4))
            path[i] = model.solve(goal, frame[:3, :3], path[i])
        # Once the nominal base clears the mouth, pivot about the loaded cap.
        for i in range(16, len(path)):
            frame = model.flange(path[i])
            pivot = frame[:3, 3] + frame[:3, :3] @ self.pinch_in_flange_m
            turn(i, frame, pivot, self.follow_rad * smooth_fraction((i - 15) / 3))
        return path

    def follow_residual(self, model, lift, rack_rotation, angle_rad):
        """Follow residual in-jaw roll over the last 4 mm of a screened K lift."""
        path = np.array(lift, dtype=float)
        if len(path) != 19:
            raise ValueError("Expected the 19-waypoint guided lift")
        axis = rack_rotation @ self.axis_in_rack
        for i in (17, 18):
            frame = model.flange(path[i])
            pivot = frame[:3, 3] + frame[:3, :3] @ self.pinch_in_flange_m
            angle = angle_rad * smooth_fraction((i - 16) / 2)
            rotation = Rotation.from_rotvec(axis * angle).as_matrix()
            path[i] = model.solve(
                pivot + rotation @ (frame[:3, 3] - pivot),
                rotation @ frame[:3, :3],
                path[i],
            )
        return path


def compensate_lateral_drift(model, lift, rack_rotation, displacement_xy_m):
    """Counter measured cap motion over the first 12 mm, fade out by 24 mm.

    The displacement is the desired position minus the observed position
    around the first 12 mm of lift, in the two rack axes. The caller must
    check the new path with the occupied rack and every loaded aperture.
    """
    path = np.array(lift, dtype=float)
    if len(path) != 19:
        raise ValueError("Expected the 19-waypoint guided lift")
    direction = rack_rotation[:, :2] @ np.asarray(displacement_xy_m)
    for i in range(1, 12):
        fraction = smooth_fraction(min(i, 12 - i) / 6)
        frame = model.flange(path[i])
        path[i] = model.solve(
            frame[:3, 3] + direction * fraction, frame[:3, :3], path[i]
        )
    return path
