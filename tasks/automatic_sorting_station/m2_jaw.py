"""The physical width command and the force-limited translation drive used in M2."""

from dataclasses import dataclass

import numpy as np


class LostCarriedTube(RuntimeError):
    """The initial pickup lost opposed pad load during a commanded observation motion."""


@dataclass(frozen=True)
class PaddedJaw:
    width_m: float
    torque_nm: float
    thickness_m: float
    width_travel_m_per_rad: float | None
    linear_limit_n: float
    direct_finger_drives: bool = False
    slider_effort_limit_n: float | None = None

    @classmethod
    def read(cls, joint):
        width = joint.GetAttribute("station:commandWidthM").Get()
        if width is None:
            return None
        return cls(
            width,
            joint.GetAttribute("station:motorTorqueLimitNm").Get(),
            joint.GetAttribute("station:innerPadThicknessM").Get(),
            joint.GetAttribute("station:effectiveWidthTravelMPerRad").Get(),
            joint.GetAttribute("drive:linear:physics:maxForce").Get(),
            bool(joint.GetAttribute("station:directFingerDrives").Get()),
            joint.GetAttribute("station:sliderEffortLimitN").Get(),
        )

    def report(self):
        return {
            "command_width_mm": self.width_m * 1000,
            "motor_torque_limit_nm": self.torque_nm,
            "pad_thickness_mm": self.thickness_m * 1000,
            "width_drive_limit_n": self.linear_limit_n,
            "simulated_slider_effort_limit_n": self.slider_effort_limit_n,
            "drive_mode": "opposed physical sliders"
            if self.direct_finger_drives
            else "mimic sliders",
            "torque_conversion": "inherited simulation force limit"
            if self.width_travel_m_per_rad is None
            else "effective width travel per motor radian",
            "effective_width_travel_m_per_rad": self.width_travel_m_per_rad,
        }

    def check_route(self, row):
        if row["closed_gap_m"] != self.width_m or row["entry_gap_m"] <= self.width_m:
            raise ValueError(
                "Padded pickup requires an entry above the fixed hardware close width. Regenerate the route."
            )
        if "pickup_effort_limit_n" in row:
            limit = row["pickup_effort_limit_n"]
            if self.slider_effort_limit_n is None or not 0 < limit <= self.slider_effort_limit_n:
                raise ValueError("Pickup effort must be positive and within the calibrated slider limit")
        if "lift_time_scale" in row:
            scale = row["lift_time_scale"]
            if type(scale) is not int or scale < 1:
                raise ValueError("Lift time scale must be a positive integer")
        if "descent_widths_m" in row:
            widths = np.asarray(row["descent_widths_m"])
            if not (
                widths.shape == (len(row["descent"]),)
                and np.isfinite(widths).all()
                and np.all(np.diff(widths) <= 0)
                and np.isclose(widths[0], row["entry_gap_m"], atol=1e-10)
                and np.isclose(widths[-1], self.width_m, atol=1e-10)
            ):
                raise ValueError(
                    "Descent widths must narrow from entry to the close command at the joint waypoints"
                )


def set_width_target(arm, jaw_indices, width, settings):
    """Command a batch of full widths, in metres, on the drives present in the asset."""
    if settings and settings.direct_finger_drives:
        targets = width[:, [0, 0, 0]]
        targets[:, 1] *= 0.5
        targets[:, 2] *= -0.5
        arm.set_joint_position_targets(targets, joint_indices=jaw_indices)
    else:
        arm.set_joint_position_targets(width, joint_indices=jaw_indices[:1])


def smooth_fraction(t):
    return t * t * (3 - 2 * t)


def cycle_timing(row):
    """GPU lanes sharing a clock must reach observation stops and release together."""
    entry = len(row.get("descent", ()))
    lift = len(row.get("lift", ()))
    return (
        entry,
        lift,
        len(row["return_path"]) if "return_path" in row else max(0, lift - 1),
        len(row["withdrawal"]) if "withdrawal" in row else max(0, entry - 1),
        tuple(v["stop"] for v in row.get("observation_moves", [])),
    )


def travel_samples(points, subdivisions, smooth):
    """Keep the archived joint segments and sample a smooth start and stop."""
    segments = len(points) - 1
    steps = segments * subdivisions
    for tick in range(1, steps + 1):
        distance = (
            smooth_fraction(tick / steps) * segments if smooth else tick / subdivisions
        )
        index = min(segments - 1, int(distance))
        yield points[index] + (points[index + 1] - points[index]) * (distance - index)
