"""Measured retention of the registered M2 vial during GPU extraction and return."""

import numpy as np
from scipy.spatial.transform import Rotation

# Empty and loaded A/F5 controls are in MyResults/M2/corner_grip_20261210.
# Equal load on two vertical faces at the cap/pad mean static friction of 0.615.
MIN_FINGER_NORMAL_N = 0.028


def endpoint_drift(sample, reference, height_mm):
    """Larger displacement of the base and cap in the measured two-finger frame."""
    base = np.asarray(sample["tube_base_in_jaw_mm"]) - reference["tube_base_in_jaw_mm"]
    axes = Rotation.from_quat([r["tube_quat_in_jaw_xyzw"] for r in (sample, reference)]).as_matrix()[:, :, 2]
    return max(np.linalg.norm(base), np.linalg.norm(base + height_mm * (axes[0] - axes[1])))


def functional_drift(sample, reference, height_mm):
    """Separate guided rotation during pickup from slip at the actual grip.

    During immersion the cap must stay in the fingers. Keep the two-end
    measurement everywhere else, including insertion into the destination.
    """
    if sample["phase"] not in ("closure", "lift") or sample["tube_base_in_slot_mm"][2] >= 0:
        return endpoint_drift(sample, reference, height_mm)
    rotation = Rotation.from_quat(
        [s["tube_quat_in_jaw_xyzw"] for s in (sample, reference)]
    )
    cap = np.array([s["tube_base_in_jaw_mm"] for s in (sample, reference)])
    cap = cap + rotation.apply([0, 0, height_mm])
    return np.linalg.norm(cap[0] - cap[1])


class GripInterval:
    """Compare opposed normal impulse over a 120 Hz command at 480 Hz physics."""

    def __init__(self):
        self.force = np.zeros(2)
        self.unsupported_ticks = 0

    def supported(self, step, normals, floor_n):
        if floor_n <= 0:
            if max(normals) <= 0:
                return False
            self.unsupported_ticks += 1
            self.force += normals
        if step % 4:
            return True
        enough = self.force.min() >= self.unsupported_ticks * MIN_FINGER_NORMAL_N
        self.force.fill(0)
        self.unsupported_ticks = 0
        return bool(enough)


def retained(trace, max_motion_mm, height_mm):
    """Compare both vial ends throughout lift, hold and return to the first airborne hold."""
    hold = next(row for row in trace if row["phase"] == "hold")
    reference = np.asarray(hold["tube_base_in_jaw_mm"])
    attitude = Rotation.from_quat(hold["tube_quat_in_jaw_xyzw"])
    cap = reference + height_mm * attitude.as_matrix()[:, 2]
    phases = {}
    for phase in ("lift", "hold", "return"):
        samples = [row for row in trace if row["phase"] == phase]
        loads = np.array([row["finger_normal_N"] for row in samples])
        positions = np.array([row["tube_base_in_jaw_mm"] for row in samples])
        rotations = Rotation.from_quat([row["tube_quat_in_jaw_xyzw"] for row in samples])
        axes = rotations.as_matrix()[:, :, 2]
        base_drift = np.linalg.norm(positions - reference, axis=1)
        cap_drift = np.linalg.norm(positions + height_mm * axes - cap, axis=1)
        bad = np.flatnonzero(~np.all(loads >= MIN_FINGER_NORMAL_N, axis=1))
        phases[phase] = {
            "samples": len(samples), "min_finger_normal_N": loads.min(0).tolist(),
            "first_weak_step": samples[bad[0]]["physics_step"] if bad.size else None,
            "max_base_drift_mm": float(base_drift.max()), "max_cap_drift_mm": float(cap_drift.max()),
            "max_base_drift_in_flange_mm": float(np.linalg.norm(
                np.array([r["tube_base_in_flange_mm"] for r in samples]) - hold["tube_base_in_flange_mm"], axis=1).max()),
            "max_relative_rotation_deg": float(np.rad2deg((attitude.inv() * rotations).magnitude()).max()),
            "pose_stable": bool(max(base_drift.max(), cap_drift.max()) <= max_motion_mm),
        }
    held = (all(phases[p]["first_weak_step"] is None and phases[p]["pose_stable"] for p in ("lift", "hold"))
            and all(r["tube_base_in_slot_mm"][2] > 0 for r in trace if r["phase"] == "hold"))
    returned = held and phases["return"]["first_weak_step"] is None and phases["return"]["pose_stable"]
    return {"pose_frame": "measured finger midpoint", "min_finger_normal_N": MIN_FINGER_NORMAL_N, "max_motion_mm": max_motion_mm,
                "phases": phases, "held_at_apex": bool(held), "held_to_release": bool(returned)}
