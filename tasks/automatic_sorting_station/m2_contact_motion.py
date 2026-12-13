"""Deterministic 120 Hz motions for the force-limited M2 development fixture."""

from dataclasses import dataclass

import numpy as np
from m2_jaw import smooth_fraction, travel_samples
from m2_layout import RESTING_GAP_M
from m2_retention import MIN_FINGER_NORMAL_N

PITCH_SEGMENTS = 7
RISE_SAMPLES = 4
RISE_COMMANDS = PITCH_SEGMENTS * RISE_SAMPLES


@dataclass(frozen=True)
class SliderProgram:
    """Slider effort ceilings in N. Tick one is the first width command."""

    onset: float
    loaded: float
    airborne: float
    start: int = 17
    finish: int = 30

    @classmethod
    def for_route(cls, jaw, route):
        jaw.check_route(route)
        first = route.get("pickup_effort_limit_n", jaw.slider_effort_limit_n)
        loaded = route.get("hold_N", first)
        air = route.get("air_N", loaded)
        if not (
            0 < loaded <= jaw.slider_effort_limit_n
            and 0 < air <= jaw.slider_effort_limit_n
        ):
            raise ValueError("Loaded effort outside the calibrated slider range")
        start, finish = route.get("ramp_ticks", (17, 30))
        if not 0 <= start < finish <= 60:
            raise ValueError("Effort ramp must fit the half-second squeeze")
        if "lift_during_close" in route:
            begin, fraction = route["lift_during_close"]
            if not 0 <= begin < 1 or not 0 < fraction <= 1:
                raise ValueError("Early rise must stay on the first lift segment")
        if "center_after" in route:
            tick = route["center_after"]
            if (
                type(tick) is not int
                or tick < 0
                or tick % 4
                or air < MIN_FINGER_NORMAL_N
                or loaded < MIN_FINGER_NORMAL_N
            ):
                raise ValueError(
                    "Centering requires a command boundary and opposed load reserve"
                )
        return cls(first, loaded, air, start, finish)

    def limit(self, tick):
        u = min(1, max(0, (tick - self.start) / (self.finish - self.start)))
        return self.onset + (self.loaded - self.onset) * smooth_fraction(u)


def contact_width(tick, opened, closed, contact, seated):
    """Slow the commanded closure between geometric touch and observed pad compression."""
    if tick <= 16:
        return opened + (contact - opened) * smooth_fraction(tick / 16)
    if tick <= 30:
        return contact + (seated - contact) * smooth_fraction((tick - 16) / 14)
    return seated + (closed - seated) * smooth_fraction((tick - 30) / 30)


def pickup_commands(model, route, device):
    """Yield phase, six joint targets, width drive target, slider ceiling and physics ticks."""
    import torch

    def tensor(data):
        return torch.as_tensor(data, device=device, dtype=torch.float32)

    program = SliderProgram.for_route(model.padded_jaw, route)
    down, up = tensor(route["descent"]), tensor(route["lift"])
    subdivisions = 4 * route.get("lift_time_scale", 1)
    steps = subdivisions * (len(up) - 1)
    change = route.get("air_after", steps // 2)
    if "air_after" in route and (
        type(change) is not int or not 0 <= change <= steps - 12
    ):
        raise ValueError("Load transition must fit the lift")
    sustained = route.get("reload_N", program.airborne)
    if "reload_N" in route and (
        steps - change < 24
        or not program.airborne < sustained <= model.padded_jaw.slider_effort_limit_n
    ):
        raise ValueError("Airborne reload requires two ramps and a valid higher effort")
    opened = tensor(model.opening(route["entry_gap_m"]))
    closed = tensor(model.opening(route["closed_gap_m"]))
    yield "settle", down[0], opened, program.onset, 60
    for q in travel_samples(down, 4, True):
        yield "descent", q, opened, program.onset, 4
    grasp = down[-1]
    yield "closure", grasp, opened, program.onset, 60
    lead = route.get("lift_during_close")
    slow = route.get("contact_widths_m")
    if slow:
        if not route["entry_gap_m"] > slow[0] > slow[1] > route["closed_gap_m"]:
            raise ValueError(
                "Contact and compressed widths must fall within the closing stroke"
            )
        contact, seated = (tensor(model.opening(x)) for x in slow)
    overlap = route.get("lift_at_load", False)
    last = program.finish if overlap else 60
    if overlap and lead:
        raise ValueError("Use only one early lift schedule")
    correction = None
    if "correction_rad" in route:
        correction = tensor(route["correction_rad"])
        if correction.shape != (60, 6) or not torch.isfinite(correction).all():
            raise ValueError("Expected a finite closing correction for each command")
        # During overlap the arm departs from the last corrected pose. Never
        # truncate a moving correction or jump back to the nominal pose.
        if overlap:
            if (correction[last:] != correction[last - 1]).any():
                raise ValueError("Closing correction is still moving at lift")
        elif correction[-1].any():
            raise ValueError(
                "Closing corrections must return to the screened lift path"
            )

    def width_at(tick):
        return (
            contact_width(tick, opened, closed, contact, seated)
            if slow
            else opened + (closed - opened) * smooth_fraction(tick / 60)
        )

    # A saturated drive can stay on its width ramp as the arm begins to rise.
    for tick in range(1, last + 1):
        width = width_at(tick)
        target = grasp
        if lead:
            start, fraction = tensor(lead)
            progress = ((tick / 60 - start) / (1 - start)).clamp(0, 1)
            target = torch.lerp(grasp, up[1], smooth_fraction(progress) * fraction)
        if correction is not None:
            target = target + correction[tick - 1]
        yield "closure", target, width, program.limit(tick), 4
    if not overlap:
        yield "closure", target, closed, program.loaded, 60
    for tick, q in enumerate(travel_samples([target, *up[1:]], subdivisions, True), 1):
        # Blend into the travel effort after the measured guide transition.
        u = min(1, max(0, (tick - change) / 12))
        effort = program.loaded + (program.airborne - program.loaded) * smooth_fraction(
            u
        )
        # On the K routes the last measured guide load precedes command 48.
        # Restore the carrying effort over the following 0.1 s, without a step.
        if tick > change + 12 and sustained != program.airborne:
            v = min(1, (tick - change - 12) / 12)
            effort = program.airborne + (
                sustained - program.airborne
            ) * smooth_fraction(v)
        width = width_at(last + tick) if last + tick < 60 else closed
        yield "lift", q, width, effort, 4
    for _ in range(60):
        yield "hold", up[-1], closed, sustained, 4


def pitch_departure(model, lift_joints, pitch_m, toward_reader_xy):
    """Rise one pitch above the pickup hold, then advance one pitch toward the reader.

    Check the resulting joint commands against the measured payload and stock before use.
    Both moves preserve the commanded flange attitude and have independent speed ramps.
    """
    q = np.asarray(lift_joints)
    attitude = model.flange(q)[:3, :3]
    toward = np.asarray(toward_reader_xy)
    lateral = np.r_[toward / np.linalg.norm(toward), 0] * pitch_m
    targets = []
    for delta, samples in ((np.array([0, 0, pitch_m]), RISE_SAMPLES), (lateral, 16)):
        origin = model.flange(q)[:3, 3]
        segment = [q]
        for t in np.linspace(0, 1, PITCH_SEGMENTS + 1)[1:]:
            q = model.solve(origin + t * delta, attitude, q)
            segment.append(q)
        targets.extend(travel_samples(segment, samples, True))
    return np.array(targets)


def source_rail_contact(sample, rise_command):
    """Keep a loaded vertical exit under observation until it clears the rail."""
    return (
        1 <= rise_command <= RISE_COMMANDS
        and sample["phase"] == "transport"
        and sample["tube_base_in_slot_mm"][2] > 0
        and sample["source_side_only"]
        and min(sample["finger_normal_N"]) >= MIN_FINGER_NORMAL_N
        and bool(sample["wall"])
        and all(
            p["point_mm"][2] > 0 and p["separation_um"] >= 0 for p in sample["wall"]
        )
    )


def departure_effort(jaw, segment, hold_n, tick):
    """Time the grip ramp to vertical departure or a later measured wrist turn."""
    goal = segment["depart_N"]
    if not 0 < goal <= jaw.slider_effort_limit_n:
        raise ValueError("Invalid departure effort")
    ramp = 12  # 0.1 s at 120 Hz, as in the lift effort schedule.
    delay = segment.get("change_after", 0)
    if "change_after" in segment and (
        type(delay) is not int or delay < 0 or delay + ramp > len(segment["commands"])
    ):
        raise ValueError("Effort change must fit the departure")
    if "restore_after" in segment:
        start = segment["restore_after"]
        if (
            type(start) is not int
            or start < delay + ramp
            or start + ramp > len(segment["commands"])
        ):
            raise ValueError(
                "Restoration must follow the first ramp and fit the departure"
            )
        if tick > start:
            return goal + (hold_n - goal) * smooth_fraction(
                min(1, (tick - start) / ramp)
            )
    if tick <= delay:
        return hold_n
    return hold_n + (goal - hold_n) * smooth_fraction(min(1, (tick - delay) / ramp))


def in_seating_band(sample, depth_mm):
    """The registered seating geometry, independent of the instantaneous floor load."""
    return (
        0 <= sample["gap_um"] <= 47.5
        and sample["tube_base_in_slot_mm"][2] + depth_mm <= 0.0475
        and sample["immersed_wall_clearance_mm"] >= 0
        and sample["tube_axis_in_slot"][2] > 0
    )


def supported(sample, depth_mm):
    """Require the registered base-height band and actual upward support before unloading."""
    return sample["floor_normal_N"] > 0 and in_seating_band(sample, depth_mm)


def loaded_foot_support(samples, depth_mm, radius_m):
    """Allow initial unloading on the real foot after 15 loaded commands.

    The bottom center can be above the loaded edge by at most the projected
    radius. The true lowest point must stay in the original support band.
    This condition never qualifies withdrawal or a settled vial.
    """
    if len(samples) != 15 * 4:
        return False
    for row in samples:
        axis = row["tube_axis_in_slot"]
        height = row["tube_base_in_slot_mm"][2] + depth_mm
        if not (
            row["phase"] == "loaded"
            and row["floor_normal_N"] > 0
            and min(row["finger_normal_N"]) >= MIN_FINGER_NORMAL_N
            and 0 <= row["gap_um"] <= 47.5
            and row["immersed_wall_clearance_mm"] >= 0
            and axis[2] > 0
            and 0 <= height <= 0.0475 + 1000 * radius_m * np.linalg.norm(axis[:2])
        ):
            return False
    return True


def releasing_on_floor(sample, before_release, depth_mm):
    """Allow unloading transients only within the seat after measured weight transfer."""
    return (
        sample["phase"] == "opening"
        and supported(before_release, depth_mm)
        and in_seating_band(sample, depth_mm)
    )


def release_in_guide(sample, before_release, depth_mm, height_mm, max_motion_mm):
    """Allow observation of a small opening rebound pending full support recovery."""
    if not (
        sample["phase"] == "opening"
        and (
            supported(before_release, depth_mm)
            or before_release.get("confirmed_foot_dwell", False)
        )
        and sample["gap_um"] >= 0
        and sample["tube_base_in_slot_mm"][2] < 0
        and sample["immersed_wall_clearance_mm"] >= 0
        and sample["tube_axis_in_slot"][2] > 0
    ):
        return False
    base = np.subtract(
        sample["tube_base_in_slot_mm"], before_release["tube_base_in_slot_mm"]
    )
    axis = np.subtract(sample["tube_axis_in_slot"], before_release["tube_axis_in_slot"])
    return bool(
        max(np.linalg.norm(base), np.linalg.norm(base + height_mm * axis))
        <= max_motion_mm
    )


def released_support(previous, sample, depth_mm):
    """Track the last fully supported pose after a tilted handoff and pad clearance."""
    if sample["phase"] not in ("opening", "open_hold"):
        return None
    if max(sample["finger_normal_N"]) > 0 or sample["floor_normal_N"] <= 0:
        return None
    if supported(sample, depth_mm):
        return sample
    # A transient flagged by the outline observer cannot establish support.
    return previous if sample["gap_um"] < 0 else None


def unloaded_outline_event(
    sample, before_release, depth_mm, cooked_gap_um, *, released=None
):
    """Observe a supported roll after both pads clear, never qualify it as a seat.

    The submitted outline can extend below the solver hull. Only observe
    this difference in the existing opening dwell. The unmodified outline
    check must be satisfied before withdrawal and at every terminal sample.
    """
    return (
        sample["phase"] in ("opening", "open_hold")
        and (
            supported(before_release, depth_mm)
            or (
                before_release.get("confirmed_foot_dwell", False)
                and released is not None
                and supported(released, depth_mm)
            )
        )
        and max(sample["finger_normal_N"]) == 0
        and sample["floor_normal_N"] > 0
        and sample["floor_separation_um"] >= 0
        and sample["gap_um"] < 0 < cooked_gap_um <= 47.5
        and 0 <= sample["tube_base_in_slot_mm"][2] + depth_mm <= 0.0475
        and sample["immersed_wall_clearance_mm"] >= 0
        and sample["tube_axis_in_slot"][2] > 0
    )


def safe_increment(model, sample, goal, radius_m):
    """Conservative vertical travel of the finite foot during the next robot command."""
    current = model.flange(sample["actual_q"])
    delta = model.flange(np.asarray(goal, dtype=np.float32)) - current
    lever = np.linalg.norm(sample["tube_base_in_flange_mm"]) * 0.001 + radius_m
    drop = np.linalg.norm(delta[:3, 3]) + lever * np.linalg.norm(delta[:3, :3], ord=2)
    return sample["gap_um"] * 1e-6 - drop >= RESTING_GAP_M


def projected_foot_drop(model, sample, goal, vertices, up):
    """Bound travel toward the measured floor on the four nominal arm substeps.

    Each vertex starts at least the reported minimum gap above the plane.
    Project its actual lever, including the sign of wrist rotation, onto the
    live floor normal. A held transform is a prediction for one command only.
    """
    from scipy.spatial.transform import Rotation

    initial = np.asarray(sample["actual_q"])
    current = model.flange(initial)
    rotation = Rotation.from_quat(sample["tube_quat_in_flange_xyzw"])
    points = rotation.apply(vertices) + np.multiply(
        sample["tube_base_in_flange_mm"], 0.001
    )
    drop = 0.0
    for q in np.linspace(initial, np.asarray(goal, dtype=np.float32), 5)[1:]:
        delta = model.flange(q) - current
        direction = up @ delta[:3, :3]
        drop = max(drop, -up @ delta[:3, 3] - (points @ direction).min())
    return float(drop)


def stationary_foot_clearance(model, sample, goal, foot, hull, up):
    """Predict both floor distances if the existing arm setpoint stays fixed.

    The CAD bottom must clear the actual floor. The cooked hull must also
    retain its solver rest distance. This prediction cannot establish support.
    """
    from scipy.spatial.transform import Rotation

    normal = Rotation.from_quat(sample["tube_quat_in_slot_xyzw"]).as_matrix()[2]
    gap = sample["gap_um"] * 1e-6
    native = gap + (hull @ normal).min() - (foot @ normal).min()
    mesh_end = gap - projected_foot_drop(model, sample, goal, foot, up)
    hull_end = native - projected_foot_drop(model, sample, goal, hull, up)
    return {
        "mesh_um": float(mesh_end * 1e6),
        "native_um": float(hull_end * 1e6),
        "clear": bool(mesh_end >= 0 and hull_end >= RESTING_GAP_M),
    }


def terminal_result(samples, height_mm, radius_m, bounds, depth_mm):
    """Check the actual post-withdrawal samples in the moving rack frame."""
    if len(samples) != 20:
        raise ValueError("Expected 20 terminal samples at 30 Hz")
    base = np.asarray([r["tube_base_in_slot_mm"] for r in samples])
    axis = np.asarray([r["tube_axis_in_slot"] for r in samples])
    ends = np.stack((base, base + height_mm * axis), axis=1)
    excursion = np.linalg.norm(np.ptp(ends, axis=0), axis=1).max()
    slope = axis[:, :2] / axis[:, 2:]
    mouth = base[:, :2] - base[:, 2:] * slope
    extent = 1000 * radius_m * np.sqrt(1 + slope**2)
    lo, hi = np.asarray(bounds) * 1000
    clearance = np.minimum(
        np.minimum(mouth, base[:, :2]) - extent - lo,
        hi - np.maximum(mouth, base[:, :2]) - extent,
    ).min()
    floor = sum(r["floor_normal_N"] > 0 for r in samples)
    passed = (
        all(supported(r, depth_mm) for r in samples)
        and excursion < 0.0475
        and clearance >= 0
    )
    return {
        "passed": bool(passed),
        "floor": floor,
        "samples": len(samples),
        "min_wall_mm": float(clearance),
        "motion_mm": float(excursion),
        "minimum_axis_z": float(axis[:, 2].min()),
    }


def centered_efforts(load_n, positions, velocities, slider_mass_kg):
    """Differential force using the two slider encoders in metres and metres per second."""

    # A critically damped midpoint with a 0.1 s settling time (12 commands).
    omega = 4 / 0.1
    restoring = slider_mass_kg * (
        omega**2 * np.mean(positions) + 2 * omega * np.mean(velocities)
    )
    reserve = load_n - MIN_FINGER_NORMAL_N
    delta = np.clip(restoring, -reserve, reserve)
    return float(load_n + delta), float(load_n - delta)
