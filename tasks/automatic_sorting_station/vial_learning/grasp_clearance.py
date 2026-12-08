"""Select an upright camera and jaw angle using the optically surveyed neighboring caps."""

import numpy as np

from vision import ROWS, slot_indices


# Counterclockwise outlines of the two separate convex pieces within 4.5 mm
# of the first fingertip, in mm at zero opening. These come from the fixed
# commissioned tool collision mesh. Finger two is point-reflected about the
# tool axis; the two prongs of either individual finger are asymmetric.
PRONGS = (
    np.array([(2.52, -8.59), (3.28, -8.02), (5.26, -5.44), (5.26, -5.01),
              (4.58, -3.73), (4.20, -3.36), (1.90, -3.33), (0., -5.23),
              (0., -6.91), (.43, -7.34), (2.33, -8.59)]),
    np.array([(2.52, 2.12), (4.39, 3.37), (5.26, 4.24), (5.23, 5.52),
              (3.36, 7.39), (1.68, 7.39), (0., 4.86), (.65, 3.99)]),
)
CAP_RADIUS_MM = 5.3
ENTRY_GAP_MM = 7.8
NARROW_ENTRY_GAP_MM = 7.2


def surveyed_neighbors(occupancy, slot, rack_axes, tool_axes, pitch_m):
    """Nominal neighboring cap centers in the selected tool's XY frame, in mm."""
    row, col = slot_indices(slot)
    neighbors = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if not (dr or dc) or not 0 <= row + dr < len(ROWS) or not 0 <= col + dc < 10:
                continue
            state = occupancy[f"Rack_A/{ROWS[row + dr]}{col + dc + 1}"]
            if state["state"] != "empty" or state["review"]:
                neighbors.append(tool_axes.T @ (rack_axes @ [dr, dc]) * (pitch_m * 1000.))
    return np.asarray(neighbors, dtype=float).reshape(-1, 2)


def _finger_clearance(x, y, gap_mm, cap_radius_mm):
    clearance = np.full(x.shape, np.inf)
    for sign in (-1., 1.):
        local = np.column_stack((sign * x - gap_mm / 2., sign * y))
        for prong in PRONGS:
            clearance = np.minimum(clearance, _prong_clearance(local, prong) - cap_radius_mm)
    return clearance


def entry_width_cost(neighbors_mm, gap_mm, registration_error_mm, cap_radius_mm=CAP_RADIUS_MM):
    """Score the measured pre-descent aperture against surveyed caps at the chosen yaw."""
    x, y = neighbors_mm.T
    margin = _finger_clearance(x, y, gap_mm, cap_radius_mm).min(initial=np.inf)
    narrow_margin = _finger_clearance(x, y, NARROW_ENTRY_GAP_MM, cap_radius_mm).min(initial=np.inf)
    # Ask only for clearance attainable at the smallest commissioned entry aperture.
    required_margin = min(narrow_margin, registration_error_mm)
    # Each finger travels half the full gap. Keep both errors in full-gap millimetres.
    width_error = max(0., NARROW_ENTRY_GAP_MM - gap_mm, 2. * (required_margin - margin))
    span = ENTRY_GAP_MM - NARROW_ENTRY_GAP_MM
    cost = .5 * width_error / (span + width_error)
    return {"measured_gap_mm": float(gap_mm), "neighbor_clearance_mm": float(margin) if np.isfinite(margin) else None,
            "required_clearance_mm": float(required_margin), "width_error_mm": float(width_error), "cost": float(cost)}


def ranked_grasps(occupancy, slot, rack_axes, tool_axes, pitch_m, entry_gap_mm=ENTRY_GAP_MM,
                  cap_radius_mm=CAP_RADIUS_MM):
    neighbors = surveyed_neighbors(occupancy, slot, rack_axes, tool_axes, pitch_m)
    angles = np.arange(-90., 90.1, 5.)
    rotation = np.radians(angles)
    c, s = np.cos(rotation), np.sin(rotation)
    clearance = np.full(len(angles), np.inf)
    for x, y in neighbors:
        nx, ny = x * c + y * s, -x * s + y * c
        # Both prongs of both fingers must clear a neighbor throughout closure.
        for gap in (entry_gap_mm, (entry_gap_mm + 5.9) / 2., 5.9):
            clearance = np.minimum(clearance, _finger_clearance(nx, ny, gap, cap_radius_mm))
    # Prefer the default camera attitude once the neighboring caps have room.
    score = np.minimum(clearance, 2.) - .003 * np.abs(angles)
    for i in np.argsort(-score, kind="stable"):
        yield angles[i], float(clearance[i])


def _prong_clearance(points, prong):
    squared = np.full(len(points), np.inf)
    inside = np.ones(len(points), dtype=bool)
    for a, b in zip(prong, np.roll(prong, -1, axis=0)):
        edge, shift = b - a, points - a
        along = np.clip((shift * edge).sum(-1) / (edge @ edge), 0., 1.)
        residual = shift - along[:, None] * edge
        squared = np.minimum(squared, (residual * residual).sum(-1))
        inside &= edge[0] * shift[:, 1] - edge[1] * shift[:, 0] >= 0
    return np.where(inside, -1., 1.) * np.sqrt(squared)
