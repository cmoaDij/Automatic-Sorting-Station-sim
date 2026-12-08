"""Address-bound RGB fitting and a short collision-checked search for an occluded target."""

from dataclasses import dataclass

import cv2
import numpy as np
from station_geometry import MotionError, inside_slot_opening


class ViewBlocked(MotionError):
    """The checked view path was rejected before commanding motion."""


@dataclass
class TargetFit:
    point: np.ndarray
    evidence: list
    acquired: bool


def visible_opening(vision, image, flange, center, axes, depth):
    """Check evidence along each of the four dividers and through the empty interior."""
    half = vision.rack["pitch_m"] / 2
    xy = np.array([[i * half, j * half] for i in (-1, 1) for j in (-1, 1)])
    corners = center + xy @ axes.T
    uv = vision.project(corners, flange)
    if np.any(uv < 1) or np.any(uv >= np.array(vision.resolution) - 1):
        return False
    patch, scale, _ = vision.patch(image, flange, center, axes, half + 0.002, size=101)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(float)
    origin = (len(gray) - 1) // 2
    h = round(half / scale)
    # A divider should continue away from the center on both halves of every side.
    # Use the same 2-level contrast floor as the station's divider detector.
    for grid in (gray, gray.T):
        for sign in (-1, 1):
            line = origin + sign * h
            band = grid[:, line - 2 : line + 3].max(1)
            bg = (grid[:, line - 7] + grid[:, line + 7]) / 2
            for tail in (-1, 1):
                bins = origin + tail * np.arange(round(0.15 * h), round(0.85 * h))
                if np.median((band - bg)[bins]) < 2:
                    return False
    if depth is not None:
        # A visible opening has no closer object across its inner square.
        xy = (
            np.array([[x, y] for x in (-0.65, 0, 0.65) for y in (-0.65, 0, 0.65)])
            * half
        )
        samples = center + xy @ axes.T
        uv = np.rint(vision.project(samples, flange)).astype(int)
        camera = flange @ vision.flange_from_camera
        expected = ((samples - camera[:3, 3]) @ camera[:3, :3])[:, 2]
        measured = depth[uv[:, 1], uv[:, 0]]
        return bool(
            (
                np.isfinite(measured)
                & (measured >= expected - expected / vision.K[0, 0])
            ).all()
        )
    return True


def fit_depth_opening(vision, depth, flange, anchor, axes):
    """Fit the four depth transitions where an empty cavity meets a divider or outer wall."""
    width = vision.rack["clear_width_m"]
    grid = np.linspace(-width, width, 121)
    x, y = np.meshgrid(grid, grid)
    points = anchor + np.stack((x, y), axis=-1) @ axes.T
    uv = vision.project(points.reshape(-1, 3), flange).reshape(*x.shape, 2)
    if np.any(uv < 1) or np.any(uv >= np.array(vision.resolution) - 1):
        raise MotionError("The square depth patch is outside the wrist image")
    ij = np.rint(uv).astype(int)
    z = depth[ij[:, :, 1], ij[:, :, 0]]
    camera = flange @ vision.flange_from_camera
    expected = ((points - camera[:3, 3]) @ camera[:3, :3])[:, :, 2]
    # A 3-D recess must be resolved beyond a few native depth pixels. A raised
    # finger or a cap in the interior interrupts the contiguous span.
    pixel_m = expected.mean() / vision.K[0, 0]
    clear = np.isfinite(z) & (z > expected + max(4 * pixel_m, width / 6))
    offsets = []
    for mask in (clear, clear.T):
        middle = len(grid) // 2
        edges = []
        for line in mask[np.abs(grid) <= width / 4]:
            if not line[middle]:
                raise MotionError("Foreground interrupts the addressed opening")
            left = np.flatnonzero(~line[:middle])
            right = np.flatnonzero(~line[middle:])
            if not len(left) or not len(right):
                raise MotionError("An opening boundary is missing in depth")
            edges.append([grid[left[-1]], grid[middle + right[0]]])
        edges = np.asarray(edges)
        lo, hi = np.median(edges, axis=0)
        # The RGB divider detector uses the same metric tolerance on opposing sides.
        if abs(hi - lo - width) > 0.0025 or np.max(np.abs(edges - [lo, hi])) > 0.0025:
            raise MotionError("Depth boundaries do not outline one consistent opening")
        offsets.append((hi + lo) / 2)
    return anchor + axes @ offsets


def fit_target(vision, image, depth, flange, anchor, hint, axes, placing):
    """An order owns one unbiased cell. A perturbed hint can only propose a fit in it."""
    matches = []
    for start in (hint, anchor):
        try:
            if placing:
                point, _ = vision.opening_center(image, flange, start, axes)
                if not visible_opening(vision, image, flange, point, axes, depth):
                    continue
            else:
                point = vision.tube_center(image, flange, start, axes)
            if inside_slot_opening(point, anchor, axes, vision.rack["clear_width_m"]):
                matches.append(point)
        except MotionError:
            continue
    if not matches and placing and depth is not None:
        point = fit_depth_opening(vision, depth, flange, anchor, axes)
        if inside_slot_opening(point, anchor, axes, vision.rack["clear_width_m"]):
            return point
    if not matches:
        raise MotionError("The addressed rim or complete empty opening is not visible")
    # Competing centers substantially separated within one address need another view.
    if len(matches) == 2 and np.linalg.norm(matches[0] - matches[1]) > vision.rack.get(
        "vial_rim_radius_m", 0.00445
    ):
        raise MotionError("Competing optical centers in the marked cell")
    return min(matches, key=lambda p: np.linalg.norm(p - anchor))


def view_offsets(pitch):
    return np.array(
        [
            [0, 0, 0],
            [0, 0, 2 * pitch],
            [pitch, 0, 2 * pitch],
            [-pitch, 0, 2 * pitch],
            [0, pitch, 2 * pitch],
            [0, -pitch, 2 * pitch],
        ]
    )


def acquire_target(vision, anchor, hint, axes, placing, capture, move_view):
    """Capture first. Translate from the starting pose only if the target cannot be fitted.

    capture returns BGR, aligned metric depth (or None) and measured flange pose.
    move_view plans and drives a checked motion to the supplied absolute flange position.
    """
    evidence = []
    image, depth, flange = capture()
    origin = flange[:3, 3].copy()
    for offset in view_offsets(vision.rack["pitch_m"]).tolist():
        if any(offset):
            try:
                move_view(origin + axes @ offset[:2] + [0, 0, offset[2]])
            except ViewBlocked as exc:
                evidence.append({"offset_m": offset, "path_failure": str(exc)})
                continue
            image, depth, flange = capture()
        hint_uv = vision.project(hint[None], flange)[0].tolist()
        try:
            point = fit_target(
                vision, image, depth, flange, anchor, hint, axes, placing
            )
        except MotionError as exc:
            evidence.append(
                {"offset_m": offset, "hint_uv": hint_uv, "fit_failure": str(exc)}
            )
        else:
            evidence.append(
                {
                    "offset_m": offset,
                    "hint_uv": hint_uv,
                    "fit_uv": vision.project(point[None], flange)[0].tolist(),
                }
            )
            return TargetFit(point, evidence, True)
    return TargetFit(hint.copy(), evidence, False)
