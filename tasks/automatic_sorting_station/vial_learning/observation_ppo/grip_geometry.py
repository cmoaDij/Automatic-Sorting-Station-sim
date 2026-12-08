"""Select a fixed-heading entry within the visible cap using the surveyed neighbors."""

from copy import copy
from dataclasses import replace

import numpy as np

from motion import MotionError, fcl, transform
from vial_learning.goal_pick_observation import rim_at
from vision import ROWS, slot_indices


def optical_obstacles(s, rack, address, rim, frame, box="Rack_A"):
    collision = copy(s.planner.collision)
    # Reuse only the calibrated dimensions of the vessel. All cap centers in
    # this planning copy come from RGB survey addresses and the measured rim.
    template = list(collision.payload)
    cap = next(shape for shape in template if shape.name.endswith("/Cap"))
    collision.tubes = []
    poses = {}
    row, col = slot_indices(address)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if (dr == dc == 0 or not 0 <= row + dr < 10 or not 0 <= col + dc < 10):
                continue
            neighbor = f"{ROWS[row + dr]}{col + dc + 1}"
            state = s.slot_occupancy[box + "/" + neighbor]
            owner = "observed/" + neighbor
            expected = rim + rack[:3, :2] @ (np.array([dr, dc]) * s.vision.rack["pitch_m"])
            seen = None
            if frame is not None:
                try:
                    seen = s.vision.tube_center(frame.bgr, frame.world_from_flange, expected,
                                                rack[:3,:2], half=.0088, size=121, search=.0025)
                except MotionError:
                    pass
            if seen is None:
                if state["state"] == "empty" and not state["review"]:
                    continue
                seen = expected
            bottom = seen.copy()
            bottom[2] -= s.task.vial_length_m
            poses[owner] = transform(np.eye(3), bottom)
            collision.tubes.extend(replace(shape, owner=owner, name=owner+shape.name[shape.name.rfind("/"):])
                                   for shape in template)
    collision.update_tubes(poses)
    bottom = rim.copy()
    bottom[2] -= s.task.vial_length_m
    return collision, collision.placed(cap, transform(np.eye(3), bottom))


def finger_clearances(s, q, gap, target, fingers, request, neighbors=()):
    bodies = s.model.bodies(q, s.model.opening(gap))
    distances = []
    neighbor_distance = np.inf
    for finger in fingers:
        mat = bodies[finger.owner] @ finger.local
        a = fcl.Transform3f(mat[:3, :3], mat[:3, 3])
        b = fcl.Transform3f(target[1][:3, :3], target[1][:3, 3])
        distances.append(fcl.distance(finger.geometry, a, target[0].geometry, b, request, fcl.DistanceResult()))
        for geometry, neighbor_transform in neighbors:
            distance = fcl.distance(finger.geometry, a, geometry, neighbor_transform, request, fcl.DistanceResult())
            neighbor_distance = min(neighbor_distance, distance)
    return np.array(distances), neighbor_distance


def finger_distances(s, q, gap, target, fingers, request):
    return finger_clearances(s, q, gap, target, fingers, request)[0]


def choose_grip(s, rack, address, rim, frame):
    collision, target = optical_obstacles(s, rack, address, rim, frame)
    fingers = [f for f in collision.moving if f.owner in s.model.fingers]
    request = fcl.DistanceRequest()
    request.enable_signed_distance = True
    neighbors = [(obj[0].geometry, fcl.Transform3f(obj[1][:3, :3], obj[1][:3, 3])) for obj in collision.obstacles
                 if obj[0].name.startswith("observed/") and obj[0].name.endswith("/Cap")]
    registration_shift = np.linalg.norm((rim - rim_at(s.vision, rack, address))[:2])
    samples = np.vstack([rim, rim + .001 * rack[:3, 0], rim + .001 * rack[:3, 1]])
    pixels = s.vision.project(samples, frame.world_from_flange)
    meters_per_pixel = .001 / np.min(np.linalg.norm(pixels[1:] - pixels[0], axis=1))
    # Sub-pixel differences between two independently measured margins cannot
    # justify moving an otherwise centered grip towards a neighboring cap.
    desired_margin = max(0., registration_shift - meters_per_pixel) + collision.request.security_margin
    seed = s.task.q()
    pinch = s.model.grasp_in_flange
    offsets = sorted(((x,y) for x in np.arange(-3.,3.01,.5) for y in np.arange(-4.,4.01,.5)),
                     key=lambda d: np.hypot(*d))
    best = None
    for depth in (.0035, .0020, .0010):
        for x, y in offsets:
            offset = np.array([x*.001, y*.001, 0.])
            virtual = pinch - offset + [0.,0.,.0035-depth]
            aim = rim - s.vertical @ virtual - [0,0,.0035]
            try:
                q = s.model.solve(aim, s.vertical, seed)
            except MotionError:
                continue
            if collision.first_collision(q, s.model.opening(.0059), fingers_touch=True):
                continue
            for entry in (.0078, .0072, .0065, .0061):
                if collision.first_collision(q, s.model.opening(entry), fingers_touch=True):
                    continue
                clearance, to_neighbor = finger_clearances(s, q, entry, target, fingers, request, neighbors)
                closed = finger_distances(s, q, .004, target, fingers, request)
                entry_margin = min(clearance.min(), to_neighbor)
                # Prefer clearance on the way down, a balanced bite upon closure
                # and the existing centered grip before moving toward the rim.
                penalty = (np.hypot(x,y)*.25 + 1.5*abs(np.diff(closed)[0])*1000.
                           + 4.*max(0., desired_margin - entry_margin)*1000. + max(0.,closed.max())*1000.
                           + (.0035-depth)*350. + (.0078-entry)*65.)
                if best is None or penalty < best[0]:
                    best = penalty, virtual, entry, dict(offset_in_tool_mm=[x,y], bite_mm=depth*1000.,
                        entry_mm=entry*1000., entry_clearance_mm=(clearance*1000.).tolist(),
                        neighbor_clearance_mm=float(to_neighbor * 1000.) if np.isfinite(to_neighbor) else None,
                        observed_margin_mm=float(desired_margin * 1000.),
                        closing_clearance_mm=(closed*1000.).tolist())
                if x == y == 0. and depth == .0035 and entry == .0078 and entry_margin >= desired_margin:
                    return best[1:]
                if entry_margin >= desired_margin:
                    break
    if best is None:
        raise MotionError("No optically registered fixed-heading grasp cleared the neighbors and lid.")
    return best[1:]
