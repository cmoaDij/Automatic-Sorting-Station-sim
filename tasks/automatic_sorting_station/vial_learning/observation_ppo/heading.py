"""Select one upright heading before the initial observation, using the optical rack survey."""

import numpy as np
from scipy.spatial.transform import Rotation

from station_geometry import MotionError, apply
from vial_learning.goal_pick_observation import rim_at
from vision import slot_center

from .grip_geometry import optical_obstacles


def select_heading(s, rack, home, angles, *, placing):
    tip = s.model.grasp_in_flange
    rim = rim_at(s.vision, rack, s.args.source)
    red, _ = optical_obstacles(s, rack, s.args.source, rim, None)
    if placing:
        slot = slot_center(s.vision.rack, "Rack_B", s.args.destination)
        opening = apply(rack, slot)
        slot[2] = s.vision.rack["tube_top_m"]
        yellow, _ = optical_obstacles(s, rack, s.args.destination, apply(rack, slot), None, "Rack_B")
    seed = s.task.q()
    ranked = []
    for yaw in angles:
        attitude = s.vertical @ Rotation.from_euler("z", yaw, degrees=True).as_matrix()
        observation = np.eye(4)
        observation[:3, :3], observation[:3, 3] = attitude, home
        grasp = rim - attitude @ tip - [0., 0., .0035]
        try:
            start = s.model.solve(home, attitude, seed)
            at_cap = s.model.solve(grasp, attitude, start)
            from_cap = s.model.solve(grasp + [0., 0., .052], attitude, at_cap)
            joints = [start, from_cap, at_cap]
            if red.first_collision(start, s.model.opening(.013)):
                continue
            if red.first_collision(at_cap, s.model.opening(.0059), fingers_touch=True):
                continue
            aperture = next((gap for gap in (.0078, .0072, .0065, .0061)
                             if not red.first_collision(at_cap, s.model.opening(gap), fingers_touch=True)), None)
            if aperture is None:
                continue
            margin, release = 0., .030
            if placing:
                pixel = s.vision.project(opening[None], observation)[0]
                margin = float(np.minimum(pixel, np.array(s.vision.resolution) - 1 - pixel).min())
                if margin < 5.:
                    continue
                crossing = opening - attitude @ (tip + [0., 0., s.task.vial_length_m - .0035])
                final = s.height(crossing, .188 if s.args.destination == "H2" else .193)
                high = s.height(final, .250)
                above, at_hole = (s.model.solve(x, attitude, start) for x in (high, final))
                joints.extend([start, above, at_hole])
                if yellow.first_collision(at_hole, s.model.opening(.0072)):
                    continue
                release = next((gap for gap in (.030, .020, .016)
                                if not yellow.first_collision(at_hole, s.model.opening(gap))), None)
                if release is None:
                    continue
            j = np.stack(joints)
            winding = np.rint((j[:, 5] - j[:, 0] - np.deg2rad(yaw)) / (2. * np.pi)).astype(int)
            if np.any(winding != winding[0]):
                continue
            slack = float(np.rad2deg(np.min(np.minimum(j - s.model.limits[:, 0], s.model.limits[:, 1] - j))))
            # Wider viable jaw travel, conventional row/column alignment and
            # distance from the mechanical stops improve the native margin.
            axis_error = abs((yaw + 45.) % 90. - 45.)
            rank = (round(aperture * 1000., 1), -axis_error, min(slack, 10.),
                    min(margin, 30.), release)
            ranked.append((rank, yaw, release))
        except MotionError:
            continue
    if not ranked:
        raise MotionError("No observed upright heading connects the specified cells to the common observation.")
    _, yaw, release = max(ranked, key=lambda item: item[0])
    return yaw, release
