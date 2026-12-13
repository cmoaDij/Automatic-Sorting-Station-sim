"""Plan a loaded return from the measured apex, with an above-mouth correction."""

import numpy as np
from m2_verify_pick import verify_return
from scipy.spatial.transform import Rotation

ALIGN_SEGMENTS = 8
FEED_SEGMENTS = 52
EXIT_SEGMENTS = 12


def smooth_alignment(path, count):
    """Keep the timing and high waypoints without velocity jumps at IK segments."""
    from m2_jaw import smooth_fraction
    from scipy.interpolate import CubicSpline

    u = smooth_fraction(np.arange(1, count + 1) / count)
    spline = CubicSpline(np.linspace(0, 1, len(path)), path)
    trajectory = spline(u)
    trajectory[-1] = path[-1]
    return trajectory


class LiveReturnPlanner:
    """Collision-check the carried tube against this replica's actual occupied fixture."""

    reference = "/World/Tubes/Rack_A_R01_C01"

    def __init__(self, stage, model, inventory, indices, fixtures, origins):
        from m2_layout import positions
        from m2_pick import dense_scene

        self.model = model
        self.guard, _, _ = dense_scene(stage, model, positions(stage), self.reference, full_stock=False)
        self.authored_fixture = self.guard.fixture
        actors = {"/World/Tubes/" + name for name in indices[0]}
        self.guard.tubes = [shape for shape in self.guard.tubes if shape.owner in actors]
        xyz, q = inventory.get_world_poses()
        self.xyz = xyz.cpu().numpy()
        self.rotations = Rotation.from_quat(q.cpu().numpy(), scalar_first=True).as_matrix()
        self.indices, self.fixtures, self.origins = indices, fixtures, origins

    def plan(self, lane, row, sample, foot, center, rotation, bounds, depth):
        from m2_layout import ROOT
        from motion import MotionError

        stock = {}
        for name, idx in self.indices[lane].items():
            tf = np.eye(4)
            tf[:3, :3], tf[:3, 3] = self.rotations[idx], self.xyz[idx] - self.origins[lane]
            stock["/World/Tubes/" + name] = tf
        guard = self.guard
        fixtures = self.fixtures[lane]
        guard.fixture = [guard.placed(part[0], fixtures[part[0].owner]) if part[0].owner in fixtures else part
                         for part in self.authored_fixture]
        guard.seated_depth_m = depth
        guard.target_box = ROOT + "/Box_" + row["rack"]
        guard.source_floor = guard.target_box + "/SlotFloor"
        lo, hi = bounds
        # Corner shell faces are farther from the nominal lattice than the dividers.
        # Start at the midpoint of the four measured faces to maximize shaft clearance.
        for xy in ((hi + lo) / 2, (hi + lo) / 4, np.zeros(2)):
            try:
                plan = measured_plan(self.model, row, sample, foot, center, rotation, xy, depth)
                seated = self.model.flange(plan["return_path"][-1]) @ plan["measured_held_at_commanded_flange"]
                seated[:3, 3] = center + rotation @ np.r_[xy, -depth]
                stock[self.reference] = seated
                guard.update_tubes(stock)
                plan["measured_return"]["configuration_checks"] = verify_return(self.model, guard, plan)
                return plan
            except MotionError as error:
                last = str(error)
        raise MotionError(last)


def guided_turn(arm, q, rack, foot, axis, center, section, travel, count, *,
                shift_xy=(0., 0.), approach_angle_rad=None):
    """Align the start of the full-diameter shaft, then right it while descending."""
    from m2_jaw import smooth_fraction

    f = arm.flange(q)
    wrist = f[:3, :3]
    up = rack[:, 2]
    correction = Rotation.align_vectors(up[None], axis[None])[0].as_rotvec()
    angle = np.linalg.norm(correction)
    early = 0.
    if approach_angle_rad is not None and angle > approach_angle_rad:
        early = 1 - approach_angle_rad / angle
    point = foot + axis * section
    slide = rack[:, :2] @ shift_xy
    lever = point - f[:3, 3]
    targets = []
    for k in range(1, travel + count + 1):
        stroke = smooth_fraction(min(k / travel, 1.0))
        progress = smooth_fraction(max(0.0, (k - travel) / count))
        # Remove only the excess inclination while the shaft is still in air.
        # Leave the ring trajectory and the final orientation unchanged.
        turn = Rotation.from_rotvec((early * stroke + (1 - early) * progress) * correction).as_matrix()
        pivot = point + (center - point) * stroke - up * section * progress + slide * progress
        q = arm.solve(pivot - turn @ lever, turn @ wrist, q)
        targets.append(q)
    return np.asarray(targets)


def command_grip(flange, sample, foot, axis):
    """Reconcile measured vial and wrist frames for IK only."""
    relative = np.eye(4)
    relative[:3, :3] = Rotation.from_quat(sample["tube_quat_in_flange_xyzw"]).as_matrix()
    relative[:3, 3] = .001 * np.asarray(sample["tube_base_in_flange_mm"])
    # Compensate the difference between the measured flange and the commanded FK.
    measured = flange @ relative
    measured[:3, 3] = foot
    measured[:3, :3] = Rotation.align_vectors(axis[None], measured[:3, 2][None])[0].as_matrix() @ measured[:3, :3]
    held = np.linalg.solve(flange, measured)
    return relative, held


def measured_plan(model, row, sample, foot, center, slot_rotation, goal_xy, depth, *, keep_tilt=False, yaw_deg=0., turn_height=None, target_axis=None):
    """Align above the mouth. Any commanded yaw rotates about the carried foot."""
    q = np.asarray(row["lift_joints"])
    flange = model.flange(q)
    axis = slot_rotation @ sample["tube_axis_in_slot"]
    direction = slot_rotation[:, 2] if target_axis is None else slot_rotation @ target_axis
    upright = Rotation.identity() if keep_tilt else Rotation.align_vectors(direction[None], axis[None])[0]
    if yaw_deg and turn_height is None:
        upright = Rotation.from_rotvec(np.deg2rad(yaw_deg) * slot_rotation[:, 2]) * upright
    relative, held = command_grip(flange, sample, foot, axis)

    def solve(point, fraction, seed, yaw=0.):
        attitude = Rotation.from_rotvec(fraction * upright.as_rotvec()).as_matrix() @ flange[:3, :3]
        if yaw:
            attitude = Rotation.from_rotvec(np.deg2rad(yaw) * slot_rotation[:, 2]).as_matrix() @ attitude
        return model.solve(point - attitude @ held[:3, 3], attitude, seed)

    hover_z = sample["tube_base_in_slot_mm"][2] * .001
    above = center + slot_rotation @ np.r_[goal_xy, hover_z]
    release = center + slot_rotation @ np.r_[goal_xy, .002 - depth]
    path = [q]
    for u in np.linspace(0., 1., ALIGN_SEGMENTS + 1)[1:]:
        path.append(solve(foot + u * (above - foot), u, path[-1]))
    alignment_end = len(path) - 1
    if turn_height is None:
        for u in np.linspace(0., 1., FEED_SEGMENTS + 1)[1:]:
            path.append(solve(above + u * (release - above), 1., path[-1]))
    else:
        # Reverse the corner pickup. Turn at the measured rail clearance
        # height, with the carried foot as the pivot and the arm as actuator.
        pivot = center + slot_rotation @ np.r_[goal_xy, turn_height - depth]
        for u in np.linspace(0., 1., FEED_SEGMENTS + 1)[1:]:
            path.append(solve(above + u * (pivot - above), 1., path[-1]))
        turn_start = len(path) - 1
        for yaw in np.linspace(0., yaw_deg, 49)[1:]:
            path.append(solve(pivot, 1., path[-1], yaw))
        for u in np.linspace(0., 1., 7)[1:]:
            path.append(solve(pivot + u * (release - pivot), 1., path[-1], yaw_deg))
    # Ascend vertically until clear of the cap, then undo the turn
    # before the open fingers reach the elevated lid.
    withdrawal = [path[-1]] if turn_height is None else list(reversed(path[turn_start:]))
    at = model.flange(withdrawal[-1])
    for u in np.linspace(0., 1., EXIT_SEGMENTS + 1)[1:]:
        withdrawal.append(model.solve(at[:3, 3] + slot_rotation[:, 2] * u * .022, at[:3, :3], withdrawal[-1]))
    withdrawal.append(row["pregrasp_joints"])
    return dict(row, return_path=np.asarray(path).tolist(), withdrawal=np.asarray(withdrawal).tolist(),
                measured_held_in_flange=relative.tolist(), measured_held_at_commanded_flange=held.tolist(),
                measured_return={"hover_base_mm": sample["tube_base_in_slot_mm"],
                                     "observed_axis": sample["tube_axis_in_slot"], "target_xy_mm": (1000 * goal_xy).tolist(),
                                     "correction_deg": float(np.rad2deg(upright.magnitude())), "alignment_end": alignment_end,
                                     "release_over_floor_mm": 2.})


def tapered_projection(sample, bounds, depth, profile):
    """Bound a vertical slide with the measured axis fixed through seating.

    At full depth every swept station of the real profile is included. The
    narrow end is part of the test even when it is already inside the guide.
    """
    from m2_slot_faces import immersed_margin

    xy = np.multiply(sample["tube_base_in_slot_mm"][:2], .001)
    axis = np.asarray(sample["tube_axis_in_slot"])
    return immersed_margin(np.r_[xy, -depth], axis, depth, bounds, profile)


def projected_margin(sample, bounds, depth, radius):
    """Worst lateral margin for the held shaft projected through the full guide depth."""
    base = .001 * np.asarray(sample["tube_base_in_slot_mm"])[:2]
    axis = np.asarray(sample["tube_axis_in_slot"])
    if axis[2] <= 0:
        return -np.inf
    slope = axis[:2] / axis[2]
    ends = np.stack((base, base + depth * slope))
    extent = radius * np.sqrt(1 + slope * slope)
    lo, hi = bounds
    return min((ends - extent - lo).min(), (hi - ends - extent).min())


def relieve_rim(sample):
    """Return a planar arm correction in millimetres from the observed loaded rim.

    Remove the component of foot-to-mouth lean pressing into the loaded
    wall. A vertical vial or one leaning away needs no translation.
    """
    force = np.zeros(2)
    for contact in sample["wall"]:
        force += contact["force_N"][:2]
    if not force.any():
        return force
    inward = force / np.linalg.norm(force)
    axis = np.asarray(sample["tube_axis_in_slot"])
    span = -sample["tube_base_in_slot_mm"][2] * axis[:2] / axis[2]
    return inward * max(0.0, -span @ inward)


def level_feed(model, path, entry, held, rack_rotation, depth_mm, ramp_commands, *,
               pivot_mm=None, center_transverse=False):
    """Right the measured axis, optionally centering across the finger travel."""
    from m2_jaw import smooth_fraction

    axis = np.asarray(entry["tube_axis_in_slot"])
    turn = Rotation.align_vectors(rack_rotation[:, 2][None], (rack_rotation @ axis)[None])[0]
    z = entry["tube_base_in_slot_mm"][2]
    # As the foot becomes horizontal its lowest point rises to the center.
    compensation = (depth_mm + z) * .001 - entry["gap_um"] * 1e-6
    height = -0.5 * z if pivot_mm is None else pivot_mm
    pivot = held[:3, 3] + held[:3, 2] * (height * .001)
    if center_transverse:
        ring = np.asarray(entry["tube_base_in_slot_mm"][:2]) + height * axis[:2]
        closing = (rack_rotation.T @ model.flange(path[0])[:3, 0])[:2]
        closing /= np.linalg.norm(closing)
        correction = rack_rotation[:, :2] @ (closing * (ring @ closing) - ring) * .001
    result = []
    for k, q in enumerate(path, 1):
        flange = model.flange(q)
        fraction = smooth_fraction(min(1., k / ramp_commands))
        rot = Rotation.from_rotvec(turn.as_rotvec() * fraction).as_matrix() @ flange[:3, :3]
        shift = (flange[:3, :3] - rot) @ pivot
        # The fixed point in Z is the bottom, not the flange. Include the
        # vertical travel of the full wrist-to-foot lever under rotation.
        up = rack_rotation[:, 2]
        base_shift = (flange[:3, :3] - rot) @ held[:3, 3]
        shift += up * ((base_shift - shift) @ up - compensation * fraction)
        if center_transverse:
            shift += fraction * correction
        result.append(model.solve(flange[:3, 3] + shift, rot, q))
    return np.array(result)
