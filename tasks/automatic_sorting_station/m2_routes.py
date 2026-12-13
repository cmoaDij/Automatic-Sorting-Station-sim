"""Collision and continuity screening of a held tube at the M1 scanner and both racks."""

import csv
import json

import numpy as np
from m2_layout import PROJECT, ROOT, SLOTS, positions, vision_geometry
from scipy.spatial.transform import Rotation, Slerp


def run(args):
    from motion import CollisionScene, MotionError, pose
    from piper_eaik import AnalyticPiper
    from pxr import Usd
    from v4_sequence import OBSERVATION_1, OBSERVATION_2, SCANNER_JOINTS

    stage = Usd.Stage.Open(str(args.scene.resolve()))
    model = AnalyticPiper(stage)
    cells = positions(stage)
    probe = "/World/Tubes/Rack_A_R01_C01"

    from m2_pick import dense_scene

    supplied = getattr(args, "grip_routes", None)
    registered = (
        {(row["rack"], row["slot"]): row for row in json.loads(supplied.read_text())}
        if supplied
        else {}
    )
    collision, stock, dense = dense_scene(
        stage, model, cells, probe, full_stock=bool(registered)
    )
    seeds = {
        (row["rack"][-1], row["address"]): np.array(json.loads(row["joints_rad"]))
        for row in csv.DictReader(
            (PROJECT / "MyResults/Wrist_Results/frames.csv").open()
        )
        if row["view"] == "wrist"
    }
    scan_frame = pose(stage, ROOT + "/BarcodeScanner/ReadingView")
    scan_att = model.flange(SCANNER_JOINTS)[:3, :3]
    opening = model.opening(0.007)
    rack_geometry = vision_geometry(stage)["rack"]
    base_rot = Rotation.from_euler("x", 180, degrees=True).as_matrix()

    def check(q, previous, gap, **kw):
        if np.max(np.abs(q - previous)) > 0.35:
            raise MotionError("joint jump")
        tip = model.flange(q)[:3, 3]
        if np.linalg.cond(np.vstack(model.point_jacobians(q, tip))) > 30:
            raise MotionError("Jacobian condition")
        collision.require_clear(q, gap, **kw)

    def linear(q, end, R, gap, waypoints=None, **kw):
        frm = model.flange(q)
        dist = np.linalg.norm(frm[:3, 3] - end)
        angles = Slerp([0.0, 1.0], Rotation.from_matrix([frm[:3, :3], R]))
        rot = (
            Rotation.from_matrix(frm[:3, :3]).inv() * Rotation.from_matrix(R)
        ).magnitude()
        n = max(1, int(np.ceil(max(dist / 0.002, rot / 0.025))))
        for t in np.arange(1, n + 1) / n:
            new = model.solve(frm[:3, 3] * (1 - t) + end * t, angles(t).as_matrix(), q)
            check(new, q, gap, **kw)
            q = new
            if waypoints is not None:
                waypoints.append(q.tolist())
        return q

    def joint_carry(start, end, held):
        stack = [(start, end)]
        while stack:
            qa, qb = stack.pop()
            fa, fb = model.flange(qa), model.flange(qb)
            displacement = max(
                np.linalg.norm(fa[:3, 3] - fb[:3, 3]),
                np.linalg.norm((fa @ held)[:3, 3] - (fb @ held)[:3, 3]),
            )
            if displacement > 0.002 or np.max(abs(qb - qa)) > 0.025:
                mid = (qa + qb) / 2
                stack.extend(((mid, qb), (qa, mid)))
            else:
                check(qb, qa, opening, holding=held)
        return end

    def from_registered_pick(plan, held, cell):
        """Connect a full-stock checked pickup to the scanner and back with the same grasp."""
        from m2_seated_height import top

        start = np.asarray(plan["lift_joints"])
        flange = model.flange(start)
        tip = (flange @ held)[:3, 3]
        band = (held @ [0, 0, 0.0172, 1])[:3]
        rise = max(
            0.0,
            top(stage, collision.target_box + "/Shell/Surface")
            + rack_geometry["shaft_radius_m"]
            - tip[2],
        )
        departures = [(start, [start.tolist()])]
        fail = {}
        above_caps = max(0.0, cell[2] + collision.cap_over_cell_m + 0.002 - tip[2])
        for dz in (above_caps, rise, rise + rack_geometry["pitch_m"]):
            try:
                waypoints = [start.tolist()]
                raised = linear(
                    start,
                    flange[:3, 3] + [0, 0, dz],
                    flange[:3, :3],
                    opening,
                    waypoints=waypoints,
                    holding=held,
                )
                departures.append((raised, waypoints))
            except MotionError as exc:
                fail["raise"] = str(exc)

        def connect(goal):
            scanner_flange = model.flange(goal)
            for base, prefix in reversed(departures):
                try:
                    joint_carry(base, goal, held)
                    return [*prefix, goal.tolist()]
                except MotionError as exc:
                    fail["direct transfer"] = str(exc)
            # The V4 scanner skill exits the rack through its observation pose.
            # Check both legs while carrying this slot's tube and dense stock.
            try:
                joint_carry(OBSERVATION_1, goal, held)
            except MotionError as exc:
                fail["observation to scanner"] = str(exc)
            else:
                for base, prefix in reversed(departures):
                    try:
                        joint_carry(base, OBSERVATION_1, held)
                    except MotionError as exc:
                        fail["lift to observation"] = str(exc)
                        continue
                    return [*prefix, OBSERVATION_1.tolist(), goal.tolist()]
            # A joint-space shortcut can lower the vial into the next row. Move
            # at constant flange height with the vial upright before turning.
            for base, prefix in reversed(departures[1:]):
                current = model.flange(base)
                xy = scanner_flange[:2, 3] - current[:2, 3]
                for direction in (xy, [xy[0], 0.0], [0.0, xy[1]]):
                    distance = np.linalg.norm(direction)
                    if distance < rack_geometry["pitch_m"]:
                        continue
                    for travel in (
                        min(distance, 6 * rack_geometry["pitch_m"]),
                        distance,
                    ):
                        path = prefix.copy()
                        pos = (
                            current[:3, 3]
                            + np.r_[np.asarray(direction) * travel / distance, 0]
                        )
                        try:
                            mid = linear(
                                base,
                                pos,
                                current[:3, :3],
                                opening,
                                waypoints=path,
                                holding=held,
                            )
                            joint_carry(mid, goal, held)
                        except MotionError as exc:
                            fail["horizontal transfer"] = str(exc)
                            continue
                        return [*path, goal.tolist()]
            return None

        def tilted_departures():
            # A straight-up wrist pose can run out of joint travel before
            # clearing nearby caps. Pitch the wrist about the rising tube tip.
            for axis in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]):
                for degrees in (12.0, -12.0, 24.0, -24.0):
                    path = [start.tolist()]
                    q = start
                    n = max(
                        1, int(np.ceil(rise / 0.002)), int(np.ceil(abs(degrees) / 2.0))
                    )
                    for fraction in np.linspace(0, 1, n + 1)[1:]:
                        turn = Rotation.from_rotvec(
                            fraction * np.deg2rad(degrees) * np.asarray(axis)
                        ).as_matrix()
                        attitude = turn @ flange[:3, :3]
                        pos = tip + [0, 0, fraction * rise] - attitude @ held[:3, 3]
                        try:
                            new = model.solve(pos, attitude, q)
                            joint_carry(q, new, held)
                        except MotionError as exc:
                            fail["tilted departure"] = str(exc)
                            break
                        q = new
                        path.append(q.tolist())
                    else:
                        yield q, path

        def edge_departures(goal):
            # First clear the cap tops, then gain wrist travel by moving toward
            # the scanner while the vial remains over the rack. Only turn up
            # and cross the shell once the bottom is above its upper face.
            toward = (model.flange(goal)[:2, 3] - flange[:2, 3])
            toward /= np.linalg.norm(toward)
            tangent = np.r_[-toward[1], toward[0], 0.0]
            for sideways in (toward, -toward):
                for degrees in (-12., 12., -24., 24.):
                    steps = [(np.r_[0.,0.,above_caps], degrees / 2),
                             (np.r_[sideways * rack_geometry["pitch_m"], above_caps], degrees),
                             (np.r_[sideways * rack_geometry["pitch_m"], rise], degrees)]
                    path, q = [start.tolist()], start
                    last, last_angle = np.zeros(3), 0.
                    try:
                        for end, angle in steps:
                            count = max(1, int(np.ceil(np.linalg.norm(end-last)/.002)),
                                        int(np.ceil(abs(angle-last_angle)/2)))
                            for t in np.linspace(0,1,count+1)[1:]:
                                turn = Rotation.from_rotvec(np.deg2rad(last_angle+t*(angle-last_angle))*tangent).as_matrix()
                                att = turn @ flange[:3,:3]
                                xyz = tip + last+t*(end-last) - att @ held[:3,3]
                                new = model.solve(xyz,att,q)
                                joint_carry(q,new,held)
                                path.append(new.tolist())
                                q = new
                            last, last_angle = end, angle
                    except MotionError as exc:
                        fail["staged departure"] = str(exc)
                        continue
                    yield q, path

        tilted = False

        for distance, height in (
            (0.106, 0.012),
            (0.125, 0.012),
            (0.106, 0.020),
            (0.125, 0.020),
        ):
            aim = scan_frame @ [0, height, -distance, 1]
            try:
                scanner = model.solutions(
                    aim[:3] - scan_att @ band, scan_att, SCANNER_JOINTS
                )
            except MotionError as exc:
                fail["scanner pose"] = str(exc)
                continue
            for goal in scanner:
                try:
                    check(goal, goal, opening, holding=held)
                    path = connect(goal)
                    if path is None and not tilted:
                        departures.extend(tilted_departures())
                        departures.extend(edge_departures(goal))
                        tilted = True
                        path = connect(goal)
                    if path is None:
                        continue
                    # The sweep and return traverse one interval of the same joint.
                    low, high = goal.copy(), goal.copy()
                    low[5], high[5] = min(-2.7, goal[5]), max(2.7, goal[5])
                    check(low, low, opening, holding=held)
                    joint_carry(low, high, held)
                    return True, {
                        "lift_to_scanner_waypoints": path,
                        "scanner_joints": goal.tolist(),
                        "scanner_wrist_sweep_rad": [-2.7, 2.7, float(goal[5])],
                        "band_in_scanner_m": [0, height, -distance],
                        "reverse_to_slot": True,
                    }
                except MotionError as exc:
                    fail["scanner sweep"] = str(exc)
        return False, fail

    def registered_route(plan, cell):
        from m2_place_refit import refit
        from m2_verify_pick import replay

        # Replay on the requested installation even when the supplied seed came
        # from a different fixture. This is an ideal rigid-grasp planning check.
        result = replay(model, collision, cell, plan)
        row = {
            "pick_levels": 0,
            "place_levels": 0,
            "pick_scanner_path": False,
            "place_scanner_path": False,
            "pick_failure": result.get("reason", ""),
            "place_failure": "No verified pickup",
            "pickup_replay": result,
        }
        if not result["passed"]:
            return row
        tube = np.eye(4)
        tube[:3, 3] = cell - [0, 0, collision.seated_depth_m]
        held = np.linalg.solve(model.flange(plan["grasp_joints"]), tube)
        lifted = model.flange(plan["lift_joints"]) @ held
        apex = {
            "q_rad": plan["lift_joints"],
            "tube_world_xyz_m": lifted[:3, 3],
            "tube_world_quat_wxyz": Rotation.from_matrix(lifted[:3, :3]).as_quat(
                scalar_first=True
            ),
            "box_world_quat_wxyz": [1, 0, 0, 0],
            "slot_world_xyz_m": cell,
        }
        row["pick_levels"] = 3
        for height in (0.002, 0.0061, 0.0122, 0.0183):
            try:
                refit(model, collision, cell, plan, apex, height)
            except MotionError as exc:
                row["place_failure"] = str(exc)
                continue
            row.update(
                place_levels=3, place_failure="", release_above_floor_mm=height * 1000
            )
            break
        passed, detail = from_registered_pick(plan, held, cell)
        row["registered_transfer"] = detail
        row["pick_scanner_path"] = passed
        row["place_scanner_path"] = passed and row["place_levels"] == 3
        if passed:
            row["pick_levels"] = 4
            if row["place_scanner_path"]:
                row["place_levels"] = 4
        else:
            row["pick_failure"] = detail.get("transfer") or next(
                iter(detail.values()), "No scanner path"
            )
            if row["place_levels"] == 3:
                row["place_failure"] = row["pick_failure"]
        return row

    shard, shards = getattr(args, "shard", 0), getattr(args, "shards", 1)
    if not 0 <= shard < shards:
        raise ValueError("Route shard index must be in [0, shards)")
    outcome = []
    for i, (rack, r, c, slot) in enumerate(SLOTS):
        if i % shards != shard:
            continue
        if getattr(args, "contact_slot", None) and slot != args.contact_slot:
            continue
        if getattr(args, "contact_rack", None) and rack != args.contact_rack:
            continue
        dense(i)
        collision.target_box = ROOT + "/Box_" + rack
        seed = seeds[rack, slot]
        initial = model.flange(seed)[:3, :3]
        # Upright tube with the recorded fingertip-to-bottom lever. Rotating the
        # jaws about world Z changes the approach without tilting a seated tube.
        yaw = np.arctan2(initial[1, 0], initial[0, 0])
        verdict = {"rack": rack, "slot": slot}
        if registered:
            verdict.update(registered_route(registered[rack, slot], cells[i]))
            outcome.append(verdict)
            (args.output / "routes.json").write_text(json.dumps(outcome, indent=2))
            continue
        reasons = {}
        for mode in ("pick", "place"):
            furthest = 0
            last = ""
            complete = False
            for angle in (0, 45, -45, 90, -90, 135, -135, 180):
                R = (
                    Rotation.from_rotvec([0, 0, yaw + np.deg2rad(angle)]).as_matrix()
                    @ base_rot
                )
                bottom = model.grasp_in_flange + R.T @ np.array([0, 0, -0.039583])
                held = np.eye(4)
                held[:3, :3] = R.T
                held[:3, 3] = bottom
                stage_id = 0
                try:
                    skill = mode == "pick"
                    lever = model.grasp_in_flange if skill else bottom
                    near = cells[i] + [0, 0, 0.0386 if skill else 0.01426] - R @ lever
                    q = model.solve(near, R, seed)
                    check(
                        q,
                        q,
                        model.opening(0.030) if skill else opening,
                        holding=None if skill else held,
                    )
                    stage_id = 1
                    end = near + [0, 0, -0.024 if skill else -0.03901]
                    # The nominal shell may enter the designated opening. Keep all adjacent tubes,
                    # the target floor and dividers active. Confirm tight contact separately in CCD.
                    q2 = linear(
                        q,
                        end,
                        R,
                        model.opening(0.030) if skill else opening,
                        holding=None if skill else held,
                        fingers_touch=skill,
                    )
                    stage_id = 2
                    if skill and "grasp_joints" not in verdict:
                        verdict.update(
                            pregrasp_joints=q.tolist(),
                            grasp_joints=q2.tolist(),
                            grasp_orientation=R.tolist(),
                        )
                    raised = end + [0, 0, 0.036]
                    lift = linear(
                        q2,
                        raised,
                        R,
                        opening if skill else model.opening(0.030),
                        holding=held if skill else None,
                        fingers_touch=True,
                    )
                    stage_id = 3
                    if skill:
                        verdict.update(
                            pregrasp_joints=q.tolist(),
                            grasp_joints=q2.tolist(),
                            lift_joints=lift.tolist(),
                            grasp_orientation=R.tolist(),
                        )
                    # Traverse the scanner leg with the same rigid grasp. Reverse the collision-
                    # checked path for placing. For place the tube is carried to the near pose.
                    carry = lift if skill else q
                    band = bottom + 0.0172 * held[:3, 2]
                    scan = (
                        scan_frame[:3, :3] @ np.array([0.0, 0.012, -0.106])
                        + scan_frame[:3, 3]
                        - scan_att @ band
                    )
                    # A 36 mm lift clears the mouth but leaves the foot below adjacent caps.
                    # Continue upright until the lowest carried point is above the tallest cap.
                    upright = model.flange(carry)[:3, 3].copy()
                    bottom_world = (model.flange(carry) @ held)[:3, 3]
                    upright[2] += max(0.0, cells[i, 2] + 0.023 - bottom_world[2])
                    top = linear(carry, upright, R, opening, holding=held)
                    try:
                        scanq = linear(top, scan, scan_att, opening, holding=held)
                    except MotionError:
                        scanq = model.solve(scan, scan_att, SCANNER_JOINTS)
                        try:
                            joint_carry(top, scanq, held)
                        except MotionError:
                            # Clear the near side of the tray before turning the carried tube.
                            # The second exit approaches the scanner on the side of the tray.
                            for displacement in ([0.0, -0.085, 0.0], [0.085, 0.0, 0.0]):
                                try:
                                    exit_q = linear(
                                        top,
                                        upright + displacement,
                                        R,
                                        opening,
                                        holding=held,
                                    )
                                    joint_carry(exit_q, scanq, held)
                                    break
                                except MotionError:
                                    continue
                            else:
                                raise
                    # The slot route includes the continuous working scan rotation.
                    for limit in (-2.7, 2.7):
                        prev = scanq.copy()
                        for value in np.linspace(
                            prev[5],
                            limit,
                            1 + int(np.ceil(abs(prev[5] - limit) / 0.025)),
                        ):
                            new = prev.copy()
                            new[5] = value
                            check(new, prev, opening, holding=held)
                            prev = new
                        scanq = prev
                    complete = True
                    furthest = 4
                    last = ""
                    break
                except MotionError as error:
                    if stage_id >= furthest:
                        furthest, last = stage_id, str(error)
                    key = str(error).split(" between ")[0].split(" at ")[0]
                    reasons[key] = reasons.get(key, 0) + 1
            verdict[mode + "_levels"] = furthest
            verdict[mode + "_scanner_path"] = complete
            verdict[mode + "_failure"] = last
        verdict["attempt_reasons"] = reasons
        outcome.append(verdict)
        if (i + 1) % 10 == 0:
            (args.output / "routes.json").write_text(
                json.dumps(outcome, indent=2) + "\n"
            )
            print(i + 1, flush=True)
    (args.output / "routes.json").write_text(json.dumps(outcome, indent=2) + "\n")
    if shard:
        return
    # Preflight the opposite gripper's open-jaw approach to the visible box rim, with
    # the primary in its authored parking pose. This is a reach test, not a load lift.
    other = AnalyticPiper(stage, ROOT + "/RobotOpposite")
    guard = CollisionScene(stage, other, probe, ROOT + "/Box_A/SlotFloor")
    guard.update_tubes(stock)
    from box_grip_plan import (
        arm_home,
        define_attitude,
        finger_points_in_flange,
        leading_pad,
    )

    home = arm_home(stage, other.root)
    pads = finger_points_in_flange(stage, other, home, 0.042)
    exchange = {}
    for k in "AB":
        center = cells[(0 if k == "A" else 100) : (100 if k == "A" else 200)].mean(0)
        passed = False
        errors = []
        for offset in (
            [0, 0.068, 0.020],
            [0, -0.068, 0.020],
            [0.068, 0, 0.020],
            [-0.068, 0, 0.020],
        ):
            for a in (0, 45, 90, 135, 180, 225, 270, 315):
                R = Rotation.from_euler("z", a, degrees=True).as_matrix() @ base_rot
                try:
                    contact = center + offset - R @ other.grasp_in_flange
                    q = other.solve(contact + [0, 0, 0.032], R, OBSERVATION_2)
                    for rise in np.linspace(0.032, 0, 17):
                        q2 = other.solve(contact + [0, 0, rise], R, q)
                        if (
                            np.max(np.abs(q2 - q)) > 0.35
                            or np.linalg.cond(
                                np.vstack(
                                    other.point_jacobians(q2, other.flange(q2)[:3, 3])
                                )
                            )
                            > 30
                        ):
                            raise MotionError("continuity")
                        guard.require_clear(q2, other.opening(0.030))
                        q = q2
                    passed = True
                    break
                except MotionError as e:
                    errors.append(str(e))
            if passed:
                break
        side_pass = False
        for sign in (-1.0, 1.0):
            inward = np.array([0.0, sign, 0.0])
            for pitch in (-16.0, -24.0, -32.0, -40.0, -48.0, -56.0, 0.0, -65.0):
                R = define_attitude(sign, pitch, 0.0)
                pad = leading_pad(pads, R, inward)
                for shift in (-0.035, 0.0, 0.035):
                    dest = center + [shift, -sign * 0.065, -0.020] - R @ pad
                    try:
                        q = other.solve(dest - 0.025 * inward, R, home)
                        for d in np.linspace(0.025, 0.001, 13):
                            next_q = other.solve(dest - d * inward, R, q)
                            if (
                                np.max(abs(next_q - q)) > 0.35
                                or np.linalg.cond(
                                    np.vstack(
                                        other.point_jacobians(
                                            next_q, other.flange(next_q)[:3, 3]
                                        )
                                    )
                                )
                                > 30
                            ):
                                raise MotionError("continuity")
                            guard.require_clear(next_q, 0.042)
                            q = next_q
                        side_pass = True
                        break
                    except MotionError as e:
                        errors.append(str(e))
                if side_pass:
                    break
            if side_pass:
                break
        exchange[k] = {
            "opposite_final_approach": passed or side_pass,
            "vertical_rim_approach": passed,
            "side_rim_approach": side_pass,
            "full_exchange_tested": False,
            "last_failure": errors[-1] if not (passed or side_pass) else None,
        }
    (args.output / "exchange.json").write_text(json.dumps(exchange, indent=2) + "\n")


if __name__ == "__main__":
    from m2_run import execute

    execute(run)
