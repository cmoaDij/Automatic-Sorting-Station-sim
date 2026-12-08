"""Exercise address-bound close fitting and physical wrist reobservation from a registered overview."""

import csv
import json

import cv2
import numpy as np
from m2_layout import PROJECT, ROOT, SLOTS, overview_catalog, positions, vision_geometry
from m2_target_check import bounded_close_hint
from perception.active_target import (
    ViewBlocked,
    acquire_target,
    fit_target,
)
from perception.center_marker import register_center
from perception.vision import WristVision, slot_center


def run(args):
    from m1_env import SortingStation
    from motion import CollisionScene, Planner, pose
    from station_geometry import MotionError

    env = SortingStation(args.scene)
    records = []
    try:
        env.reset()
        arm = env.arms["primary"]
        axes = env.axes["primary"]
        model = env.models["primary"]
        vision = WristVision(vision_geometry(env.stage))

        def capture():
            bgr, z = env.camera.capture_rgbd(3)
            return (
                cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_AREA),
                cv2.resize(z, (640, 480), interpolation=cv2.INTER_NEAREST),
                model.flange(arm.get_joint_positions(joint_indices=axes)[0]),
            )

        def snapshot(q):
            arm.set_joint_positions(q[None], joint_indices=axes)
            arm.set_joint_position_targets(q[None], joint_indices=axes)
            arm.set_joint_velocities(np.zeros((1, 6)), joint_indices=axes)
            env.world.step(render=False)
            for _ in range(4):
                env.world.render()

        passed = [
            r
            for r in overview_catalog(args.scene, args.overview_catalog)
            if r["passed"] and r["light"] == "reference"
        ]
        if not passed:
            raise ValueError("No certified overview for this fixture")
        snapshot(np.array(passed[0]["q"]))
        bgr, _, flange = capture()
        rack, rms = register_center(vision, bgr, flange)
        if rms > 1:
            raise MotionError("Current overview failed marker registration")
        with (PROJECT / "MyResults/Wrist_Results/frames.csv").open() as f:
            samples = [r for r in csv.DictReader(f) if r["view"] == "wrist"]
        collision = CollisionScene(env.stage, model, "/World/Tubes/Rack_A_R01_C01", "")
        planner = Planner(model, collision)

        def move(point):
            q = arm.get_joint_positions(joint_indices=axes)[0]
            gap = float(arm.get_joint_positions(joint_indices=env.jaw["primary"])[0, 0])
            poses, rotations = env.tubes.get_world_poses()
            from scipy.spatial.transform import Rotation

            tf = np.tile(np.eye(4), (len(poses), 1, 1))
            tf[:, :3, 3] = poses
            tf[:, :3, :3] = Rotation.from_quat(rotations[:, [1, 2, 3, 0]]).as_matrix()
            collision.update_tubes(dict(zip(env.tubes.prim_paths, tf, strict=True)))
            try:
                nodes = planner.cartesian(q, point, model.flange(q)[:3, :3], gap)
            except MotionError as exc:
                raise ViewBlocked(str(exc)) from exc
            for next_q in nodes[1:]:
                arm.set_joint_position_targets(next_q[None], joint_indices=axes)
                for _ in range(env.hz // 30):
                    env.world.step(render=False)
            # Allow the controller to reach its surveyed view before taking a frame.
            arm.set_joint_position_targets(nodes[-1, None], joint_indices=axes)
            for _ in range(env.hz // 5):
                env.world.step(render=False)

        for r in samples:
            if args.occluded_start and (r["address"] != "F5" or r["skill"] != "place"):
                continue
            if r["address"] not in ("A1", "D8", "F5", "K10"):
                continue
            placing = r["skill"] == "place"
            occupied = r["originally_occupied"] == "True"
            if occupied == placing:
                continue
            snapshot(np.array(json.loads(r["joints_rad"])))
            loc = slot_center(vision.rack, r["rack"], r["address"])
            if not placing:
                loc[2] += vision.rack["tube_top_m"]
            anchor = rack[:3, :3] @ loc + rack[:3, 3]
            if args.occluded_start:
                q0 = np.array(json.loads(r["joints_rad"]))
                start = model.flange(q0)
                attempts = []
                for x, y in (
                    (0, -24),
                    (0, 24),
                    (8, -24),
                    (-8, -24),
                    (8, 24),
                    (-8, 24),
                    (20, -16),
                    (-20, -16),
                    (20, 16),
                    (-20, 16),
                    (0, -32),
                    (0, 32),
                    (12, -32),
                    (-12, -32),
                    (12, 32),
                    (-12, 32),
                ):
                    try:
                        q = model.solve(
                            start[:3, 3] + [x * 0.001, y * 0.001, 0], start[:3, :3], q0
                        )
                        collision.require_clear(q, model.opening(0.030))
                    except MotionError:
                        continue
                    snapshot(q)
                    im, z, f = capture()
                    uv = np.rint(vision.project(anchor[None], f)[0]).astype(int)
                    if np.any(uv < 1) or np.any(uv >= [639, 479]):
                        continue
                    camera = f @ vision.flange_from_camera
                    ahead = float(
                        ((anchor - camera[:3, 3]) @ camera[:3, :3])[2] - z[uv[1], uv[0]]
                    )
                    try:
                        fit_target(
                            vision, im, z, f, anchor, anchor, rack[:3, :2], placing
                        )
                        fitted = True
                    except MotionError:
                        fitted = False
                    attempts.append(
                        {
                            "x_mm": x,
                            "y_mm": y,
                            "foreground_ahead_mm": ahead * 1000,
                            "fitted": fitted,
                        }
                    )
                    if not fitted and ahead > 0.002:
                        break
                else:
                    raise MotionError(
                        f"No optically occluded starting pose in {attempts}"
                    )
                (args.output / "initial_candidates.json").write_text(
                    json.dumps(attempts, indent=2) + "\n"
                )
            idx = next(
                i
                for i, (key, _, _, slot) in enumerate(SLOTS)
                if key == r["rack"][-1] and slot == r["address"]
            )
            baxes = pose(env.stage, ROOT + "/Box_" + r["rack"][-1])[:3, :2]
            center = positions(env.stage)[idx].copy()
            if not placing:
                center[2] += vision.rack["tube_top_m"]
            hint, bias, valid = bounded_close_hint(
                vision,
                capture()[2],
                center,
                baxes,
                anchor,
                rack[:3, :2],
                np.asarray(args.bias_xy_mm) / 1000,
            )
            if not valid:
                raise MotionError(
                    f"Initial projection outside the addressed opening at {r['address']}"
                )
            frames = []

            def record(frames=frames):
                im, z, f = capture()
                frames.append((im, z, f))
                return im, z, f

            result = acquire_target(
                vision, anchor, hint, rack[:3, :2], placing, record, move
            )
            row = {
                "skill": r["skill"],
                "rack": r["rack"],
                "slot": r["address"],
                "acquired": result.acquired,
                "requested_bias_mm": list(args.bias_xy_mm),
                "applied_bias_mm": (1000 * bias).tolist(),
                "registered_anchor": anchor.tolist(),
                "registered_axes": rack[:3, :2].tolist(),
                "evidence": result.evidence,
                "measured_world": result.point.tolist() if result.acquired else None,
            }
            for phase, (im, z, f) in (("initial", frames[0]), ("last", frames[-1])):
                uv = vision.project(hint[None], f)[0]
                debug = im.copy()
                stem = args.output / f"{r['skill']}_{r['address']}_{phase}"
                np.savez_compressed(
                    stem.with_suffix(".npz"), image=im, depth=z, flange=f
                )
                cv2.drawMarker(
                    debug,
                    tuple(np.rint(uv).astype(int)),
                    (20, 155, 255),
                    cv2.MARKER_CROSS,
                    14,
                    1,
                )
                if phase == "last" and result.acquired:
                    uv = vision.project(result.point[None], f)[0]
                    cv2.drawMarker(
                        debug,
                        tuple(np.rint(uv).astype(int)),
                        (80, 255, 100),
                        cv2.MARKER_DIAMOND,
                        12,
                        1,
                    )
                cv2.imwrite(
                    str(
                        args.output
                        / (r["skill"] + "_" + r["address"] + "_" + phase + ".png")
                    ),
                    debug,
                )
            records.append(row)
            (args.output / "fits.json").write_text(json.dumps(records, indent=2) + "\n")
            print(r["skill"], r["address"], result.acquired, len(frames), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    from m2_run import execute

    execute(run)
