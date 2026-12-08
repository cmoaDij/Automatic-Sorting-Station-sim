"""Measure native D435 fiducial registration across reference and simulated side lighting."""

import json

import cv2
import numpy as np
from m2_layout import LIGHTS, SCENE, vision_geometry


def run(args):
    from m1_env import SortingStation
    from motion import MotionError
    from perception.vision import WristVision
    from simulation.lighting import apply_light_scale
    from v4_sequence import OBSERVATION_1, OBSERVATION_2

    env = SortingStation(args.scene)
    geometry = vision_geometry(env.stage)
    detector = WristVision(geometry)
    result = []
    try:
        env.reset()
        model = env.models["primary"]
        arm = env.arms["primary"]
        axes = env.axes["primary"]
        standard = model.flange(OBSERVATION_1)
        # A wider view gives both outer tags space inside the real 640-pixel aperture.
        # The alternate remains a reachable wrist pose using the same calibrated lens.
        candidates = [
            ("taught_pair", OBSERVATION_1, (3, 4)),
            ("taught_left", OBSERVATION_2, (4,)),
        ]
        from motion import pose
        from pxr import Usd
        from scipy.optimize import least_squares

        nominal = Usd.Stage.Open(str(SCENE))
        left, right = [
            pose(nominal, "/World/Workstation/Markers/Marker_" + n)[:3, 3]
            for n in ("04", "03")
        ]

        def fov_error(q):
            uv = detector.project(np.array([left, right]), model.flange(q))
            return np.r_[
                (uv - [[66, 220], [574, 220]]).ravel(), 8 * (q - OBSERVATION_1)
            ]

        wider = least_squares(
            fov_error, OBSERVATION_1, bounds=tuple(model.limits.T), max_nfev=150
        )
        candidates.append(("recentered_pair", wider.x, (3, 4)))
        if args.recovery_only:
            candidates = candidates[-1:]
        for rise in () if args.recovery_only else (0.09, 0.15):
            try:
                q = model.solve(
                    standard[:3, 3] + [0, 0, rise], standard[:3, :3], OBSERVATION_1
                )
            except MotionError:
                continue
            candidates.append((f"wide_{round(rise * 1000)}mm", q, (3, 4)))
        for label, q, ids in candidates:
            arm.set_joint_positions(q[None], joint_indices=axes)
            arm.set_joint_velocities(np.zeros((1, 6)), joint_indices=axes)
            arm.set_joint_position_targets(q[None], joint_indices=axes)
            for _ in range(env.hz // 10):
                env.world.step(render=False)
            for sample in range(3):
                if sample:
                    for _ in range(round(0.30 * env.hz)):
                        env.world.step(render=False)
                for light, gain in LIGHTS.items():
                    apply_light_scale(env.stage, 1.0, gain)
                    ob = env.observe()
                    bgr = ob["wrist_rgb"][:, :, ::-1].copy()
                    flange = model.flange(ob["primary"]["q_rad"])
                    row = {
                        "pose": label,
                        "required_ids": ids,
                        "light": light,
                        "sample": sample,
                        "time_from_first_s": sample * 0.30,
                        "flange": flange.tolist(),
                        "q": ob["primary"]["q_rad"].tolist(),
                    }
                    _, tags = detector.outer_markers(bgr, flange)
                    row["outer_ids"] = [] if tags is None else tags.ravel().tolist()
                    try:
                        rack, rms = detector.acquire_rack(bgr, flange, marker_ids=ids)
                        row.update(rack=rack.tolist(), rms_px=rms, passed=rms <= 1.0)
                    except MotionError as e:
                        row.update(reason=str(e), passed=False)
                    if sample == 2:
                        file = label + "_" + light + ".png"
                        cv2.imwrite(str(args.output / file), bgr)
                        row["image"] = file
                    result.append(row)
            (args.output / "survey.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )
            print(
                label,
                [(r["light"], r["passed"], r.get("rms_px")) for r in result[-3:]],
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    from m2_run import execute

    execute(run)
