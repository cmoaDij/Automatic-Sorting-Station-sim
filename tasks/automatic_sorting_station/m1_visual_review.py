"""Render the two held-out SDGS poses and a live simulated wrist approach to F6."""

import json

import cv2
import numpy as np


def marker_track(folder):
    """Measure movement of the small, stationary plate marker in the actor's RGB frames."""
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    )
    track = {}
    for path in sorted(folder.glob("*.png")):
        corners, ids, _ = detector.detectMarkers(
            cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        )
        if ids is None:
            continue
        matches = [
            quad[0]
            for quad, tag in zip(corners, ids.flatten(), strict=True)
            if tag == 4
        ]
        if matches:
            # The larger outer plate also carries ID 4. Follow the central, smaller print.
            quad = min(matches, key=cv2.contourArea)
            track[path.stem] = quad.mean(axis=0).tolist()
    return track


def review(station_type, args):
    from m1_camera import capture
    from motion import pose
    from simulation.cameras import Camera

    env = station_type(args.scene)
    cameras = []
    try:
        obs = env.reset()
        cv2.imwrite(str(args.output / "wrist.png"), obs["wrist_rgb"][:, :, ::-1])
        if args.visual_frames:
            arm = env.models["primary"]
            q = obs["primary"]["q_rad"]
            start = arm.flange(q)
            cell = pose(env.stage, "/World/Workstation/Box_B/Slots/R06_C06")[:3, 3]
            wrist = start @ env.flange_from_camera
            # Translate the down-looking camera toward F6 and keep both fingers above the rack.
            delta = np.array([0.0, 0.0, -0.065])
            camera_position = wrist[:3, 3] + delta
            optical = wrist[:3, 2]
            aim = camera_position + optical * (
                (cell[2] - camera_position[2]) / optical[2]
            )
            delta[:2] = cell[:2] - aim[:2]
            folder = args.output / "frames"
            folder.mkdir()
            trajectory = []
            cv2.imwrite(str(folder / "000.png"), obs["wrist_rgb"][:, :, ::-1])
            gap = float(
                np.clip(
                    obs["primary"]["jaw_gap_m"],
                    arm.closed_gap,
                    arm.closed_gap + arm.limit_opening,
                )
            )
            for i in range(1, args.visual_frames + 1):
                f = i / args.visual_frames
                q = arm.solve(
                    start[:3, 3] + delta * (f * f * (3 - 2 * f)), start[:3, :3], q
                )
                obs = env.step("primary", q, gap)
                cv2.imwrite(str(folder / f"{i:03d}.png"), obs["wrist_rgb"][:, :, ::-1])
                trajectory.append(arm.flange(obs["primary"]["q_rad"])[:3, 3].tolist())
            (args.output / "motion.json").write_text(
                json.dumps(
                    {
                        "target_cell": "F6",
                        "tick_s": 1 / 30,
                        "initial_flange_m": start[:3, 3].tolist(),
                        "measured_flange_m": trajectory,
                        "plate_marker_4_center_px": marker_track(folder),
                    },
                    indent=2,
                )
                + "\n"
            )
            env.reset()
        for view in ("sdgs_229", "sdgs_238"):
            camera = Camera(
                env.world, "/World/Cameras/" + view, (1600, 1200), depth=True
            )
            cameras.append(camera)
            rgb, _ = capture(camera, env.stage, env.field, 10)
            cv2.imwrite(str(args.output / (view + ".png")), rgb[:, :, ::-1])
            print(view, flush=True)
    finally:
        # Destroying a Replicator product can invalidate live PhysX handles in Kit 5.1.
        for camera in cameras:
            camera.close()
        env.close()
