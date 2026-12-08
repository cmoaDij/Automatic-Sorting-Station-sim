"""Certify wide wrist views against the central tag and all 200 sightlines."""

import json

import cv2
import numpy as np
from m2_layout import LIGHTS, SLOTS, positions, vision_geometry
from perception.center_marker import register_center
from perception.vision import WristVision
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def measure_view(vision, image, depth, flange, centers, occupied, instances, labels):
    """Review the visible cap surface or the clear interior of each addressed opening."""
    from station_geometry import MotionError

    _, ids, _ = vision.markers.detectMarkers(image)
    raw = [] if ids is None else ids.ravel().tolist()
    try:
        rack, rms = register_center(vision, image, flange)
    except MotionError:
        rack = None
        rms = None
    camera = flange @ vision.flange_from_camera
    cap = vision.rack["tube_top_m"]
    targets = centers.copy()
    targets[occupied, 2] += cap
    # The center and two noncollinear interior points establish a visible surface
    # patch. For a stocked cell verify the identity of its own cap in the RTX image.
    # Empty cells require a clear line of sight through the opening plane.
    delta = vision.rack["clear_width_m"] / 6
    samples = (
        np.array([[0, 0, 0], [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0]]) * delta
    )
    points = targets[:, None, :] + samples
    optical = (points - camera[:3, 3]) @ camera[:3, :3]
    pixels = optical @ vision.K.T
    uv = pixels[:, :, :2] / pixels[:, :, 2:]
    h, w = depth.shape
    inside = ((uv >= 1) & (uv < [w - 1, h - 1])).all((1, 2)) & (
        optical[:, :, 2] > 0
    ).all(1)
    u, v = np.rint(uv).astype(int).transpose(2, 0, 1)
    z = depth[v.clip(0, h - 1), u.clip(0, w - 1)]
    sy, sx = instances.shape
    u, v = np.rint(uv * [sx / w, sy / h]).astype(int).transpose(2, 0, 1)
    ids = instances[v.clip(0, sy - 1), u.clip(0, sx - 1)]
    cap_ids = {v: int(k) for k, v in labels.items()}
    cap = np.array(
        [
            cap_ids.get(f"/World/Tubes/Rack_{r}_R{i + 1:02}_C{j + 1:02}/Cap", -1)
            for r, i, j, _ in SLOTS
        ]
    )
    clear = np.isfinite(z) & (z >= optical[:, :, 2] - optical[:, :, 2] / vision.K[0, 0])
    seen = np.where(occupied[:, None], ids == cap[:, None], clear)
    ok = inside & seen[:, 0] & (seen[:, 1] | seen[:, 4]) & (seen[:, 2] | seen[:, 3])
    markers = rms is not None and rms <= 1
    return {
        "passed": bool(ok.all() and markers),
        "marker_ids": raw,
        "center_visible": rms is not None,
        "marker_rms_px": rms,
        "world_from_rack": None if rack is None else rack.tolist(),
        "visible_slots": int(ok.sum()),
        "unresolved": [r + "_" + s for (r, _, _, s), v in zip(SLOTS, ok) if not v],
    }


def candidates(model, vision, start):
    # Use robot-base coordinates of the reference survey, independent of the hidden fixture offset.
    ref = model.flange(start) @ vision.flange_from_camera
    center = np.array([0.23, -0.052])
    for incline in (6, 9, 12, 15):
        for dx, dz in (
            (0, 0),
            (-0.012, 0.018),
            (0.012, 0.018),
            (-0.008, -0.012),
            (0.008, -0.012),
        ):
            tilt = np.deg2rad(incline)
            rotation = Rotation.from_euler("x", tilt).as_matrix() @ np.diag([1, -1, -1])
            height = ref[2, 3] + 0.045 + dz
            xyz = np.r_[center + [dx, -np.tan(tilt) * (height - 0.875)], height]

            def residual(q, xyz=xyz, rotation=rotation):
                frame = model.flange(q) @ vision.flange_from_camera
                return np.r_[
                    frame[:3, 3] - xyz,
                    0.25 * Rotation.from_matrix(rotation.T @ frame[:3, :3]).as_rotvec(),
                ]

            fit = least_squares(
                residual, start, bounds=tuple(model.limits.T), max_nfev=80
            )
            yield f"tilt{incline}_x{round(dx * 1000)}_z{round(dz * 1000)}", fit.x


def run(args):
    from m1_env import SortingStation
    from simulation.lighting import apply_light_scale
    from v4_sequence import OBSERVATION_1

    env = SortingStation(args.scene)
    vision = WristVision(vision_geometry(env.stage))
    cells = positions(env.stage)
    occupied = np.array(
        [
            bool(
                env.stage.GetPrimAtPath(
                    f"/World/Tubes/Rack_{r}_R{i + 1:02}_C{j + 1:02}"
                )
            )
            for r, i, j, _ in SLOTS
        ]
    )
    import omni.replicator.core as rep

    inst = rep.AnnotatorRegistry.get_annotator(
        "instance_id_segmentation", init_params={"colorize": False}
    )
    inst.attach([env.camera.product.path])
    records = []
    try:
        env.reset()
        arm = env.arms["primary"]
        indices = env.axes["primary"]
        model = env.models["primary"]
        for label, q in candidates(model, vision, OBSERVATION_1):
            arm.set_joint_positions(q[None], joint_indices=indices)
            arm.set_joint_position_targets(q[None], joint_indices=indices)
            arm.set_joint_velocities(np.zeros((1, 6)), joint_indices=indices)
            env.world.step(render=False)
            measured_q = arm.get_joint_positions(joint_indices=indices)[0]
            flange = model.flange(measured_q)
            for light, gain in LIGHTS.items():
                apply_light_scale(env.stage, 1, gain)
                rgbd, depth = env.camera.capture_rgbd(5)
                bgr = cv2.resize(rgbd, (640, 480), interpolation=cv2.INTER_AREA)
                depth = cv2.resize(depth, (640, 480), interpolation=cv2.INTER_NEAREST)
                segments = inst.get_data()
                row = measure_view(
                    vision,
                    bgr,
                    depth,
                    flange,
                    cells,
                    occupied,
                    segments["data"],
                    segments["info"]["idToLabels"],
                )
                row.update(
                    pose=label,
                    light=light,
                    q=q.tolist(),
                    measured_q=measured_q.tolist(),
                    world_from_camera=(flange @ vision.flange_from_camera).tolist(),
                    camera_xyz_m=(flange @ vision.flange_from_camera)[:3, 3].tolist(),
                )
                records.append(row)
                if light == "reference":
                    cv2.imwrite(str(args.output / (label + ".png")), bgr)
            print(
                label,
                [(r["visible_slots"], r["passed"]) for r in records[-3:]],
                flush=True,
            )
            (args.output / "overview.json").write_text(
                json.dumps(records, indent=2) + "\n"
            )
    finally:
        inst.detach([env.camera.product.path])
        env.close()


if __name__ == "__main__":
    from m2_run import execute

    execute(run)
