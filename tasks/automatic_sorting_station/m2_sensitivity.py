"""One-factor image and hand-eye probes plus observed D435/telemetry sampling times."""

import csv
import json

import cv2
import numpy as np
from m2_layout import INSTALLATIONS, PROJECT, SLOTS, positions, vision_geometry
from perception.center_marker import register_center
from perception.vision import MotionError, WristVision
from scipy.spatial.transform import Rotation


def stats(values):
    values = np.asarray(values)
    return {
        "n": int(values.size),
        "minimum": float(values.min()),
        "median": float(np.median(values)),
        "maximum": float(values.max()),
    }


def timing():
    images = {}
    feedback_ages = []
    frame_rates = []
    groups = sorted((PROJECT / "insertion_training").rglob("training/samples.jsonl"))
    attempts = 0
    for path in groups:
        group = {}
        for line in path.read_text().splitlines():
            attempts += 1
            row = json.loads(line)
            for phase in row["input"].values():
                if (
                    not isinstance(phase, dict)
                    or not phase.get("valid")
                    or "image" not in phase
                ):
                    continue
                im = phase["image"]
                group[im["source_frame_number"]] = im["source_timestamp_ms"]
                images[path.parent, im["source_frame_number"]] = [
                    im["age_s"] * 1000,
                    im["telemetry_delta_s"] * 1000,
                ]
        samples = sorted(group.items())
        if len(samples) > 1:
            frame_rates.append(
                (samples[-1][0] - samples[0][0])
                * 1000
                / (samples[-1][1] - samples[0][1])
            )
        for feedback in sorted(path.parent.glob("observations/*/contact_feedback.csv")):
            with feedback.open() as stream:
                for row in csv.DictReader(stream):
                    if row["joint1_new_feedback"] == "1":
                        feedback_ages.append(
                            1000
                            * (
                                float(row["host_unix_s"])
                                - float(row["joint1_source_unix_s"])
                            )
                        )
    ages, delta = np.asarray(list(images.values())).T
    approach = json.loads(
        (PROJECT / "MyResults/M1_visual/review/motion.json").read_text()
    )
    xyz = np.vstack((approach["initial_flange_m"], approach["measured_flange_m"]))
    speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / approach["tick_s"]
    return {
        "recorded_image_age_and_pair_delta_ms": np.column_stack((ages, delta)).tolist(),
        "approach_displacement_at_measured_pairing_delays_mm": stats(
            (speed[:, None] * abs(delta)).ravel()
        ),
        "groups": len(groups),
        "attempts": attempts,
        "unique_rgb_age_ms": stats(ages),
        "signed_image_telemetry_pairing_ms": stats(delta),
        "fresh_joint1_source_age_ms": stats(feedback_ages),
        "observed_camera_hz_by_group": frame_rates,
        "command_round_trip_ms": None,
    }


def perturb(image, name, value):
    if name == "exposure_ev":
        line = image.astype(np.float32) / 255
        line = (
            np.where(line <= 0.04045, line / 12.92, ((line + 0.055) / 1.055) ** 2.4)
            * 2**value
        )
        srgb = np.where(
            line <= 0.0031308, line * 12.92, 1.055 * line ** (1 / 2.4) - 0.055
        )
        return (255 * srgb.clip(0, 1)).round().astype(np.uint8)
    if name == "noise_sd_dn":
        # Common random numbers keep exposure and the noise realization fixed across strengths.
        return (
            (image + np.random.default_rng(43).normal(0, 1, image.shape) * value)
            .round()
            .clip(0, 255)
            .astype(np.uint8)
        )
    kernel = np.ones((1, int(value)), dtype=np.float32) / value
    return cv2.filter2D(image, -1, kernel if name == "blur_x_px" else kernel.T)


def measure(dev, output, scene, *, registered_overviews=None, close_views=None):
    from pxr import Usd

    stage = Usd.Stage.Open(str(scene.resolve()))
    geometry = vision_geometry(stage)
    from motion import Piper

    model = Piper(stage)
    samples = []
    dimensions = {
        "exposure_ev": [-1.0, -0.5, 0.0, 0.5, 1.0],
        "noise_sd_dn": [0.0, 1.0, 2.0, 4.0, 8.0],
        "blur_x_px": [1, 3, 5, 9],
        "blur_y_px": [1, 3, 5, 9],
    }
    for name in INSTALLATIONS:
        if registered_overviews is None:
            path = dev / ("wide_" + name)
            row = next(
                r
                for r in json.loads((path / "survey.json").read_text())
                if r["pose"] == "recentered_pair"
                and r["sample"] == 2
                and r["light"] == "reference"
            )
            flange, photo = np.array(row["flange"]), path / row["image"]
        else:
            path = registered_overviews[name]
            row = next(
                r
                for r in json.loads(path.read_text())
                if r["light"] == "reference"
                and r["passed"]
                and r["visible_slots"] == len(SLOTS)
            )
            flange, photo = (
                model.flange(row["measured_q"]),
                path.with_name(row["pose"] + ".png"),
            )
        image = cv2.imread(str(photo))
        if image is None:
            raise FileNotFoundError(photo)
        samples.append((name, flange, image))
    results = []
    for parameter, values in dimensions.items():
        for v in values:
            vision = WristVision(geometry)
            for layout, flange, image in samples:
                frame = perturb(image, parameter, v)
                try:
                    _, rms = register_center(vision, frame, flange)
                except MotionError:
                    rms = None
                results.append(
                    {
                        "parameter": parameter,
                        "value": v,
                        "layout": layout,
                        "pose": "center marker in surveyed reference frame",
                        "rms_px": rms,
                        "passed": rms is not None and rms <= 1.0,
                    }
                )
    # One fixed calibration error applies both at survey time and during close-up tracking.
    # Re-estimate the rack before measuring downstream shift. Reprojection RMS alone cannot
    # reveal this error because the raw image and the camera intrinsics have not changed.
    from perception.vision import slot_center

    vision = WristVision(geometry)
    _, flange, image = samples[0]
    reference, _ = register_center(vision, image, flange)
    path = (
        close_views
        if close_views is not None
        else dev / "vision_observed/reference/heatmaps.json"
    )
    rows = json.loads(path.read_text())
    modes = [
        r.get("target_mode", "pick" if r["rack"] == "A" else "place")
        for r in rows
    ]
    addresses = {(rack, slot) for rack, _, _, slot in SLOTS}
    views = {
        (r["rack"], r["slot"], mode) for r, mode in zip(rows, modes, strict=True)
    }
    paired = {(rack, slot, mode) for rack, slot in addresses for mode in ("pick", "place")}
    legacy = {(rack, slot, "pick" if rack == "A" else "place") for rack, slot in addresses}
    if len(rows) != len(views) or (views != paired and views != legacy):
        raise ValueError("Hand-eye sensitivity requires complete measured close views")
    encoder_poses = all("measured_q_rad" in row for row in rows)
    angles = np.array(
        [
            model.flange(row["measured_q_rad"] if encoder_poses else row["q_rad"])
            for row in rows
        ]
    )
    points = np.array(
        [
            slot_center(vision.rack, "Rack_" + row["rack"], row["slot"])
            + [0, 0, vision.rack["tube_top_m"] if mode == "pick" else 0.0]
            for row, mode in zip(rows, modes, strict=True)
        ]
    )

    def pixels(rack, eye):
        p = points @ rack[:3, :3].T + rack[:3, 3]
        cam = angles @ eye
        xyz = np.einsum("ni,nij->nj", p - cam[:, :3, 3], cam[:, :3, :3])
        uv = xyz @ vision.K.T
        return uv[:, :2] / uv[:, 2:]

    baseline = pixels(reference, vision.flange_from_camera)
    cells = positions(stage)
    ordered_cells = dict(
        zip(((rack, slot) for rack, _, _, slot in SLOTS), cells, strict=True)
    )
    centers = np.array([ordered_cells[row["rack"], row["slot"]] for row in rows])
    centers[:, 2] += points[:, 2]
    true_cameras = angles @ vision.flange_from_camera
    directions = np.column_stack((cells[10] - cells[0], cells[1] - cells[0]))
    directions /= np.linalg.norm(directions, axis=0)

    def address_result(uv):
        corners = np.rint(uv)[:, None, :] + np.array(
            [[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]]
        )
        rays = (
            np.concatenate((corners, np.ones((*corners.shape[:2], 1))), axis=2)
            @ np.linalg.inv(vision.K).T
        )
        rays = rays @ true_cameras[:, :3, :3].transpose(0, 2, 1)
        origin = true_cameras[:, :3, 3]
        distances = (centers[:, 2] - origin[:, 2])[:, None] / rays[:, :, 2]
        points = origin[:, None] + distances[:, :, None] * rays
        margins = vision.rack["clear_width_m"] / 2 - np.abs(
            (points - centers[:, None]) @ directions
        ).max(axis=(1, 2))
        passed = (margins > 0) & (distances.min(axis=1) > 0)
        return {
            "passes": int(passed.sum()),
            "slots": len(rows),
            "minimum_margin_mm": 1000 * float(margins.min()),
            "failed": [
                f"{r['rack']}_{r['slot']}_{mode}"
                for r, mode, ok in zip(rows, modes, passed, strict=True)
                if not ok
            ],
        }

    baseline_address = address_result(baseline)
    residuals = []
    for kind, values in (
        ("translation_mm", (-3.0, -1.0, 1.0, 3.0)),
        ("rotation_deg", (-1.0, -0.25, 0.25, 1.0)),
    ):
        for axis in range(3):
            for value in values:
                delta = np.eye(4)
                if kind == "translation_mm":
                    delta[axis, 3] = value / 1000
                else:
                    delta[:3, :3] = Rotation.from_rotvec(
                        np.eye(3)[axis] * np.deg2rad(value)
                    ).as_matrix()
                solver = WristVision(geometry)
                solver.flange_from_camera = vision.flange_from_camera @ delta
                try:
                    rack, rms = register_center(solver, image, flange)
                    projected = pixels(rack, solver.flange_from_camera)
                    shift = stats(np.linalg.norm(projected - baseline, axis=1))
                    address = address_result(projected)
                except MotionError:
                    rms, shift, address = None, None, None
                residuals.append(
                    {
                        "parameter": kind,
                        "axis": "xyz"[axis],
                        "value": value,
                        "rms_px": rms,
                        "close_view_joints": "measured"
                        if encoder_poses
                        else "commanded",
                        "target_shift_px": shift,
                        "baseline_address": baseline_address,
                        "perturbed_address": address,
                    }
                )
    for name, data in (
        ("imaging", results),
        ("hand_eye", residuals),
        ("timing", timing()),
    ):
        (output / (name + ".json")).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    from m2_run import execute

    def run(args):
        overviews = {
            name: args.development / ("overview_" + name) / "overview.json"
            for name in INSTALLATIONS
        }
        measure(
            args.development,
            args.output,
            args.scene,
            registered_overviews=overviews if all(p.is_file() for p in overviews.values()) else None,
        )

    execute(run)
