"""Read existing traces, MP4 headers and RTX matrices outside Kit. No simulator imports."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def video(data):
    frames = list(rows(data / "frames.jsonl"))
    if not frames:
        raise ValueError("No observations")
    steps = np.array([f["step"] for f in frames])
    seconds = np.array([f["simulation_s"] for f in frames])
    if (np.diff(steps) != 16).any():
        raise ValueError("Non-uniform RTX cadence")
    wrist = np.array([f["world_from_wrist"] for f in frames])
    record = {}
    for camera in frames[0]["cameras"]:
        movie = data / (camera + ".mp4")
        stream = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-count_frames",
                    "-show_entries",
                    "stream=width,height,avg_frame_rate,nb_read_frames",
                    "-of",
                    "json",
                    str(movie),
                ]
            )
        )["streams"][0]
        if int(stream["nb_read_frames"]) != len(frames) or stream["avg_frame_rate"] != "30/1":
            raise ValueError(f"Incorrect encoding for {movie}")
        p = np.array(frames[0]["cameras"][camera]["projection"])
        w, h = stream["width"], stream["height"]
        view = np.array([f["cameras"][camera]["view"] for f in frames])
        poses = np.linalg.inv(view.transpose(0, 2, 1))
        dup = [f["step"] for f in frames if f["cameras"][camera]["repeated"]]
        record[camera] = {
            "stream": stream,
            "live_fx_fy_cx_cy_px": [
                p[0, 0] * w / 2,
                p[1, 1] * h / 2,
                (1 - p[2, 0]) * w / 2,
                (1 + p[2, 1]) * h / 2,
            ],
            "repeated_pixels_at": dup,
        }
        if camera == "wrist":
            record[camera].update(
                max_fk_origin_error_um=np.linalg.norm(poses[:, :3, 3] - wrist[:, :3, 3], axis=1).max() * 1e6,
                max_fk_rotation_error_deg=(
                    Rotation.from_matrix(poses[:, :3, :3]).inv() * Rotation.from_matrix(wrist[:, :3, :3])
                )
                .magnitude()
                .max()
                * 180
                / np.pi,
            )
    return {
        "frames": len(frames),
        "start": steps[0],
        "end": steps[-1],
        "hz": (len(frames) - 1) / (seconds[-1] - seconds[0]),
        "cameras": record,
    }


def registration(data):
    runtime = read(data / "runtime.json")
    initial = np.array(runtime["expected"])
    offsets = np.array(runtime["origins"])
    startup = list(rows(data / "startup.jsonl"))
    poses = startup.copy()
    if (data / "jaw.json").exists():
        poses += read(data / "jaw.json")
    if (data / "observations.jsonl").exists():
        poses += list(rows(data / "observations.jsonl"))
    bodies = np.array([np.concatenate([r["boxes"], r["lids"], r["bases"]], axis=1) for r in poses])
    position = (bodies[..., :3] - offsets[None, :, None, :] - initial[None, None, :, :3, 3]) * 1e6
    rotation = (
        Rotation.from_quat(bodies[..., 3:].reshape(-1, 4)).as_matrix().reshape(*bodies.shape[:-1], 3, 3)
    )
    relative = initial[None, None, :, :3, :3].swapaxes(-2, -1) @ rotation
    angle = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude().reshape(bodies.shape[:-1])
    # The two joint frames define the 145 degree pose in the composed stage.
    lid_delta = (rotation[:, :, :2].swapaxes(-2, -1) @ rotation[:, :, 2:4]) @ (
        initial[2:4, :3, :3].swapaxes(-2, -1) @ initial[:2, :3, :3]
    )
    angles = 145 - np.degrees(np.arctan2(lid_delta[..., 2, 1], lid_delta[..., 1, 1]))
    loads = np.array([r["floor_N"] for r in startup[1:]])
    gaps = np.array([r["foot_um"] for r in startup])
    sliders = np.array([r["q"] for r in poses])
    return {
        "first_step": startup[0]["step"],
        "startup_frames": len(startup),
        "lanes": len(offsets),
        "step1_xyz_m": bodies[0, 0, :, :3],
        "names": ["A", "B", "A_lid", "B_lid", "working_base", "parked_base"],
        "peak_origin_delta_um": np.linalg.norm(position, axis=-1).max(axis=(0, 1)),
        "peak_rotation_delta_deg": np.degrees(angle).max(axis=(0, 1)),
        "lid_deg_min": angles.min(axis=(0, 1)),
        "lid_deg_max": angles.max(axis=(0, 1)),
        "gap_um_min_per_lane": gaps.min(axis=(0, 2)),
        "min_supported_since_step2": (loads > 0).sum(axis=2).min(axis=0),
        "settled_load_min_max_N": [loads[-1].min(), loads[-1].max()],
        "parked_width_min_max_mm": [
            1000 * f(sliders[:, :, 1, 7] - sliders[:, :, 1, 8]) for f in (np.min, np.max)
        ],
        "final_parked_joint_error_rad": (sliders[-1, :, 1, :6] - np.array(runtime["targets"])[:, 1, :6]),
        "min_opening_mm": 1000 * (sliders[:, :, 0, 7] - sliders[:, :, 0, 8]).min(axis=0),
        "final_opening_mm": 1000 * (sliders[-1, :, 0, 7] - sliders[-1, :, 0, 8]),
    }


def report(folder):
    data = folder / "data"
    output = {"run": folder.name, "registration": registration(data)}
    if (data / "frames.jsonl").exists():
        output["rtx"] = video(data)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            [report(folder) for folder in args.folders],
            indent=2,
            allow_nan=False,
            default=lambda x: x.tolist(),
        )
    )
