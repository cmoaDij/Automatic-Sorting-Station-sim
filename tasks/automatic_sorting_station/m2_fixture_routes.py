"""Retarget the selected pickup waypoints in parallel on CUDA, then check full-stock CAD."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from m2_layout import CURRENT_SCENE, ROOT, SLOTS, current_routes, positions
from m2_observation import flange_fk
from m2_pick import dense_scene
from m2_verify_pick import replay
from piper_eaik import AnalyticPiper
from pxr import Usd


def pose_error(target, actual):
    linear = target[:, :3, 3] - actual[:, :3, 3]
    rotation = target[:, :3, :3] @ actual[:, :3, :3].transpose(1, 2)
    angular = (
        rotation[:, [2, 0, 1], [1, 2, 0]] - rotation[:, [1, 2, 0], [2, 0, 1]]
    ) / 2
    return torch.cat((linear, angular), dim=1)


def run(scene, source, output):
    output.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.Open(str(scene.resolve()))
    model = AnalyticPiper(stage)
    cells = positions(stage)
    shifts = cells - positions(Usd.Stage.Open(str(CURRENT_SCENE)))
    rows = {(r["rack"], r["slot"]): r for r in json.loads(source.read_text())}
    paths, offsets = [], []
    for i, (rack, _, _, slot) in enumerate(SLOTS):
        row = rows[rack, slot]
        for name in ("descent", "lift"):
            points = np.asarray(row[name])
            paths.append(points)
            offsets.append(np.broadcast_to(shifts[i], (len(points), 3)))
    q = torch.tensor(np.concatenate(paths), device="cuda", dtype=torch.float64)
    target = flange_fk(model, q)
    target[:, :3, 3] += torch.as_tensor(np.concatenate(offsets), device=q.device)
    limits = torch.as_tensor(model.limits, device=q.device)
    for _ in range(12):
        flange, jacobian = flange_fk(model, q, with_jacobian=True)
        error = pose_error(target, flange)
        if error.abs().max() < 1e-8:
            break
        delta = torch.linalg.pinv(jacobian) @ error.unsqueeze(-1)
        q = (q + delta.squeeze(-1).clamp(-0.35, 0.35)).clamp(*limits.T)
    flange, jacobian = flange_fk(model, q, with_jacobian=True)
    residual = pose_error(target, flange)
    pos_error = residual[:, :3].norm(dim=1).cpu().numpy()
    # Geodesic error also detects a half-turn, where the skew residual vanishes.
    rel = target[:, :3, :3] @ flange[:, :3, :3].transpose(1, 2)
    rot_error = (
        ((rel.diagonal(dim1=1, dim2=2).sum(1) - 1) / 2)
        .clamp(-1, 1)
        .acos()
        .cpu()
        .numpy()
    )
    condition = torch.linalg.cond(jacobian).cpu().numpy()
    joints = q.cpu().numpy()
    results = []
    cursor = 0
    for rack, _, _, slot in SLOTS:
        seed = rows[rack, slot]
        row = {
            k: seed[k]
            for k in (
                "rack",
                "slot",
                "entry_gap_m",
                "closed_gap_m",
                "yaw_deg",
                "tilt_deg",
                "roll_deg",
                "offset_tool_mm",
                "depth_m",
            )
        }
        if "descent_widths_m" in seed:
            row["descent_widths_m"] = seed["descent_widths_m"]
        first = cursor
        for name in ("descent", "lift"):
            end = cursor + len(seed[name])
            row[name] = joints[cursor:end].tolist()
            cursor = end
        interval = slice(first, cursor)
        jump = float(abs(np.diff(joints[interval], axis=0)).max())
        row.update(
            pregrasp_joints=row["descent"][0],
            grasp_joints=row["descent"][-1],
            lift_joints=row["lift"][-1],
            max_joint_jump_rad=jump,
            max_position_error_m=float(pos_error[interval].max()),
            max_orientation_error_rad=float(rot_error[interval].max()),
            max_jacobian_condition=float(condition[interval].max()),
        )
        row["gpu_kinematics_pass"] = (
            row["max_position_error_m"] <= 0.00008
            and row["max_orientation_error_rad"] <= 0.001
            and row["max_jacobian_condition"] <= 30
            and jump <= 0.35
        )
        results.append(row)
    (output / "gpu_waypoints.json").write_text(json.dumps(results))
    collision, _, dense = dense_scene(
        stage, model, cells, "/World/Tubes/Rack_A_R01_C01"
    )
    for i, row in enumerate(results):
        if row["gpu_kinematics_pass"]:
            dense(i)
            collision.target_box = ROOT + "/Box_" + row["rack"]
            record = replay(model, collision, cells[i], row)
            row["fine_replay"] = record
            row["pick_lift_path"] = record["passed"]
        else:
            row["pick_lift_path"] = False
        if (i + 1) % 10 == 0:
            (output / "pick_paths.json").write_text(json.dumps(results[: i + 1]))
            print(i + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=current_routes())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.scene, args.source, args.output)
