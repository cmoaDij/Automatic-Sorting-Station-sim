"""Plan a separate vertical insertion from an observed full-stock pickup apex."""

import argparse
import json
from pathlib import Path

import numpy as np
from m2_layout import RESTING_GAP_M, ROOT, SLOTS, positions
from m2_pick import dense_scene
from scipy.spatial.transform import Rotation, Slerp


def rotation(sample, name):
    return Rotation.from_quat(sample[name], scalar_first=True)


def refit(
    model,
    collision,
    cell,
    plan,
    apex,
    release_height,
    *,
    preserve_tilt=False,
    yaw_deg=0.0,
):
    """Align the measured tube to the grid and solve the unloaded withdrawal separately."""
    current = model.flange(apex["q_rad"])
    commanded = model.flange(plan["lift_joints"])
    measured = np.eye(4)
    measured[:3, 3] = apex["tube_world_xyz_m"]
    measured[:3, :3] = rotation(apex, "tube_world_quat_wxyz").as_matrix()
    # Register measured points to the known fixture used by the collision checker.
    slot = np.asarray(apex["slot_world_xyz_m"])
    measured[:3, 3] -= slot - cell
    current[:3, 3] -= slot - cell
    held = np.linalg.solve(current, measured)
    upright = rotation(apex, "box_world_quat_wxyz").apply([0, 0, 1])
    axis = measured[:3, 2]
    corrective_rotation, _ = Rotation.align_vectors([upright], [axis])
    start_rotation = Rotation.from_matrix(measured[:3, :3])
    orient = Slerp(
        [0, 1],
        Rotation.concatenate(
            [
                start_rotation,
                start_rotation
                if preserve_tilt
                else Rotation.from_rotvec(upright * np.deg2rad(yaw_deg))
                * corrective_rotation
                * start_rotation,
            ]
        ),
    )
    aligned = cell + upright * ((measured[:3, 3] - cell) @ upright)
    drop = cell + upright * (release_height - collision.seated_depth_m)
    # The endpoint is measured static tracking error. Offset the commands for it,
    # then check both the commands and the measured-payload geometry on the route.
    # Express the observed payload relative to the commanded waypoint as well as
    # to the measured flange. The arm's static tracking error is measurable here.
    # Applying the physical attachment directly to the command would displace the
    # simulated tip a second time before the first return waypoint.
    command_held = np.linalg.solve(commanded, measured)
    inv_command_held = np.linalg.inv(command_held)
    returning = [np.array(plan["lift_joints"])]

    def command(tip, attitude):
        tube = np.eye(4)
        tube[:3, :3] = attitude.as_matrix()
        tube[:3, 3] = tip
        flange = tube @ inv_command_held
        return model.solve(flange[:3, 3], flange[:3, :3], returning[-1])

    for t in np.linspace(0, 1, 6)[1:]:
        returning.append(command((1 - t) * measured[:3, 3] + t * aligned, orient(t)))
    alignment_end = len(returning) - 1
    for t in np.linspace(0, 1, 13)[1:]:
        returning.append(command((1 - t) * aligned + t * drop, orient(1.0)))

    end = model.flange(returning[-1])
    pre = model.flange(plan["pregrasp_joints"])
    withdraw_rotate = Slerp([0, 1], Rotation.from_matrix([end[:3, :3], pre[:3, :3]]))
    withdrawal = [returning[-1]]
    for t in np.linspace(0, 1, 12)[1:-1]:
        pos = (1 - t) * end[:3, 3] + t * pre[:3, 3]
        withdrawal.append(
            model.solve(pos, withdraw_rotate(t).as_matrix(), withdrawal[-1])
        )
    # The original pregrasp has exactly this final wrist pose. Reuse its
    # encoder branch and let verify_return check the complete final segment.
    withdrawal.append(np.array(plan["pregrasp_joints"]))
    result = dict(
        plan,
        return_path=np.array(returning).tolist(),
        alignment_end=alignment_end,
        withdrawal=np.array(withdrawal).tolist(),
        release_above_floor_mm=release_height * 1000,
        preserve_pickup_tilt=preserve_tilt,
        insertion_yaw_adjustment_deg=yaw_deg,
        measured_held_in_flange=held.tolist(),
        measured_held_at_commanded_flange=command_held.tolist(),
    )
    result.pop(
        "observation_moves", None
    )  # This new descent starts at the current observation.
    from m2_verify_pick import verify_return

    verify_return(model, collision, result)
    return result


def main(args):
    from piper_eaik import AnalyticPiper
    from pxr import Usd

    [record] = json.loads(args.contact.read_text())
    if not record["jaw_cycle"]["held_throughout"]:
        raise ValueError("The measured pickup must hold the tube clear of the mouth")
    rack, slot = record["rack"], record["slot"]
    index = next(i for i, r in enumerate(SLOTS) if (r[0], r[3]) == (rack, slot))
    plan = next(
        r
        for r in json.loads(args.routes.read_text())
        if (r["rack"], r["slot"]) == (rack, slot)
    )
    stage = Usd.Stage.Open(str(args.scene.resolve()))
    model = AnalyticPiper(stage)
    cells = positions(stage)
    collision, _, dense = dense_scene(
        stage, model, cells, "/World/Tubes/Rack_A_R01_C01"
    )
    dense(index)
    if (
        not 0
        < args.release_above_floor_mm * 1e-3
        < collision.seated_depth_m + RESTING_GAP_M
    ):
        raise ValueError(
            "The release must be between the slot floor and its divider mouth"
        )
    collision.target_box = ROOT + "/Box_" + rack
    result = refit(
        model,
        collision,
        cells[index],
        plan,
        record["jaw_cycle"]["at_apex"],
        args.release_above_floor_mm * 0.001,
        preserve_tilt=args.preserve_tilt,
    )
    with args.output.open("x") as f:
        json.dump([result], f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "routes", "contact", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--release-above-floor-mm", type=float, default=16.0)
    parser.add_argument(
        "--preserve-tilt",
        action="store_true",
        help="Translate the suspended tip without rotating the loaded jaws",
    )
    args = parser.parse_args()
    main(args)
