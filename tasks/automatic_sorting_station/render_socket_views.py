"""Render the eight-lobe V2 racks, station and mounted D435 wrist view in Isaac Sim."""

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
from review_side_lamp import camera_paths
from simulation.versions import EIGHT_LOBE_SOCKET


def capture(world, path, resolution, output):
    import cv2
    from simulation.cameras import Camera

    cam = Camera(world, path, resolution)
    try:
        if not cv2.imwrite(str(output), cam.capture(64)):
            raise OSError(output)
    finally:
        cam.close()


def render(output):
    from isaacsim.core.prims import Articulation
    from motion import ARM, FLANGE, WRIST, CollisionScene, pose
    from piper_eaik import AnalyticPiper
    from pxr import Gf, UsdGeom
    from simulation.options import arguments, prepare_args
    from simulation.scene import prepare_scene

    scene_path = EIGHT_LOBE_SOCKET / "open/automatic_sorting_station.usda"
    args = prepare_args(arguments(["--scene", str(scene_path)]))
    scene = prepare_scene(args, {})
    world, stage = scene.world, scene.stage
    views = camera_paths(stage)
    model = AnalyticPiper(stage)
    collision = CollisionScene(stage, model, scene.source_path, scene.source_floor)
    wrist_in_flange = np.linalg.inv(pose(stage, FLANGE)) @ pose(stage, WRIST)
    world.reset()
    for _ in range(96):
        world.step(render=False)
    capture(world, views["box2"], (1920, 1440), output / "v2_racks.png")
    arm = Articulation(prim_paths_expr=ARM, name="inspection_arm", reset_xform_properties=False)

    # Center the mounted camera over a populated yellow cell. The gripper and
    # both robots stay visible and every vial stays in the station.
    tube = stage.GetPrimAtPath("/World/Tubes/Rack_B_R05_C07")
    top = (
        UsdGeom.XformCache()
        .GetLocalToWorldTransform(tube)
        .Transform(Gf.Vec3d(0, 0, tube.GetAttribute("vial:heightM").Get()))
    )
    attitude = scene.rack_attitude
    sight = -attitude @ wrist_in_flange[:3, 2]
    eye = np.asarray(top) - sight * (0.125 / -sight[2])
    flange_xyz = eye - attitude @ wrist_in_flange[:3, 3]
    axes = np.array([arm.dof_names.index(name) for name in model.arm_names], dtype=np.int32)
    seed = arm.get_joint_positions()[0, axes].astype(float)
    q = model.solve(flange_xyz, attitude, seed)
    opening = float(arm.get_joint_positions()[0, arm.dof_names.index("gripper")])
    collision.require_clear(q, opening)
    arm.set_joint_positions(q[None], joint_indices=axes)
    arm.set_joint_velocities(np.zeros((1, 6)), joint_indices=axes)
    arm.set_joint_position_targets(q[None], joint_indices=axes)
    for _ in range(60):
        world.step(render=False)
    wrist_size = tuple(scene.evidence["geometry"]["d435"]["image_wh"])
    report = {
        "scene": str(scene_path),
        "renderer": "Isaac Sim 5.1 RTX",
        "physics": "CPU PhysX",
        "wrist_camera": WRIST,
        "wrist_resolution": wrist_size,
        "wrist_world_from_usd_camera": pose(stage, WRIST).tolist(),
        "inspection_cell": str(tube.GetPath()),
        "arm_joints_rad": arm.get_joint_positions()[0, axes].tolist(),
        "tube_count": len(stage.GetPrimAtPath("/World/Tubes").GetChildren()),
    }
    capture(world, WRIST, wrist_size, output / "v2_wrist.png")
    capture(world, views["overview"], (1920, 1440), output / "v2_scene.png")
    (output / "views.json").write_text(json.dumps(report, indent=2) + "\n")
    world.stop()


if __name__ == "__main__":
    from isaacsim import SimulationApp
    from simulation import close_app

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--view", choices=("inspection", "episode2"), default="episode2")
    parser.add_argument("--attempt", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    app = SimulationApp(
        {"headless": True, "multi_gpu": False, "active_gpu": args.gpu, "limit_cpu_threads": 8}
    )
    status = 1
    try:
        if args.view == "episode2":
            from episode2_wrist_view import render as render_episode2

            render_episode2(args.output, capture, args.attempt)
        else:
            render(args.output)
        status = 0
    finally:
        if sys.exc_info()[0] is not None:
            traceback.print_exc()
        close_app(app, status)
