"""Run one independent native pick/place trial with a sensor-only policy."""

import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

STATION = Path(__file__).resolve().parents[1]
ROOT = STATION.parents[1]
sys.path.insert(0, str(STATION))

from simulation.versions import (
    LEGACY_LEARNING_SCENE, artifact_path, environment_id, resolve_scene, scene_binding, scene_options, version_flags,
)



def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    scene_options(parser)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--rtx-lane", type=int, help="A reserved concurrent marked-grasp worker slot on this GPU.")
    parser.add_argument("--source", default="F1")
    parser.add_argument("--destination", default="H2")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=["appearance", "expert", "sample", "eval"], required=True)
    parser.add_argument("--skill", choices=["pick", "place", "both"], default="both")
    parser.add_argument("--pick-checkpoint", type=Path)
    parser.add_argument("--place-checkpoint", type=Path)
    parser.add_argument("--place-start", choices=("staged", "expert-grasp"), default="staged")
    parser.add_argument("--atomic-servo", action="store_true",
                        help="Use the rack-wide upright expert and collect executed local skill actions.")
    parser.add_argument("--goal-pick", action="store_true", help="Run a phase-free marked-vial PPO pickup.")
    parser.add_argument("--lk-circle", action="store_true", help="Track the nominated mouth in continuous wrist RGB-D.")
    parser.add_argument("--rgb-only", action="store_true", help="Use wrist color only for perception and lift confirmation.")
    parser.add_argument("--image-actor", action="store_true")
    parser.add_argument("--free-attitude", action="store_true")
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--pair", nargs=2)
    parser.add_argument("--scene-seed", type=int)
    parser.add_argument("--cases", type=Path, help="A native worker's case list, each with a fresh USD stage.")
    args = parser.parse_args()
    resolve_scene(args, LEGACY_LEARNING_SCENE)
    env_id = environment_id(args)
    if args.station_version and args.goal_pick:
        parser.error("The versioned policy interface uses pick/place ReinFlow checkpoints.")
    args.output = artifact_path(args.output, env_id)
    for checkpoint in (args.pick_checkpoint, args.place_checkpoint):
        if checkpoint:
            artifact_path(checkpoint, env_id)
    return args


def run_case(args):
    from simulation.options import arguments as station_arguments, prepare_args

    out = artifact_path(args.output, environment_id(args))
    out.mkdir(parents=True, exist_ok=False)
    native = prepare_args(station_arguments([*version_flags(args), "--scene", str(args.scene.resolve()), "--source", args.source,
                          "--destination", args.destination, "--v4-skills", "--offline-selector",
                          "--empty-fixture-slot", "--gpu", str(args.gpu), "--output", str(out)]))
    native.rgb_only_wrist = args.rgb_only
    report = {"backend": "Isaac Sim 5.1 CPU PhysX and RTX", "mode": args.mode, "seed": args.seed,
              "skill": args.skill, "source": args.source, "destination": args.destination,
              "scene": str(native.scene), "scene_sha256": hashlib.sha256(native.scene.read_bytes()).hexdigest(),
              "gpu": args.gpu, "place_start": args.place_start, "atomic_servo": args.atomic_servo,
              "completed": False, "ok": False}
    report["station_environment"] = environment_id(args)
    if args.station_version:
        report["scene_binding"] = scene_binding(args)
    if args.goal_pick:
        report.update(goal_pick=True, pair=list(args.pair), scene_seed=args.scene_seed,
                      horizon=args.horizon, deterministic=args.mode == "eval",
                      policy_inputs="marked wrist RGB, optical cell registration and object-independent jaw feedback")
        if args.lk_circle:
            report.update(observation="lk-circle", attitude="free" if args.free_attitude else "upright",
                          policy_inputs="wrist RGB with the measured mouth outline, tracked offset and robot feedback")
            if args.rgb_only:
                report.update(observation="lk-circle-rgb", visual_sensors=["wrist RGB"])
            if args.image_actor:
                report["policy_inputs"] = "previous and current marked color frame, one RGB tensor"
    modules = list(Path(__file__).parent.glob("*.py")) + [STATION / n for n in ("real_visual.py", "v4_sequence.py", "place_vial.py")]
    report["code_sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in modules}
    status = 1
    try:
        from simulation.session import run_simulation
        from vial_learning.appearance import compare, configure, export

        def setup(scene):
            if args.mode != "appearance":
                report["appearance"] = configure(scene.stage, args.scene_seed if args.goal_pick else args.seed)

        def workflow(task, opposite, lid_model, lid_params):
            from simulation.session import make_v4_sequence

            seq = make_v4_sequence(task)
            if args.goal_pick:
                from vial_learning.goal_pick_native import rollout
                return rollout(seq, args, report)
            if args.mode == "appearance":
                import cv2
                from motion import apply
                from vision import slot_center

                seq.move_j(seq.observe1)
                image, flange, _ = seq.sample(12)
                rack, survey = seq.vision.locate_id4_on_plane(image, flange, seq.rack_plane_z)
                target = apply(rack, slot_center(seq.vision.rack, "Rack_B", args.destination))
                q = task.model.solve(seq.coarse_flange(target, .250), seq.vertical, task.q())
                seq.move_j(q)
                before, flange, _ = seq.sample(12)
                report["appearance"] = configure(task.scene.stage)
                after, _, _ = seq.sample(20)
                for name, frame in (("before", before), ("after", after)):
                    if not cv2.imwrite(str(out / f"{name}.png"), frame):
                        raise OSError(f"Could not save {name}.png")
                report["camera_world_from_flange"] = flange.tolist()
                report["target_uv"] = seq.vision.project(target[None], flange)[0].tolist()
                report["survey"] = survey
                compare(out, before, after, report["target_uv"])
                export(native.scene, out / "scene")
            else:
                from vial_learning.native_skill import run_trial

                run_trial(seq, args, report)
        run_simulation(native, out, report, workflow=workflow, scene_setup=setup)
        report["completed"] = True
        if args.mode != "appearance":
            report["ok"] = bool(report["task_success"])
        status = 0
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["ok"] = False
        traceback.print_exc()
    finally:
        (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return status


def warm_color_renderer(app, scene):
    """Acquire an unscored RGB frame before opening the first independent task stage."""
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import open_stage
    from motion import MotionError, WRIST
    from simulation.cameras import Camera

    if not open_stage(str(scene.resolve())):
        raise RuntimeError(f"Could not open the renderer setup stage: {scene}")
    world = World(physics_dt=1. / 240., rendering_dt=1. / 30., stage_units_in_meters=1., backend="numpy")
    camera = None
    try:
        world.reset()
        camera = Camera(world, WRIST, (640, 480), depth=False)
        try:
            image = camera.capture(16)
        except MotionError as error:
            print(f"Cold RGB setup: {error}. Opening a fresh task stage.", flush=True)
        else:
            print(f"Station RGB setup acquired {image.shape} before any instructions.", flush=True)
    finally:
        if camera is not None:
            camera.close()
        World.clear_instance()
        omni.usd.get_context().close_stage()
        app.update()


def main():
    from simulation import close_app
    from copy import copy

    args = arguments()
    jobs = []
    if args.cases:
        for case in json.loads(args.cases.read_text()):
            job = copy(args)
            job.skill, job.seed = case["skill"], case["seed"]
            job.source, job.destination = case["source"], case["destination"]
            if args.goal_pick:
                job.pair, job.scene_seed = case["pair"], case["scene_seed"]
                job.noise_scale = case.get("noise_scale", 1.)
            job.place_start = case.get("place_start", args.place_start)
            job.output = args.output / f"{job.skill}_{job.seed}"
            jobs.append(job)
    else:
        jobs.append(args)
    if args.goal_pick and (args.mode not in ("sample", "eval") or not args.pick_checkpoint or args.horizon < 1
            or any(j.skill != "pick" or not j.pair or j.source not in j.pair or j.scene_seed is None for j in jobs)):
        raise ValueError("Marked pickup requires a nominated member of a pair, scene seed and PPO checkpoint.")
    lock_path = Path(tempfile.gettempdir()) / f"v4-native-rtx-{os.getuid()}-{args.gpu}.lock"
    with ExitStack() as locks:
        device_lock = locks.enter_context(lock_path.open("a"))
        if args.rtx_lane is None:
            fcntl.flock(device_lock, fcntl.LOCK_EX)
        else:
            if not args.goal_pick or args.rtx_lane < 0:
                raise ValueError("Concurrent RTX slots require a marked-grasp worker.")
            fcntl.flock(device_lock, fcntl.LOCK_SH)
            slot = lock_path.with_suffix(f".lane{args.rtx_lane}.lock")
            fcntl.flock(locks.enter_context(slot.open("a")), fcntl.LOCK_EX)
        from isaacsim import SimulationApp

        physics_gpu = 0 if os.environ.get("VIAL_SINGLE_CUDA") == "1" else args.gpu
        app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": args.gpu,
                             "physics_gpu": physics_gpu, "renderer": "RaytracedLighting", "limit_cpu_threads": 8})
        status = 1
        try:
            if args.rgb_only:
                warm_color_renderer(app, args.scene)
            for i, job in enumerate(jobs):
                if i:
                    import omni.usd
                    from isaacsim.core.api import World

                    World.clear_instance()
                    omni.usd.get_context().close_stage()
                    app.update()
                status = run_case(job)
                if status and args.cases:
                    # A rejected job still has a receipt; the next case needs a
                    # fresh stage and its own independent initial conditions.
                    print(f"Stopped case {job.skill} {job.seed}", flush=True)
        finally:
            close_app(app, status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
