"""Execute a pinned batch of independent observation-pose trials in Isaac Sim."""

import argparse
import copy
import json
from pathlib import Path
import sys
import traceback


STATION = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(STATION))


def run_case(args, scene, pose):
    from simulation.options import arguments, prepare_args
    from simulation.session import run_simulation
    from vial_learning.appearance import configure
    from vial_learning.observation_ppo.trial import rollout

    args.output.mkdir()
    native = prepare_args(arguments(["--scene", str(scene), "--source", args.source,
                          "--destination", args.destination, "--v4-skills", "--offline-selector",
                          "--gpu", str(args.gpu), "--output", str(args.output)]))
    native.rgb_only_wrist = True
    args.observation = pose
    report = dict(backend="Isaac Sim 5.1, CPU PhysX, RTX wrist", mode=args.mode, seed=args.seed,
                  source=args.source, destination=args.destination, skill=args.skill, gpu=args.gpu,
                  task_success=False)
    try:
        models = []
        def workflow(task, *_):
            from simulation.session import make_v4_sequence
            models.append(task.model)
            report["task_success"] = bool(rollout(make_v4_sequence(task), args, report))

        def setup(state):
            report["appearance"] = configure(state.stage, args.seed)

        run_simulation(native, args.output, report, workflow=workflow, scene_setup=setup)
    except Exception as error:
        report["task_success"] = False
        report["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
    finally:
        if models and "observation_pose" in report:
            import csv
            import numpy as np
            from scipy.spatial.transform import Rotation
            rotation = np.array(report["observation_pose"]["orientation"])
            with (args.output / "trajectory.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            for name in ("pick", "place"):
                record = report.get(name, {})
                if "end_time_s" not in record:
                    continue
                active = [r for r in rows if record["start_time_s"] <= float(r["simulation_s"]) <= record["end_time_s"]]
                angles = [np.rad2deg(Rotation.from_matrix(rotation.T @ models[0].flange(
                    np.array([float(r[f"joint{i}"]) for i in range(1,7)]))[:3,:3]).magnitude()) for r in active]
                record["attitude_samples"] = len(angles)
                record["peak_orientation_error_deg"] = max(angles) if angles else None
                if record.get("success") and (not angles or max(angles) > .8):
                    record["success"] = False
                    report.update(task_success=False, error=f"{name} exceeded the station's fixed-wrist path tolerance.")
        print(args.skill, args.seed, report["task_success"], report.get("error", ""), flush=True)
        with (args.output / "report.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    args.mode = manifest["mode"]
    for name, item in manifest["checkpoints"].items():
        setattr(args, name, Path(item["path"]))
    from isaacsim import SimulationApp
    from simulation import close_app
    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": args.gpu,
                         "physics_gpu": 0, "renderer": "RaytracedLighting", "limit_cpu_threads": 6})
    status = 1
    try:
        import omni.usd
        from isaacsim.core.api import World
        from vial_learning.native_run import warm_color_renderer

        scene = Path(manifest["scene"])
        warm_color_renderer(app, scene)
        for i, case in enumerate(json.loads(args.jobs.read_text())):
            if i:
                World.clear_instance()
                omni.usd.get_context().close_stage()
                app.update()
            job = copy.copy(args)
            for key, value in case.items():
                setattr(job, key, value)
            job.output = args.manifest.parent / f"{job.skill}_{job.seed}"
            if job.output.exists():
                raise FileExistsError(job.output)
            run_case(job, scene, manifest["observation"])
        status = 0
    finally:
        close_app(app, status)


if __name__ == "__main__":
    main()
