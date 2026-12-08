"""Run a pinned schedule of separate local vial skills on fresh native stages."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys

from campaign import HERE, ROOT, digest, dump_new
from simulation.versions import (
    LEGACY_LEARNING_SCENE, artifact_path, check_receipt, environment_id, resolve_scene, scene_binding, scene_options, version_flags,
)


def run_batch(command, group, name, cases, env, *, recover_startup):
    def invoke(arguments, log_name):
        with (group / (log_name + ".log")).open("x") as log:
            subprocess.run(arguments, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)

    invoke(command, name)
    if recover_startup:
        # Kit can exit before opening a trial. A trial directory is created
        # before setup or physics, so even a partially executed case is excluded.
        unstarted = [case for case in cases if not (group / f"{case['skill']}_{case['seed']}").exists()]
        if unstarted:
            tag = name + "_unstarted"
            jobs = group / (tag + ".json")
            dump_new(jobs, unstarted)
            retry = command.copy()
            retry[retry.index("--cases") + 1] = str(jobs)
            invoke(retry, tag)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--mode", choices=("expert", "sample", "eval"), required=True)
    scene_options(parser)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--cases-per-process", type=int, default=3)
    parser.add_argument("--single-cuda", action="store_true",
                        help="Expose only the assigned CUDA device to each native RTX worker.")
    parser.add_argument("--goal-pick", action="store_true")
    parser.add_argument("--station-source", type=Path, help="Matching arm's captured station source for this open round.")
    parser.add_argument("--lk-circle", action="store_true")
    parser.add_argument("--rgb-only", action="store_true")
    parser.add_argument("--image-actor", action="store_true")
    parser.add_argument("--free-attitude", action="store_true")
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--pick-checkpoint", type=Path)
    parser.add_argument("--place-checkpoint", type=Path)
    args = parser.parse_args()
    resolve_scene(args, LEGACY_LEARNING_SCENE)
    env_id = environment_id(args)
    args.run = artifact_path(args.run, env_id, allow_name=True)
    if args.station_version and args.goal_pick:
        parser.error("Versioned atomic cases support the pick/place ReinFlow campaign.")
    cases = json.loads(args.schedule.read_text())
    keys = [(c["skill"], c["seed"]) for c in cases]
    if len(keys) != len(set(keys)) or not cases or len(args.gpus) != len(set(args.gpus)) or args.cases_per_process < 1:
        parser.error("Use a nonempty list of unique cases, distinct devices and a positive worker size.")
    if args.workers_per_gpu < 1 or (args.workers_per_gpu > 1 and not args.goal_pick):
        parser.error("Concurrent RTX workers require marked pickup and a positive count.")
    workers = [(gpu, lane) for lane in range(args.workers_per_gpu) for gpu in args.gpus]
    group = args.run.resolve() / args.group
    artifact_path(group, env_id)
    group.mkdir(parents=True, exist_ok=True)
    if args.station_source and (not args.goal_pick or args.group == "sealed"):
        parser.error("Only open matched pickup groups can request an earlier source snapshot.")
    station = args.station_source.resolve() if args.station_source else HERE.parent
    sources = set((station / HERE.name).glob("*.py")) | set((station / "simulation").glob("*.py")) | set((station / "perception").glob("*.py"))
    sources.update(station / p for p in ("v4_sequence.py", "real_visual.py", "motion.py", "place_vial.py",
                                         "piper_eaik.py", "station_skills.py"))
    weights = {s: p.resolve() for s in ("pick", "place") if (p := getattr(args, s + "_checkpoint"))}
    for path in weights.values():
        artifact_path(path, env_id)
    for case in cases:
        required = ("pick", "place") if case["skill"] == "both" else (case["skill"],)
        if args.mode != "expert" and not set(required) <= weights.keys():
            parser.error(f"Missing checkpoint for {case}")
    manifest = {"mode": args.mode, "atomic_servo": True, "cases": cases, "scene": digest(args.scene),
                "calibration": digest(args.scene.with_name("v4_scene_evidence.json")),
                "weights": {s: {"path": str(p), "sha256": digest(p)} for s, p in weights.items()},
                "code": {str(p.relative_to(station)): digest(p) for p in sorted(sources)}}
    if args.station_version:
        manifest.update(station_environment=env_id, scene_binding=scene_binding(args), light_scale=args.light_scale)
        if args.side_light_scale != 1.:
            manifest["side_light_scale"] = args.side_light_scale
    if args.goal_pick:
        manifest.update(atomic_servo=False, goal_pick=True, horizon=args.horizon)
        if args.lk_circle:
            manifest["observation"] = "lk-circle-rgb" if args.rgb_only else "lk-circle"
        if args.image_actor:
            manifest["actor_inputs"] = "image"
        if args.free_attitude:
            manifest["attitude"] = "free"
        for module in ("station_geometry.py", "vision.py", "station_vision.py", "transfer_monitor.py",
                       "recording.py", "native_residual.py"):
            manifest["code"][module] = digest(station / module)
    schedule = group / "schedule.json"
    if schedule.exists():
        pinned = json.loads(schedule.read_text())
        if args.goal_pick and (group / "source" / "tasks" / station.name).is_dir():
            # Resume the pinned worker implementation even after a checkout edit.
            # All pinned source bytes are checked below before workers start.
            manifest["code"] = pinned["code"]
            if pinned.get("training_branches") is False:
                manifest["training_branches"] = False
        if pinned != manifest:
            raise ValueError(f"Pinned schedule, code or weights differ at {schedule}")
    else:
        dump_new(schedule, manifest)
    entry = HERE / "native_run.py"
    if args.goal_pick:
        snapshot = group / "source"
        replica = snapshot / "tasks" / station.name
        # Each worker imports an immutable copy, including on later stage resets.
        # Only measured scene assets and the Isaac installation are shared.
        if not replica.exists():
            shutil.copytree(station, replica, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
            for name in ("real2sim", "outputs"):
                (snapshot / name).symlink_to(ROOT / name, target_is_directory=True)
        for name, expected in manifest["code"].items():
            if digest(replica / name) != expected:
                raise RuntimeError(f"Worker source differs from the schedule: {name}")
        entry = replica / HERE.name / "native_run.py"
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PXR_WORK_THREAD_LIMIT="4",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")
    env["PYTHONPATH"] = str(ROOT / "outputs/automatic_sorting_station/bench_v2_development/deps") + os.pathsep + env.get("PYTHONPATH", "")

    def worker(index_gpu):
        index, (gpu, lane) = index_gpu
        worker_env = env.copy()
        if args.single_cuda:
            uuid = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid",
                                            "--format=csv,noheader"], text=True).strip()
            worker_env.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID", VIAL_SINGLE_CUDA="1")
        assigned = cases[index::len(workers)]
        for start in range(0, len(assigned), args.cases_per_process):
            batch = assigned[start:start + args.cases_per_process]
            missing = []
            for case in batch:
                directory = group / f"{case['skill']}_{case['seed']}"
                if not directory.exists():
                    missing.append(case)
                elif not (directory / "report.json").is_file():
                    raise RuntimeError(f"Preserve and inspect the unfinished trial at {directory}")
                elif args.station_version:
                    check_receipt(json.loads((directory / "report.json").read_text()), env_id, manifest["scene_binding"])
            if not missing:
                continue
            prefix = f"worker_{gpu}_{missing[0]['seed']}"
            name = prefix
            attempt = 1
            while (group / (name + ".json")).exists() or (group / (name + ".log")).exists():
                attempt += 1
                name = f"{prefix}_attempt{attempt}"
            jobs = group / (name + ".json")
            dump_new(jobs, missing)
            variant = ["--goal-pick", "--horizon", str(args.horizon)] if args.goal_pick else ["--atomic-servo"]
            if args.lk_circle:
                variant.append("--lk-circle")
            if args.rgb_only:
                variant.append("--rgb-only")
            if args.image_actor:
                variant.append("--image-actor")
            if args.free_attitude:
                variant.append("--free-attitude")
            if args.workers_per_gpu > 1:
                variant.extend(("--rtx-lane", str(lane)))
            command = [sys.executable, str(entry), *version_flags(args), *variant, "--output", str(group),
                       "--scene", str(args.scene.resolve()), "--gpu", str(gpu), "--seed", "0",
                       "--mode", args.mode, "--cases", str(jobs)]
            for skill, path in weights.items():
                command.extend((f"--{skill}-checkpoint", str(path)))
            run_batch(command, group, name, missing, worker_env, recover_startup=args.goal_pick)
            for case in missing:
                receipt = group / f"{case['skill']}_{case['seed']}" / "report.json"
                data = json.loads(receipt.read_text())
                print(group.name, case["skill"], case["seed"], data.get("task_success", False),
                      data.get("error", data.get("pick", {}).get("error", "")), flush=True)

    with ThreadPoolExecutor(max_workers=len(workers)) as pool:
        list(pool.map(worker, enumerate(workers)))


if __name__ == "__main__":
    main()
