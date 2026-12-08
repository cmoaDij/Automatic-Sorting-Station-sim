"""Run native demonstrations, online updates and a once-frozen independent evaluation."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from simulation.versions import (
    LEGACY_LEARNING_SCENE, artifact_path, check_receipt, environment_id, resolve_scene, scene_binding,
    scene_options, version_flags,
)

SKILLS = ("pick", "place")
SOURCES = ("F1", "H1", "G1", "E1", "F1", "H1", "F1", "H1")
DESTINATIONS = ("H2", "F6", "E4", "G5", "H2", "F6", "E4", "H2")
TEST = (7011, 7022, 7033, 7044, 7055, 7066, 7077, 7088)


def dump_new(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jobs(seeds, *, heldout=False, chained=False):
    records = []
    for i, seed in enumerate(seeds):
        source = (("F1", "H1", "G1", "E1") * 2)[i] if heldout else SOURCES[i % len(SOURCES)]
        destination = DESTINATIONS[i % len(DESTINATIONS)]
        kinds = ("both",) if chained else SKILLS
        for skill in kinds:
            records.append(dict(seed=int(seed), skill=skill, source=source if skill != "place" else "F1",
                                destination=destination if skill != "pick" else "H2"))
    return records


def pool_cases(args, group, cases, mode, weights=None):
    cases = [dict(case) for case in cases if case["skill"] in args.skills or case["skill"] == "both"]
    if args.place_start != "staged":
        places = [case for case in cases if case["skill"] == "place"]
        for i, case in enumerate(places):
            if args.place_start == "expert-grasp" or i % 2:
                case["place_start"] = "expert-grasp"
    directory = artifact_path(args.run / group, environment_id(args))
    directory.mkdir(parents=True, exist_ok=True)
    schedule = {"cases": cases, "mode": mode, "weights": {k: digest(v) for k, v in (weights or {}).items()}}
    if getattr(args, "atomic_servo", False):
        schedule["atomic_servo"] = True
    if args.station_version:
        schedule.update(station_environment=environment_id(args), scene_binding=args.binding)
    manifest = directory / "schedule.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != schedule:
            raise ValueError(f"Different schedule or checkpoints already pinned at {manifest}")
    else:
        dump_new(manifest, schedule)
    devices = Queue()
    for gpu in args.gpus:
        devices.put(gpu)

    def execute(case):
        name = f"{case['skill']}_{case['seed']}"
        output = directory / name
        receipt = output / "report.json"
        if receipt.exists():
            record = json.loads(receipt.read_text())
            check_receipt(record, environment_id(args), args.binding)
            return record
        if output.exists():
            raise RuntimeError(f"Incomplete trial at {output}. Preserve its evidence for review.")
        gpu = devices.get()
        try:
            command = [sys.executable, str(HERE / "native_run.py"), "--mode", mode, "--gpu", str(gpu),
                       "--output", str(output), "--scene", str(args.scene), "--skill", case["skill"],
                       "--source", case["source"], "--destination", case["destination"], "--seed", str(case["seed"])]
            command.extend(version_flags(args))
            for skill, path in (weights or {}).items():
                command.extend(("--" + skill + "-checkpoint", str(path)))
            if "place_start" in case:
                command.extend(("--place-start", case["place_start"]))
            if getattr(args, "atomic_servo", False):
                command.append("--atomic-servo")
            with (directory / (name + ".log")).open("x") as log:
                proc = subprocess.run(command, cwd=ROOT, env=args.env, stdout=log, stderr=subprocess.STDOUT)
            if not receipt.is_file():
                raise RuntimeError(f"Simulator exited {proc.returncode} without a receipt. See {log.name}")
            report = json.loads(receipt.read_text())
            print(group, name, "pass" if report.get("task_success") else "fail",
                  report.get("error", ""), flush=True)
            return report
        finally:
            devices.put(gpu)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        return list(pool.map(execute, cases))


def checkpoints(args, name):
    return {skill: args.run / "weights" / skill / name / "policy.pt" for skill in args.skills}


def update(args, name, data_roots, inputs=None):
    def one(pair):
        i, (skill, target) = pair
        if target.exists():
            receipt = json.loads((target.parent / "training.json").read_text())
            check_receipt(receipt, environment_id(args), args.binding)
            if receipt["checkpoint_sha256"] != digest(target) or (inputs and receipt["previous_sha256"] != digest(inputs[skill])):
                raise RuntimeError(f"Checkpoint receipt mismatch: {target}")
            return
        mode = "ppo" if inputs else "bc"
        cmd = [sys.executable, str(HERE / "train_reinflow.py"), "--skill", skill, "--mode", mode,
               "--data", *map(str, data_roots), "--output", str(target.parent),
               "--device", f"cuda:{args.gpus[i % len(args.gpus)]}", "--seed", str(71 + i),
               "--steps", "5" if inputs else "900"]
        cmd.extend(version_flags(args))
        if inputs:
            cmd.extend(("--checkpoint", str(inputs[skill])))
        elif skill == "place":
            cmd.extend(("--action-frame", args.place_frame))
        subprocess.run(cmd, cwd=ROOT, env=args.env, check=True)
    result = checkpoints(args, name)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(one, enumerate(result.items())))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("appearance", "experts", "train", "development", "heldout"))
    parser.add_argument("--run", type=Path, required=True)
    scene_options(parser)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--expert-dirs", type=Path, nargs="+")
    parser.add_argument("--candidate", choices=("il", "rl"),
                        help="Evaluate only one development checkpoint family.")
    parser.add_argument("--skills", choices=SKILLS, nargs="+", default=list(SKILLS))
    parser.add_argument("--place-frame", choices=("flange", "opening"), default="flange")
    parser.add_argument("--place-start", choices=("staged", "expert-grasp", "mixed"), default="staged")
    parser.add_argument("--atomic-servo", action="store_true",
                        help="Run the rack-wide local pick/place controller for all campaign phases.")
    parser.add_argument("--seed-offset", type=int, default=0, help="Offset for fresh online training seeds.")
    parser.add_argument("--final-place", type=Path, help="Pin the separately selected final place checkpoint.")
    parser.add_argument("--final-pick", type=Path, help="Pin the separately selected final pick checkpoint.")
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.gpus)) != len(args.gpus):
        parser.error("Choose at least one online round and distinct native RTX devices.")
    resolve_scene(args, LEGACY_LEARNING_SCENE)
    env_id = environment_id(args)
    args.run = artifact_path(args.run, env_id, allow_name=True)
    args.binding = scene_binding(args)
    for path in [*(args.expert_dirs or []), args.final_pick, args.final_place]:
        if path:
            artifact_path(path, env_id)
    args.run.mkdir(parents=True, exist_ok=True)
    if args.station_version:
        contract = {"station_environment": env_id, "scene_binding": args.binding}
        if args.light_scale != 1.:
            contract["light_scale"] = args.light_scale
        if args.side_light_scale != 1.:
            contract["side_light_scale"] = args.side_light_scale
        if args.atomic_servo:
            contract["atomic_servo"] = True
        pin = args.run / "environment.json"
        if pin.exists():
            if json.loads(pin.read_text()) != contract:
                raise ValueError(f"Station assets or controller differ from the pinned campaign: {pin}")
        elif any(args.run.iterdir()):
            raise ValueError(f"Choose a fresh campaign directory: {args.run}")
        else:
            dump_new(pin, contract)
    deps = ROOT / "outputs/automatic_sorting_station/bench_v2_development/deps"
    args.env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PXR_WORK_THREAD_LIMIT="4", OMP_NUM_THREADS="2",
                    OPENBLAS_NUM_THREADS="1", PYTHONPATH=os.pathsep.join([str(deps),os.environ.get("PYTHONPATH","")]))
    if args.phase == "appearance":
        subprocess.run([sys.executable, str(HERE / "native_run.py"), "--mode", "appearance", "--gpu",
                        str(args.gpus[0]), "--seed", "0", "--scene", str(args.scene),
                        "--output", str(args.run / "appearance"), *version_flags(args)], cwd=ROOT, env=args.env, check=True)
    elif args.phase == "experts":
        pool_cases(args, "expert", jobs(range(101, 117)), "expert")
    elif args.phase == "train":
        previous = update(args, "il", args.expert_dirs or [args.run / "expert"])
        for index in range(1, args.rounds + 1):
            name = f"ppo_{index:02d}"
            group = "rollouts/" + name
            first = 1000 + args.seed_offset + 10 * index
            pool_cases(args, group, jobs(range(first, first + 8)), "sample", previous)
            previous = update(args, name, [args.run / group], previous)
    elif args.phase == "development":
        final = f"ppo_{args.rounds:02d}"
        names = (("il",) if args.candidate == "il" else (final,)) if args.candidate else ("il", final)
        for name in names:
            weights = checkpoints(args, name)
            if name == final and args.final_place:
                weights["place"] = args.final_place.resolve()
            if name == final and args.final_pick:
                weights["pick"] = args.final_pick.resolve()
            pool_cases(args, "development/" + name, jobs(range(5001, 5005)), "eval", weights)
    else:
        if set(args.skills) != set(SKILLS) or args.place_start != "staged":
            parser.error("The final schedule includes both independent skills, physical staged starts and chained transfers.")
        weights = checkpoints(args, f"ppo_{args.rounds:02d}")
        if args.final_place:
            weights["place"] = args.final_place.resolve()
        if args.final_pick:
            weights["pick"] = args.final_pick.resolve()
        independent = jobs(TEST, heldout=True)
        chained = jobs(TEST[:4], heldout=True, chained=True)
        station = HERE.parent
        code = list(HERE.glob("*.py")) + list((station / "simulation").glob("*.py"))
        code += [station / p for p in ("real_visual.py", "v4_sequence.py", "place_vial.py", "motion.py",
                                       "piper_eaik.py", "perception/station_vision.py", "perception/vision.py")]
        pins = {"weights":{k:digest(v) for k,v in weights.items()}, "paths":{k:str(v) for k,v in weights.items()},
                "scene":digest(args.scene), "calibration":digest(args.scene.with_name("v4_scene_evidence.json")),
                "code":{str(p.relative_to(station)):digest(p) for p in code},
                "independent":independent, "chained":chained}
        if args.station_version:
            pins.update(station_environment=env_id, scene_binding=args.binding, light_scale=args.light_scale)
            if args.side_light_scale != 1.:
                pins["side_light_scale"] = args.side_light_scale
        if args.atomic_servo:
            pins["atomic_servo"] = True
        freeze = args.run / "freeze.json"
        if freeze.exists():
            if json.loads(freeze.read_text()) != pins:
                raise RuntimeError("The frozen evaluation differs from the requested configuration.")
        else:
            dump_new(freeze, pins)
        pool_cases(args, "heldout", chained + independent, "eval", weights)


if __name__ == "__main__":
    main()
