"""Run full-stock wrist-guided CCD cycles and retry failed grasps with optical refitting."""

import argparse
import fcntl
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

from m2_layout import CURRENT_SCENE, INSTALLATIONS, LIGHTS, SLOTS


def run(args):
    root = args.runs.resolve()
    (demonstrated,) = json.loads(args.k7.read_text())
    motion = demonstrated.get("jaw_cycle", {})
    if not (
        (demonstrated["rack"], demonstrated["slot"]) == ("A", "K7")
        and motion.get("rack_inventory") == "200 tubes"
        and motion.get("insertion_agent", {}).get("outcome") == "planned"
        and demonstrated.get(
            "stable_grasp_return_to_actual_slot", demonstrated["cycle_pass"]
        )
    ):
        raise ValueError(
            "Complete a native wrist-guided K7 grasp, return, release and seating trial first"
        )
    trials = root / "contact_trials"
    trials.mkdir(exist_ok=True)
    runner = Path(__file__).with_name("run_m2.sh")
    cores = Queue()
    for core in sorted(os.sched_getaffinity(0))[: args.jobs]:
        cores.put(core)

    def routes_for(name):
        for folder in ("neighbor_picks", "repaired_picks"):
            repaired = root / folder / (name + ".json")
            if repaired.is_file():
                return repaired
        return root / ("pick_" + name) / "pick_paths.json"

    def test(case):
        name, light, rack, slot = case
        destination = trials / name / light / (rack + "_" + slot)
        destination.mkdir(parents=True, exist_ok=True)
        # Record the verified K7 trial in the map without rerunning it.
        if case == ("station", "reference", "A", "K7"):
            alias = destination / "verified_k7"
            if not alias.exists():
                alias.symlink_to(args.k7.resolve().parent, target_is_directory=True)
            return
        routes = routes_for(name)
        base = [
            "agent-contacts",
            "--scene",
            str(CURRENT_SCENE.with_name(name + ".usda")),
            "--grip-routes",
            str(routes),
            "--overview-catalog",
            str(root / ("registered_" + name) / "overview.json"),
            "--light",
            light,
            "--contact-rack",
            rack,
            "--contact-slot",
            slot,
            "--arm-gravity-control",
            "--stop-on-missed-pickup",
            "--hold-seconds",
            "0.5",
        ]
        core = cores.get()
        try:
            for phase in ("initial", "wrist_retry"):
                outputs = sorted(
                    destination.glob(phase + "_*"), key=lambda p: p.stat().st_mtime_ns
                )
                completed = [
                    p / "contact.json"
                    for p in outputs
                    if p.is_dir() and (p / "contact.json").exists()
                ]
                if completed:
                    (record,) = json.loads(completed[-1].read_text())
                else:
                    # Preserve evidence from an interrupted native process.
                    output = (
                        destination
                        / f"{phase}_{len([p for p in outputs if p.is_dir()])}"
                    )
                    command = [
                        "taskset",
                        "-c",
                        str(core),
                        str(runner),
                        *base,
                        "--output",
                        str(output),
                    ]
                    if phase == "wrist_retry":
                        command.append("--recover-grasp")
                    with output.with_suffix(".log").open("w") as log:
                        subprocess.run(
                            command,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,
                            env=dict(
                                os.environ,
                                PXR_WORK_THREAD_LIMIT="1",
                                OMNI_KIT_ACCEPT_EULA="YES",
                            ),
                        )
                    (record,) = json.loads((output / "contact.json").read_text())
                if record["cycle_pass"]:
                    break
        finally:
            cores.put(core)

    layouts = args.installation or [
        "station",
        *(s for s in INSTALLATIONS if s != "observed"),
    ]
    conditions = [
        (name, light)
        for name in layouts
        for light in (args.light or ["reference", "low", "high"])
    ]
    with (trials / ".runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, light in conditions:
            routes = json.loads(routes_for(name).read_text())
            if len(routes) != len(SLOTS) or {(r["rack"], r["slot"]) for r in routes} != {
                (r, s) for r, _, _, s in SLOTS
            }:
                raise ValueError(f"Incomplete geometric screen for {name}")
            cases = [(name, light, r, s) for r, _, _, s in SLOTS]
            with ThreadPoolExecutor(max_workers=cores.qsize()) as pool:
                list(pool.map(test, cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--k7", required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=range(1, 65), default=4)
    parser.add_argument(
        "--installation",
        action="append",
        choices=("station", *(s for s in INSTALLATIONS if s != "observed")),
    )
    parser.add_argument("--light", action="append", choices=tuple(LIGHTS))
    run(parser.parse_args())
