"""Launch native green-box residual collection and development rollouts."""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NativeCase:
    scene: Path
    gpu: int
    directory: Path
    policy: Path | None
    seed: int | None
    mode: str
    dqn_epsilon: float | None = None
    placement: str | None = None
    placement_plan: Path | None = None
    open_after_transfer: bool = False


def native_run(case, *, record_frames):
    arguments = [sys.executable, "-B", "-u", str(Path(__file__).resolve().with_name("run.py")),
                 "--scene", str(case.scene), "--green-box-transfer", "--offline-selector", "--gpu", str(case.gpu),
                 "--output", str(case.directory)]
    if case.placement is not None:
        arguments.extend(("--green-placement", case.placement))
    if case.placement_plan is not None:
        arguments.extend(("--green-placement-plan", str(case.placement_plan)))
    if case.open_after_transfer:
        arguments.append("--open-after-green-transfer")
    if case.policy is not None:
        arguments.extend(("--vision-torque-residual", str(case.policy)))
    if case.dqn_epsilon is not None:
        if case.seed is None:
            raise ValueError("DQN collection requires a rollout seed.")
        arguments.extend(("--vision-torque-dqn-seed", str(case.seed), "--vision-torque-dqn-epsilon", str(case.dqn_epsilon)))
    elif case.seed is not None:
        arguments.extend(("--vision-torque-ppo-seed", str(case.seed)))
    if record_frames:
        arguments.append("--record-vision-torque")
    log = case.directory.with_suffix(".log")
    with log.open("x") as stream:
        process = subprocess.run(arguments, stdout=stream, stderr=subprocess.STDOUT, check=False)
    return native_result(case, process.returncode)


def native_result(case, returncode):
    outcome = case.directory / "vision_torque" / "outcome.json"
    if outcome.is_file():
        data = json.loads(outcome.read_text())
    else:
        data = {"status": "simulator_failed", "reason": "The native run did not write a transfer outcome."}
    return {"run": str(case.directory), "scene": str(case.scene), "mode": case.mode, "gpu": case.gpu,
            "returncode": returncode, "log": str(case.directory.with_suffix(".log")), "outcome": data}
