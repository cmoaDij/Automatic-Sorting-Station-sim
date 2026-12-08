"""Retry a model reflection on its original development episode without running the simulator."""

import argparse
import asyncio
import json
from pathlib import Path

from .memory import StationMemory, experience_workspace


async def review(run, output):
    run = run.resolve(strict=True)
    config = json.loads((run / "contract.json").read_text())
    original = json.loads((run / "summary.json").read_text())
    if config["offline"] or not original.get("episode_id"):
        raise ValueError("A recorded model-mode episode is required.")
    root = experience_workspace(config)
    if (root / ".paos/evolution/experience.sqlite3").resolve(strict=True) != Path(original["experience_store"]):
        raise ValueError("The experience database differs from the recorded scope.")
    memory = StationMemory(root, None, offline=False, plan=config["plan"],
                           model=config["scope"].get("reflection_model") or config["scope"].get("model"))
    task_id = original["task_id"]
    episode = memory.store.get_episode_by_root(task_id)
    if episode.episode_id != original["episode_id"]:
        raise ValueError("The task and recorded episode do not match.")
    output.mkdir(exist_ok=False, parents=True)
    result = {"run": str(run), "task_id": task_id, "episode_id": episode.episode_id, "motion_dispatched": False,
              "original_verdict": original["status"], "before": memory.reflection_job(task_id)}
    (output / "request.json").write_text(json.dumps(result, indent=2) + "\n")
    result["reflection"] = await memory.reflect(task_id, retry_failed=True)
    result["after"] = memory.reflection_job(task_id)
    result["episode_processing"] = memory.store.get_episode_by_root(task_id).processing_status
    (output / "reflection.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="The original run's phyagentos directory.")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for the review receipt.")
    args = parser.parse_args()
    result = asyncio.run(review(args.run, args.output))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["reflection"] == "completed" else 1)
