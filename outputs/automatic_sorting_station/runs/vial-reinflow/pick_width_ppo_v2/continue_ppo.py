"""Continue the same pickup actor with broader on-policy aperture exploration."""

import hashlib
import importlib.util
import json
from pathlib import Path

import torch


run = Path(__file__).resolve().parent
first = run.parent / "pick_width_ppo_v1"
source = importlib.util.spec_from_file_location("width_run", first / "continue_ppo.py")
driver = importlib.util.module_from_spec(source)
source.loader.exec_module(driver)
driver.run = run
driver.contract = json.loads((run / "contract.json").read_text())
initial = run / "weights/exploration_start/policy.pt"
parent = driver.root / driver.contract["parent"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    assert sha(parent) == driver.contract["parent_sha256"]
    previous_policy = torch.load(parent, map_location="cpu", weights_only=True)
    if not initial.is_file():
        initial.parent.mkdir(exist_ok=True, parents=True)
        torch.save({**previous_policy, "pick_entry_std_mm": driver.contract["extra_pick_entry_std_mm"]}, initial)
    policy = torch.load(initial, map_location="cpu", weights_only=True)
    assert policy["pick_entry_std_mm"] == driver.contract["extra_pick_entry_std_mm"]
    assert policy["model"].keys() == previous_policy["model"].keys()
    assert all(torch.equal(v, previous_policy["model"][k]) for k, v in policy["model"].items())
    previous = initial
    for i in range(1, 5):
        group = f"online_{i:02d}"
        schedule = run / (group + "_cases.json")
        if not (run / group / "schedule.json").exists():
            driver.collect(group, schedule, "sample", previous, range(10), 2)
        inputs = driver.verified_inputs(group, schedule)
        output = run / "weights" / f"ppo_{i:02d}"
        if not (output / "training.json").is_file():
            driver.invoke("fit_" + group, [driver.code / "train_reinflow.py", "--mode", "ppo", "--skill", "pick",
                          "--checkpoint", previous, "--data", inputs, "--output", output, "--device", "cuda:1",
                          "--steps", "5", "--seed", str(170 + i)])
        receipt = json.loads((output / "training.json").read_text())
        assert receipt["previous_sha256"] == sha(previous)
        assert receipt["behavior_pick_entry_std_mm"] == receipt["next_pick_entry_std_mm"] == policy["pick_entry_std_mm"]
        previous = output / "policy.pt"
    development = run / "development_cases.json"
    driver.collect("candidate_dev", development, "eval", previous, range(5, 10), 4)
    driver.verified_inputs("candidate_dev", development)
