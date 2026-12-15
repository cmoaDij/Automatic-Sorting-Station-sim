"""Replay recorded Pick inputs on CPU. Input interventions never step a simulator."""
import argparse
import json
from os.path import relpath
from pathlib import Path

import numpy as np
import torch


@torch.inference_mode()
def replay(actor, record):
    hidden = torch.zeros(1, 128)
    outputs = []
    for rgb, crop, addr in zip(record["rgb"], record["crop"], record["addr"], strict=True):
        act, hidden = actor(torch.from_numpy(rgb[None]), torch.from_numpy(crop[None]),
                            torch.from_numpy(addr[None]), hidden)
        outputs.append((act, hidden))
    return tuple(torch.cat(col).numpy() for col in zip(*outputs))


def measure(actor, path, tips):
    report = json.loads((path / "report.json").read_text())
    assert report["mode"] == "Deterministic" and report["env"]["tips"] == tips
    with np.load(path / "states.npz") as data:
        record = {k: data[k] for k in ("rgb", "crop", "addr", "qpos", "judge", "solves")}
        target = data["action"]
        lost = ~np.isfinite(data["uv"]).all(axis=1)
    np.testing.assert_array_equal(lost, ~record["crop"].any(axis=(1, 2, 3)))
    addresses = np.unique(record["addr"], axis=0).tolist()
    action, memory = replay(actor, record)
    poisoned = {k: np.full_like(record[k], np.nan) for k in ("qpos", "judge", "solves")}
    check, state = replay(actor, record | poisoned)
    np.testing.assert_array_equal(action, check)
    np.testing.assert_array_equal(memory, state)
    err = np.abs(action - target)
    result = dict(frames=len(action), address_codes=addresses, missing_crop_frames=int(lost.sum()),
                  max_abs_error=float(err.max()), mean_abs_error=float(err.mean()),
                  missing_crop_max_abs_error=float(err[lost].max()) if lost.any() else None,
                  poisoned_action_delta=float(np.abs(check - action).max()),
                  poisoned_memory_delta=float(np.abs(state - memory).max()))
    frozen = {k: np.repeat(record[k][:1], len(action), axis=0) for k in ("rgb", "crop")}
    for name, changes in {
        "frozen": frozen,
        "crop_missing": {"crop": np.zeros_like(record["crop"])},
        "swapped_addresses": {"addr": np.roll(record["addr"], 3, axis=1)},
    }.items():
        test, _ = replay(actor, record | changes)
        delta = np.abs(test - action)
        result[name] = dict(max_abs_delta=float(delta.max()), mean_abs_delta=float(delta.mean()),
                            mean_abs_by_axis=delta.mean(0).tolist())
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips", choices=["slim"], required=True)
    p.add_argument("--actor", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("episodes", type=Path, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    actor = torch.jit.load(str(args.actor), map_location="cpu").eval()
    rows = {relpath(d, args.out.parent): measure(actor, d, args.tips) for d in args.episodes}
    result = dict(actor=relpath(args.actor, args.out.parent), schema=str(actor.forward.schema),
                  scope="Recorded inputs only. Reset GRU at episode start. Deltas in normalized action units.",
                  frames=sum(r["frames"] for r in rows.values()),
                  missing_crop_frames=sum(r["missing_crop_frames"] for r in rows.values()),
                  max_abs_error=max(r["max_abs_error"] for r in rows.values()), episodes=rows)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
