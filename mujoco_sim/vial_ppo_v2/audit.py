"""Offline reward-critic proposal for the fixed v1 development trajectories.

Compare only rewards on identical observations. Counterfactual requests must
reproduce the same commanded path through v1's filter and travel limits.
"""
import argparse
import json
from pathlib import Path

import numpy as np


CASES = {
    "empty": "pilot_eval/step_010",
    "grip_only": "filtered_eval/step_000",
    "partial": "filtered_eval/step_010",
    "hold_timeout": "resume_eval/step_015",
    "complete": "resume_eval/step_018",
    "minus_x": "offsets/xm/step_018",
    "brush": "offsets/ym/step_018",
    "collision": "replay_collision/recorded",
    "physical_lift": "replay_success/recorded",
    "coarse_view": "common/policy",
    "near_view": "common_near/policy",
}


def evaluate(path, variant="recorded"):
    report = json.loads((path/"report.json").read_text())
    spec = report["env"]
    assert spec["tips"] == "slim"
    with np.load(path/"states.npz") as data:
        z = data["command_pose"][:, 2]
        action, pieces = data["action"], data["pieces"]
        judge, offset, lift = data["judge"], data["xyz_error_mm"], data["lift_mm"]
    grip = judge[:, 1]
    hold = judge[:, 2] > 0
    held = int(judge[-1, 2])
    assert held == report["hold_ticks"]
    alpha = spec.get("z_alpha", 1.)
    scale = spec["axis_scale"][2]
    velocity = np.empty(len(z), dtype=action.dtype)
    prev = 0.
    for i in range(len(z)):
        if hold[i] and variant == "coast":
            action[i, 2] = 0.
        if hold[i] and variant == "brake":
            action[i, 2] = max(-1., -(1-alpha)*prev/alpha)
        prev += alpha * (float(action[i, 2])-prev)
        velocity[i] = prev
    requested = velocity.astype(float)*scale
    old = np.r_[0., z[:-1]]
    applied = np.clip(old+requested, spec["low"][2], spec["high"][2])
    np.testing.assert_allclose(applied, z, rtol=0., atol=1e-12)
    rejected = abs(requested - (z-old))
    delta = np.diff(action.astype(float), axis=0, prepend=np.zeros((1, 6)))
    pieces[:, 12] = -.002*((delta**2).mean(1)+(action**2).mean(1))
    original = pieces.sum(1)
    if variant == "recorded":
        np.testing.assert_allclose(original.sum(), report["reward"], atol=1e-7)
    # All cases start at the intended grasp depth. For earlier policy
    # handovers the empty-rise term needs a reference to the initial height.
    empty = np.clip(offset[:, 2]/2, 0., 1.)*(1-grip)
    remaining = 1-grip*np.clip(lift/36, 0., 1.)
    candidate = (pieces[:, :15].sum(1)
                 - np.diff(np.maximum.accumulate(empty), prepend=0.)
                 - .025*remaining - .02*rejected/scale
                 - .5*abs(velocity)*hold)
    gamma = .995**np.arange(len(z))
    return dict(source=path.name, variant=variant, verdict=report["reason"],
                grip=bool(grip.any()), hold_ticks=held, peak_lift_mm=report["peak_lift_mm"],
                side_ticks=report["side_ticks"], lower_cap_steps=int(sum(z == spec["low"][2])),
                hold_request_mm=float(1000*requested[hold].sum()),
                hold_rejected_mm=float(1000*rejected[hold].sum()),
                max_command_difference_m=float(abs(applied-z).max()),
                recorded_formula=float(original.sum()), proposed_formula=float(candidate.sum()),
                recorded_discounted=float(gamma@original), proposed_discounted=float(gamma@candidate),
                filtered_empty_cost=float(.12*empty.sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips", choices=["slim"], required=True)
    p.add_argument("--v1", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    records = {name: evaluate(args.v1/path) for name, path in CASES.items()}
    for variant in ("coast", "brake"):
        records[variant] = evaluate(args.v1/CASES["complete"], variant)
    assert records["brake"]["proposed_formula"] > records["coast"]["proposed_formula"]
    assert records["coast"]["proposed_formula"] > records["complete"]["proposed_formula"]
    assert (records["complete"]["proposed_formula"] > records["hold_timeout"]["proposed_formula"]
            > records["grip_only"]["proposed_formula"] > records["empty"]["proposed_formula"]
            > records["collision"]["proposed_formula"])
    with args.out.open("x") as f:
        json.dump({"v1_cases": CASES, "scores": records}, f, indent=2, allow_nan=False)
    for name, row in records.items():
        print(name, row["verdict"], *(round(row[k], 6) for k in (
            "hold_rejected_mm", "recorded_formula", "proposed_formula", "proposed_discounted")))
