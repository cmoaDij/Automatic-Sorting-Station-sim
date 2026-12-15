"""Replay one scripted scalar control through the native Pick monitor."""

import argparse
from copy import copy
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from mj_station.run import save
from .physics import FAULTS, TICK, Physics


def replay(case, root, out, tips):
    ref = root / case
    result = json.loads((ref/"report.json").read_text())
    trace = json.loads((ref/"trace.json").read_text())
    states = np.load(ref/"states.npz")
    assert result["tips"] == tips and result["control_passed"]
    p = Physics(1, tips, 128, offset=result["settings"]["pick_mm"])
    s = p.start
    events = result["events"]
    start = events["pause"]["step"]
    assert s.ticks == start
    positive = result["stages"]["pickup"]
    end = events["hold"]["step"] if positive else result["steps"]
    lift_end = events["lift"]["step"] if positive else end
    actions = states["actions"][start//6:(end+5)//6]
    # Pad the last group with stationary commands. Positive controls have 183
    # pre-hold commands and need a 184th to align the request at a group edge.
    actions = np.pad(actions, ((0, -len(actions) % 4), (0, 0)), mode="edge")
    for index in range(0, len(actions), 4):
        hold = np.array([start + 6*index >= lift_end], dtype=np.int32)
        p.advance(actions[None, index:index+4], hold)
        if p.j[0, 5] or p.j[0, 6]:
            break

    j = p.j[0]
    stop = int(j[4]) + start
    rows = p.trace[0, :int(j[4])]
    # Scalar recordings store qpos before integration, matching the solved
    # transforms and forces for that tick. Reconstruct jaw coordinates only.
    s = copy(p.start)
    s.data = mj.MjData(s.model)
    errors = []
    for frame, sample in zip(states["qpos"], trace, strict=True):
        step = sample["step"]
        if not start < step <= min(end, stop) or (j[5] and step == stop):
            continue
        s.data.qpos[:] = frame
        mj.mj_kinematics(s.model, s.data)
        reference = np.r_[sample["pad_n"], sample["floor_n"], s.ends_in_jaw().ravel()]
        tick = rows[step-start-1]
        errors.append(np.abs(np.r_[tick[1:4], tick[5:11]] - reference))
    error = np.max(errors, axis=0)
    hits = np.flatnonzero(rows[:, TICK.index("contact_mask")])
    expected = result["contacts"]
    expected_steps = [e["first"]["step"] for e in expected.values()]
    hit_steps = (hits + start + 1).tolist()
    fault = FAULTS[int(j[5])]
    shift = int(j[8]) + start - lift_end if positive else 0
    verdict = (bool(j[6]) == positive and stop == end + shift
               and fault == result.get("failure", "ok").split(":")[0]
               and (not positive or (shift == 6 and j[2] == 360)))
    record = dict(case=case, tips=tips, scripted=True, scalar_tick=end, native_tick=stop,
                  handover_tick=start, hold_shift_ticks=shift, native_hold_ticks=int(j[2]),
                  strict_pick_success=bool(j[6]), fault=fault, native_side_ticks=hit_steps,
                  scalar_first_contacts=expected_steps, matched_samples=len(errors),
                  max_abs_pad_N=error[:2].max(), max_abs_floor_N=error[2],
                  max_abs_endpoints_m=error[3:].max(), verdict_match=bool(verdict),
                  side_match=hit_steps == expected_steps)
    save(out/"report.json", record)
    np.savez_compressed(out/"ticks.npz", fields=TICK, ticks=rows, judge=j)
    print(json.dumps(record), flush=True)
    assert verdict and record["side_match"]
    np.testing.assert_allclose(error, 0., rtol=0., atol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tips", required=True, choices=["slim"])
    parser.add_argument("case", choices=["normal", "wrong", "touch", "collision"])
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    dest = a.output/a.case
    dest.mkdir(parents=True)
    replay(a.case, a.reference, dest, a.tips)
