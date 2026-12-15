"""Audit a deterministic policy command recording with the original scalar judge."""

import argparse
import json
from pathlib import Path

import numpy as np

from mj_station.run import save
from vial_pick_v2.bridge import Start
from vial_pick_v2.sweep import settings
from vial_robust.trial import Trial
from .physics import Prepare


def audit(path, tips):
    report = json.loads((path/"report.json").read_text())
    spec = report["env"]
    assert tips == spec["tips"] and report["mode"] == "Deterministic"
    log = np.load(path/"states.npz")
    commands = log["cmds"]
    judge = log["judge"][-1]
    first, hold_at = map(int, judge[7:9])
    assert len(commands) == report["length"] and (log["ticks"] == 24).all()
    assert hold_at == 24*(1+np.flatnonzero(log["command_pose"][:, 2] >= spec["high"][2])[0])
    cfg = settings(dict(source="AF5", destination="BF6", lift_samples=6,
                        pick_mm=spec["offset_mm"]), path, tips)
    world = Start(cfg)
    if "measurements" in spec:
        from .common import NearApproach, SurveyApproach
        prep = (NearApproach if "local_cap_mm" in spec["measurements"] else SurveyApproach)(world)
    else:
        prep = Prepare(world)
    setup = prep.run("AF5", "BF6", until="pickup")
    assert setup["success"] and setup["initial_supported"] == 199
    assert world.model_key == spec["dynamics"] and world.ticks == spec["prelude_ticks"]
    checks = prep.checks
    probe = Trial(world)
    probe.record, probe.phase = False, "policy"
    prelude = world.ticks
    measured = []

    def monitor():
        tick = world.ticks - prelude - 1
        checks.inventory()
        if tick >= first:
            checks.retained("lift" if tick < hold_at else "hold")
        c = world.contacts
        measured.append([*c.loads, c.floor_n, world.relative(world.src)[0][2],
                         *world.ends_in_jaw().ravel(),
                         int(any(hit["last_step"] == world.ticks for hit in probe.hits.values()))])

    poses = []
    for group in commands:
        for action in group:
            world.command(action[:6], action[6], monitor)
        poses.append(world.data.qpos.copy())
    measured = np.array(measured)
    native = log["solves"].reshape(-1, 16)
    np.testing.assert_array_equal(poses, log["qpos"])
    np.testing.assert_array_equal(measured[:, :3], native[:, 1:4])
    np.testing.assert_array_equal(measured[:, 10], native[:, 12] > 0)
    geometry_error = np.abs(measured[:, 3:10]-native[:, 4:11]).max()
    drift_error = abs(checks.max_drift*1000-report["drift_mm"])
    np.testing.assert_allclose(geometry_error, 0, atol=1e-12)
    np.testing.assert_allclose(drift_error, 0, atol=1e-12)
    held = len(measured)-hold_at
    assert held == report["hold_ticks"] == judge[2]
    assert held == 360 or (len(commands) == spec["horizon"] and held < 360)
    verdict = "strict" if held == 360 else "timeout"
    assert verdict == report["reason"]
    return dict(recording=str(path), tips=tips, offset_mm=spec["offset_mm"],
                initial_supported=setup["initial_supported"], first_loaded_index=first,
                first_hold_index=hold_at, policy_ticks=len(measured), hold_ticks=held,
                pose_samples=len(poses), exact_qpos=True, exact_pad_floor=True,
                exact_side_ticks=True, geometry_error_m=geometry_error, drift_error_mm=drift_error,
                min_pad_N=checks.min_load, max_drift_mm=1000*checks.max_drift,
                min_hold_clearance_mm=1000*measured[hold_at:, 3].min(),
                side_ticks=int(measured[:, 10].sum()), contacts=probe.hits, verdict=verdict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tips", required=True, choices=["slim"])
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = audit(args.recording, args.tips)
    if args.output.exists():
        raise FileExistsError(args.output)
    save(args.output, result)
    print(args.output, result["verdict"], result["hold_ticks"], result["max_drift_mm"])
