"""Follow a previously recorded strict tube-divider stop in a separate diagnostic."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from mj_station.run import save
from mj_station.station import Stop
from vial_task.model import inputs
from .trial import World, Trial


class FollowTouch:
    """Complete only interrupted force observations. Never modify the contact solve."""
    def __init__(self, job, reference):
        self.s = job.s
        self.dividers = job.dividers
        self.read = job.reader
        self.ref = reference
        self.steps = set()

    def __call__(self, data):
        try:
            self.read(data)
            return
        except Stop as exc:
            if not (str(exc).startswith("negative_separation:Box_") and "_Dividers_" in str(exc)):
                raise
            if not self.steps and (self.s.ticks != self.ref["steps"] or str(exc) != self.ref["failure"]):
                raise ValueError("First stop does not match the preserved strict run") from exc

        # The strict reader already checked all robot/environment pairs and
        # solver warnings. It may have stopped partway through target contacts.
        self.steps.add(self.s.ticks)
        c = self.s.contacts
        c.loads.fill(0)
        c.floor, c.floor_n, c.finger_touch = None, 0., False
        a, b = data.contact.geom.T
        for k in np.flatnonzero(c.payload[a] | c.payload[b]):
            other = b[k] if c.payload[a[k]] else a[k]
            if c.fingers[other]:
                c.finger_touch = True
                if c.pad[other]:
                    mj.mj_contactForce(self.s.model, data, k, c.force)
                    c.loads[c.pad[other]-1] += c.force[0]
                continue
            if c.robot[other]:
                raise Stop(f"unexpected_grip:{c.names[other]}")
            distance = float(data.contact.dist[k])
            c.worst = min(c.worst, distance)
            if distance < 0 and not self.dividers[other]:
                raise Stop(f"negative_separation:{c.names[other]}")
            if self.s.model.geom_bodyid[other] > c.target:
                raise Stop(f"neighbor_contact:{c.names[other]}")
            if other in c.floors:
                mj.mj_contactForce(self.s.model, data, k, c.force)
                if c.force[0] > 0:
                    c.floor, c.floor_n = c.floors[other], c.force[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tips", required=True, choices=["slim"])
    parser.add_argument("case", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    folder = args.case / "result"
    ref = json.loads((folder/"report.json").read_text())
    if (ref["success"] or "_Dividers_" not in ref["failure"] or ref["tips"] != args.tips
            or ref["inputs"] != inputs(args.tips) or ref["until"] != "place"):
        raise ValueError("Use a matching full-horizon strict tube-divider failure")
    settings = dict(fit_mm=None, seed=0, insert_samples=None, release_mm=None) | ref["settings"]
    s = World(argparse.Namespace(**settings))
    if s.model_key != ref["model_key"]:
        raise ValueError("Physics model changed")
    job = Trial(s)
    job.reader = follow = FollowTouch(job, ref)
    result = job.run(ref["source"], ref["destination"], record=True)
    before = json.loads((folder/"trace.json").read_text())
    for i, row in enumerate(before):
        if row["step"] < ref["steps"]:
            for key, val in row.items():
                np.testing.assert_equal(val, job.trace[i][key])
    if not follow.steps:
        raise ValueError("Strict stop not reproduced")
    result["diagnostic_finished"] = result.pop("success")
    result.update(strict_success=False, original_case=args.case.name,
                  strict_failure=ref["failure"], strict_step=ref["steps"],
                  strict_digest=sha256((folder/"report.json").read_bytes()).hexdigest(),
                  divider_negative_ticks=len(follow.steps), contacts=job.hits,
                  final_pose=job.checks.target())
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out/"diagnostic.json", result)
    save(args.out/"trace.json", job.trace)
    np.savez_compressed(args.out/"states.npz", qpos=job.frames, actions=job.actions, last=job.pre_step)
    print(args.case.name, result["phase"], result["steps"], result.get("failure", "completed without credit"),
          result["divider_negative_ticks"], flush=True)


if __name__ == "__main__":
    main()
