"""Scripted A/F5 to B/F6 judge controls. Never used for PPO training or scoring."""

import argparse
from hashlib import sha256
from pathlib import Path

import mujoco as mj
import numpy as np

from mj_station.run import save
from vial_pick_v2.bridge import Order, Start
from vial_pick_v2.motion import Pickup
from vial_pick_v2.sweep import settings
from vial_task.model import inputs
from vial_task.transfer import Transfer


class Probe(Pickup):
    """Keep the original contact reader, retention, support and inventory checks."""

    def pickup(self):
        # The v2 common-view reset places only the robot at the observation pose.
        # Use nominal geometry for this scripted control, with no RGB inference.
        self.result["at_reset"] = self.sample()
        Order.move_joints(self, "approach", self.plan["descent"][0])
        Transfer.pickup(self)

    def wait(self, phase, commands):
        super().wait(phase, commands)
        if phase == "fine" and self.s.cfg.case == "early":
            # The last millimetre of seating has not yet been commanded.
            self.result["release_request"] = self.checks.target()
            self.result["request_tick"] = self.s.ticks
            self.release()
            raise AssertionError("Unsupported release was accepted")


def expected(case, result):
    fault = result.get("failure", "")
    hits = result["contacts"]
    if case == "wrong":
        return fault.startswith("robot_contact:") and "robot_neighbor" in hits
    if case == "collision":
        return fault.startswith("negative_separation:") and "tube_divider" in hits
    if case == "touch":
        return (result["success"] and "tube_divider" in hits
                and hits["tube_divider"]["deepest"]["distance_um"] >= 0)
    if case == "early":
        return fault == "target_not_supported" and result["steps"] == result["request_tick"]
    return (result["success"] and result["source_empty"] and result["final_supported"] == 199
            and result["terminal_samples"] == 20 and result["hold_ticks"] == 360)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips", required=True, choices=["slim"])
    p.add_argument("case", choices=["normal", "wrong", "touch", "collision", "early"])
    p.add_argument("root", type=Path)
    a = p.parse_args()
    out = a.root / a.case
    out.mkdir(parents=True)
    # Bias only the command. One full registered pitch aims at A/F6 instead.
    biases = dict(wrong=[12.545, 0.], touch=[0., .120], collision=[0., .150])
    case = dict(source="AF5", destination="BF6", case=a.case, lift_samples=6,
                pick_mm=biases.get(a.case, [0., 0.]))
    cfg = settings(case, out, a.tips)
    cfg.until = "place" if a.case in ("normal", "early") else "pickup"
    s = Start(cfg)
    job = Probe(s)
    job.hold = []
    r = job.run(cfg.source, cfg.destination, until=cfg.until, record=True)
    r.update(case=a.case, kind="privileged_scripted_control", contacts=job.hits,
             hold_ticks=len(job.hold), terminal_samples=len(job.checks.terminal),
             settings={k: v for k, v in vars(cfg).items() if k != "output"},
             inputs=inputs(a.tips), model_key=s.model_key, simulator=mj.__version__,
             tips=s.tips, stock=s.stock, physics_hz=s.hz, control_hz=120,
             observation_hz=30, probe_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    r["control_passed"] = not any(r["warnings"]) and expected(a.case, r)
    save(out/"report.json", r)
    save(out/"trace.json", job.trace)
    np.savez_compressed(out/"states.npz", qpos=job.frames, actions=job.actions, last=job.pre_step)
    print(a.case, r["steps"], r["phase"], r.get("failure", "pass"), list(job.hits),
          r["control_passed"], r["episode_wall_s"], flush=True)
    raise SystemExit(int(not r["control_passed"]))


if __name__ == "__main__":
    main()
