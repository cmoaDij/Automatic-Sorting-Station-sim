"""Full-rack V9 mechanical reference. Stop after lift and hold. No hardware I/O."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

import mujoco as mj
import numpy as np
from cell import ADDRESSES, ENTRY, SPEC, FullRacks
from common import ROOT
from contact import layers, snapshot
from m2_retention import MIN_FINGER_NORMAL_N
from mj_station.station import Stop
from vial_task.transfer import Transfer


class Pick(Transfer):
    target_mm = SPEC["close_mm"]

    def monitor(self):
        super().monitor()
        s = self.s
        if not np.isfinite(s.data.qpos[: s.zero + 7]).all():
            raise Stop("nonfinite_state")
        if s.contacts.finger_touch and s.rigid[s.data.contact.geom].any():
            raise Stop("rigid_finger_contact")

    def pickup(self):
        # Keep the station's existing longitudinal retention criterion independent
        # of the (zero) added material thickness.
        self.checks.max_motion_mm = 0.40
        s = self.s
        start = s.data.ctrl[:6].copy()
        path = self.plan["descent"]
        diff = path[0] - start
        n = max(30, int(np.ceil(180 * np.max(abs(diff) / self.motion.arm.speed))))
        self.drive(
            "approach",
            (
                (start + diff * t * t * (3 - 2 * t), ENTRY)
                for t in np.arange(1, n + 1) / n
            ),
        )
        self.wait("settle", 16)
        if s.contacts.floor != s.src[0]:
            raise Stop("source_not_supported")
        self.follow("descent", path)
        self.wait("pause", 16)
        self.entry = snapshot(s, s.geometry, mj)
        self.grip("clamp", self.target_mm * 0.001, 60)
        self.wait("close", 15)
        self.ctrl_mm = (s.data.ctrl[6] - s.data.ctrl[7]) * 1000
        self.slide_mm = (s.data.qpos[6] - s.data.qpos[7]) * 1000
        if min(s.contacts.loads) < MIN_FINGER_NORMAL_N:
            raise Stop("no_bilateral_grip")
        z = s.relative(s.src)[0][2]
        self.follow(
            "lift", self.motion.move(np.array([0.0, 0.0, 36.0]) * 0.001, 30 * 0.001)
        )
        self.wait("hold", 60)
        self.result["lift_mm"] = 1000 * (s.relative(s.src)[0][2] - z)
        if s.relative(s.src)[0][2] <= 0:
            raise Stop("bottom_below_dividers")
        self.held = snapshot(s, s.geometry, mj)


def init():
    global env
    env = FullRacks()


def run(source):
    # The other address is a bookkeeping parameter. No vial is removed at reset.
    peer = ("A" if source[0] == "B" else "B") + source[1:]
    pick = Pick(env)
    r = pick.run(source, peer, until="pickup")
    assert len(env.order) == 200 and env.order[0] == source
    entry = getattr(pick, "entry", {})
    result = dict(
        source=source,
        success=bool(r["success"]),
        failure=r.get("failure", ""),
        stage=r["phase"],
        warning_count=int(sum(r["warnings"])),
        steps=r["steps"],
        min_jaw_N=float(min(r["min_pad_n"]))
        if r.get("min_pad_n") is not None
        else None,
        initial_supported=r.get("initial_supported"),
        lift_mm=r.get("lift_mm"),
        max_drift_mm=r.get("max_grip_drift_mm"),
        tip_mm=entry.get("tip_mm"),
        above_mouth_mm=entry.get("above_mouth_mm"),
        **dict.fromkeys(layers([])),
    )
    if r["success"]:
        assert r["initial_supported"] == 200 and r["phase"] == "hold"
        assert (
            r["max_grip_drift_mm"] <= 0.4 and min(r["min_pad_n"]) >= MIN_FINGER_NORMAL_N
        )
        result.update(layers(pick.held["points"]))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "slots", nargs="*", help="Space-separated slot names. Omit with --all."
    )
    parser.add_argument(
        "--all", action="store_true", help="Check both full racks, one reset per slot."
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.all == bool(args.slots):
        parser.error("Choose --all or a list of slots.")
    slots = ADDRESSES if args.all else [s.upper() for s in args.slots]
    if len(set(slots)) != len(slots) or not set(slots).issubset(ADDRESSES):
        parser.error(
            "Expected distinct rack A/B addresses with rows ABCDEFGHJK and columns 1-10."
        )
    if args.workers == 1:
        init()
        rows = [run(s) for s in slots]
    else:
        with ProcessPoolExecutor(
            args.workers, mp_context=get_context("spawn"), initializer=init
        ) as pool:
            rows = list(pool.map(run, slots))
    if args.all:
        out = ROOT / "work/loaded.csv"
        out.parent.mkdir(exist_ok=True)
        with out.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for row in rows:
        if not args.all or not row["success"]:
            print(json.dumps(row, allow_nan=False))
    print(sum(r["success"] for r in rows), "/", len(slots), "held for 0.5 s")
    if not all(row["success"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
