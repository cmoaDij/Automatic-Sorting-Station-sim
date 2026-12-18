"""Privileged multi-order controller and continuous per-tick evidence writer."""

import os
import subprocess
from time import perf_counter, time_ns

import numpy as np
import orjson
import psutil
from evidence import (
    LOADED,
    Judge,
    Measurements,
    Reject,
    contact_data,
    json_file,
    json_text,
)
from guides import Guides
from m2_contact_motion import centered_efforts
from m2_jaw import smooth_fraction
from m2_layout import RESTING_GAP_M
from m2_physics import CONTROL_HZ, PHYSICS_HZ
from m2_retention import MIN_FINGER_NORMAL_N
from m2_startup import STEPS
from rig import SUBSTEPS, matrices
from trajectory import OPEN, align_flange, approach, cartesian, vertical

OBS_STRIDE = PHYSICS_HZ // 30


def memory():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpu = sum(int(row.split(",")[1]) for row in output.splitlines() if int(row.split(",")[0]) == os.getpid())
    snapshot = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-gpu=utilization.gpu,utilization.memory,clocks.sm,power.draw",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    util, memory_util, clock, watts = map(float, snapshot.split(","))
    return {
        "gpu_util_pct": util,
        "gpu_memory_util_pct": memory_util,
        "gpu_clock_MHz": clock,
        "gpu_power_W": watts,
        "cpu_rss_MiB": psutil.Process().memory_info().rss / 2**20,
        "gpu_process_MiB": gpu,
    }


def as_list(a):
    return a.tolist()


class Cutoff(Exception):
    """Exit after a requested diagnostic phase or observation."""


class Transfer:
    def __init__(self, rig, args, reference, recorder=None):
        self.recorder = recorder
        self.rig, self.args, self.plan = rig, args, rig.plan
        self.judges = [Judge(rig, reference, i) for i in range(rig.n)]
        self.guides = Guides(self.judges)
        self.command = np.column_stack(
            (self.plan.initial, np.full(rig.n, self.plan.squeeze(self.plan.clamp_start)))
        )
        self.phase = "reset"
        self.last_sliders = rig.q[:, 0, -2:]
        self.slider_limits = rig.config["effort"][:, 0, -2:]
        self.samples = []
        self.report = {
            "seed": args.seed,
            "orders": self.plan.pairs,
            "controller": "Privileged IK and contact baseline",
            "start": args.start,
            "physics_hz": PHYSICS_HZ,
            "control_hz": CONTROL_HZ,
            "observation_hz": 30,
            "control_commands": 0,
            "initial_supported": rig.config["settled_support"],
            "control": args.control,
            "slider_mass_kg": rig.slider_mass,
            "until": args.until,
            "envs": rig.n,
            "success": False,
            "events": {},
            "memory": {"after_reset": memory()},
            "lanes": [j.summary for j in self.judges],
        }

    def sample(self, action):
        rig = self.rig
        rig.advance()
        start = perf_counter()
        contact = contact_data(rig)
        rig.clock["contact_s"] += perf_counter() - start
        start = perf_counter()
        measurements = Measurements(rig, contact, self.guides, self.phase)
        self.samples = [
            j.measure(self.phase, measurements, a) for j, a in zip(self.judges, action, strict=True)
        ]
        rig.clock["measure_s"] += perf_counter() - start
        start = perf_counter()
        for row, limits in zip(self.samples, self.slider_limits, strict=True):
            row["slider_limits_N"] = limits
            # Promote f32 values through tolist, preserving the exact numbers
            # in the original v1 JSON after parsing.
            self.trace.write(orjson.dumps(row, default=as_list, option=orjson.OPT_APPEND_NEWLINE))
        rig.clock["log_s"] += perf_counter() - start
        for j, row in zip(self.judges, self.samples, strict=True):
            try:
                j.check(row)
            except Reject:
                self.report["failed_lane"] = j.lane
                raise
        # Match the source dwell clock. The twentieth load measurement must
        # include the final solve, even if the camera started between samples.
        if self.phase == "dwell" and (rig.step - self.dwell_start) % OBS_STRIDE == 0:
            forces, _ = rig.floor_reactions(rig.previous_box)
            for judge, row, loads in zip(
                self.judges,
                self.samples,
                np.reshape(forces, (rig.n, -1)),
                strict=True,
            ):
                print(json_text(judge.inventory(row, loads)), file=self.inventory)
        if (rig.step - STEPS) % OBS_STRIDE == 0:
            if self.recorder:
                self.recorder.render(self.phase)
            print(
                json_text(dict(phase=self.phase, **rig.snapshot())),
                file=self.observations,
            )
        if self.args.until == "contact" and any(s["finger_points"] for s in self.samples):
            raise Cutoff

    def execute(self, phase, targets):
        self.phase = phase
        start = perf_counter()
        first = self.rig.step + 1
        physics_start = self.rig.clock["physics_s"]
        for goal in targets:
            self.report["control_commands"] += 1
            delta = goal - self.command
            if not np.isfinite(goal).all():
                raise Reject("nonfinite_command")
            if np.any(np.abs(delta[:, :6]) * CONTROL_HZ > self.plan.speed):
                raise Reject("joint_speed_command")
            # Estimate slider velocity over a whole 120 Hz command. Equal
            # saturated efforts otherwise leave the midpoint free to drift.
            sliders = self.rig.q[:, 0, -2:]
            if self.args.control == "centered" and phase in LOADED:
                velocity = (sliders - self.last_sliders) * CONTROL_HZ
                loads = [
                    centered_efforts(self.args.slider_n, q, v, self.rig.slider_mass)
                    for q, v in zip(sliders, velocity, strict=True)
                ]
                self.slider_limits = self.rig.slider_effort(loads)
            self.last_sliders = sliders
            for i in range(1, SUBSTEPS + 1):
                action = self.command + delta * (i / SUBSTEPS)
                self.rig.drive(action[:, :6], action[:, 6])
                self.sample(action)
            self.command = goal
        self.trace.flush()
        last = self.samples[0]
        self.report["events"][phase] = {
            "end_ns": time_ns(),
            "first_step": first,
            "step": self.rig.step,
            "wall_s": perf_counter() - start,
            "physics_s": self.rig.clock["physics_s"] - physics_start,
            "samples": self.samples,
        }
        print(
            "END",
            phase,
            self.rig.step,
            "pad",
            last["pad_N"],
            "slot_mm",
            last["tube_base_in_slot_mm"],
            "floor_N",
            last["foot_N"],
            "seconds",
            round(perf_counter() - self.begin, 3),
        )
        if phase in {"close", "hold", "brake", "support", "settle_out"}:
            self.report["memory"][phase] = memory()

    def move(self, phase, path):
        def actions():
            for q in path:
                cmd = self.command.copy()
                cmd[:, :6] = q
                yield cmd

        self.execute(phase, actions())

    def hold(self, phase, count):
        self.execute(phase, [self.command] * count)

    def width(self, phase, end, count, skip=0):
        start = self.command.copy()

        def actions():
            origin = OPEN if skip else start[:, 6]
            for i in range(skip + 1, count + 1):
                goal = start.copy()
                goal[:, 6] = origin + (end - origin) * smooth_fraction(i / count)
                yield goal

        self.execute(phase, actions())

    def pickup(self):
        p = self.plan
        if self.args.start == "survey":
            self.hold("survey", 15)
            if self.args.until == "survey":
                raise Cutoff
            self.move("approach", approach(p))
        if self.args.start != "grasp":
            self.hold("settle", 15)
            if any(s["floor_normal_N"] <= 0 for s in self.samples):
                raise Reject("source_not_supported")
            if self.args.until == "approach":
                raise Cutoff
            self.move("descent", vertical(p, 0.024, 0.0, 48, p.pregrasp))
            self.hold("pause", 15)
        if self.args.until == "descent":
            raise Cutoff
        self.slider_limits = self.rig.slider_effort(self.args.slider_n)
        self.report["slider_limits_N"] = self.slider_limits
        self.width(
            "clamp",
            OPEN if self.args.control == "no-close" else p.close,
            60,
            p.clamp_start,
        )
        if self.args.until != "clamp":
            self.hold("close", 4 if self.args.until == "liftoff" else 15)
        if any(s["pad_N"].min() < MIN_FINGER_NORMAL_N for s in self.samples):
            raise Reject("no_bilateral_grip")
        if self.args.until in {"close", "clamp", "contact"}:
            raise Cutoff
        z = np.array([s["tube_base_in_slot_mm"][2] for s in self.samples])
        extraction = vertical(p, 0.0, 0.036, 72, p.grasp)
        if self.args.until == "liftoff":
            self.move("lift", extraction[:8])
            if any(s["floor_normal_N"] > 0 for s in self.samples):
                raise Reject("floor_still_loaded")
            raise Cutoff
        self.move("lift", extraction)
        self.hold("hold", CONTROL_HZ // 2)
        for j, row, initial in zip(self.judges, self.samples, z, strict=True):
            j.summary["lift_mm"] = row["tube_base_in_slot_mm"][2] - initial
            if j.summary["hold_ticks"] != PHYSICS_HZ // 2:
                raise Reject("incomplete_hold")

    def translate(self, phase, delta, feed):
        goals = np.array([self.plan.model.flange(q) for q in self.command[:, :6]])
        goals[:, :3, 3] += delta
        self.move(phase, cartesian(self.plan, self.command[:, :6], goals, feed))

    def align(self, phase, height, feed):
        goals = []
        heights = np.broadcast_to(height, (self.rig.n,))
        for lane, j in enumerate(self.judges):
            mouth, box = j.mouth(j.dst)
            tube = matrices(self.rig.vials[lane, 0])
            goals.append(
                align_flange(
                    self.rig.flange[lane],
                    tube[:3, 3],
                    tube[:3, 2],
                    mouth,
                    box[:, 2],
                    heights[lane],
                )
            )
        self.move(phase, cartesian(self.plan, self.command[:, :6], goals, feed))

    def carry(self):
        extra = 0.056672 - 0.036  # Measured rise minus the stock extraction
        self.translate("rise", [0.0, 0.0, extra], 0.05)
        deltas = []
        for lane, j in enumerate(self.judges):
            mouth, box = j.mouth(j.dst)
            goal = mouth + box[:, 2] * (0.036 - j.depth[j.src[0]] + extra)
            deltas.append(goal - self.rig.vials[lane, 0, :3])
        self.translate("travel", np.array(deltas), 0.051999)
        self.hold("brake", 15)
        for j, row in zip(self.judges, self.samples, strict=True):
            base = row["tube_base_in_slot_mm"]
            j.summary["carry_xy_error_mm"] = np.linalg.norm(base[:2])
            if np.abs(base[:2]).max() >= 1000 * j.half or base[2] <= 0 or row["foot_N"].any():
                raise Reject("not_above_destination")

    def seat(self):
        depth = np.array([j.depth[j.dst[0]] for j in self.judges])
        self.align("entry", 0.003, 0.06)
        self.hold("align", 15)
        self.align("insert", -depth + 0.001, 0.04252)
        self.hold("fine", 15)
        self.align("seat", -depth + RESTING_GAP_M, 0.004)
        self.hold("support", 15)
        for j, row in zip(self.judges, self.samples, strict=True):
            j.support(row)
            j.summary["before_release"] = {
                key: row[key]
                for key in (
                    "step",
                    "gap_um",
                    "tube_base_in_slot_mm",
                    "floor_normal_N",
                    "pad_N",
                    "immersed_wall_clearance_mm",
                )
            }

    def place(self):
        self.slider_limits = self.rig.slider_effort(self.args.slider_n)
        self.width("opening", OPEN, 30)
        for j, row in zip(self.judges, self.samples, strict=True):
            j.release(row)
        self.translate("withdraw", [0.0, 0.0, 0.024], 0.09)
        self.hold("settle_out", 30)
        self.dwell_start = self.rig.step
        with (self.args.output / "inventory.jsonl").open("x", buffering=1) as self.inventory:
            self.hold("dwell", 20 * (CONTROL_HZ // 30))
        for j in self.judges:
            j.finish()

    def run(self):
        self.rig.clock.update(measure_s=0.0, log_s=0.0, contact_s=0.0)
        self.report["clock_before_motion"] = self.rig.clock.copy()
        self.begin = perf_counter()
        self.report["motion_start_ns"] = time_ns()
        out = self.args.output
        with (
            (out / "ticks.jsonl").open("xb", buffering=1024 * 1024) as self.trace,
            (out / "observations.jsonl").open("x", buffering=1) as self.observations,
        ):
            try:
                if self.recorder:
                    self.recorder.render("reset")
                self.pickup()
                self.report["pickup_complete"] = True
                if self.args.until != "pickup":
                    self.carry()
                    if self.args.until == "carry":
                        raise Cutoff
                    self.seat()
                    if self.args.until == "seat":
                        raise Cutoff
                    self.place()
                    self.report["transfer_complete"] = True
                self.report["success"] = self.report.get("transfer_complete", False)
                self.report["status"] = "completed"
            except Cutoff:
                self.report["status"] = "phase_cutoff"
            except Reject as error:
                self.report.update(status="rejected", reason=str(error))
                raise
            finally:
                self.trace.flush()
                self.report.update(
                    phase=self.phase,
                    step=self.rig.step,
                    last=self.samples,
                    task_wall_s=perf_counter() - self.begin,
                    motion_end_ns=time_ns(),
                    clock=self.rig.clock,
                    buffers=self.rig.capacity.buffers,
                )
                self.report["memory"]["end"] = memory()
                json_file(out / "result.json", self.report)
