"""One continuous grasp, cross-rack carry, supported release and withdrawal."""

from time import perf_counter

import numpy as np

from m2_jaw import smooth_fraction
from m2_layout import RESTING_GAP_M
from m2_retention import MIN_FINGER_NORMAL_N
from mj_station.station import Stop
from .checks import Checks
from .environment import CONTROL_HZ, OBS_HZ
from .motion import Motion

STAGES = ("pickup", "carry", "seat", "release", "place")
LOADED = {"lift", "hold", "rise", "travel", "brake", "entry", "align", "insert",
          "fine", "seat", "support"}


class Transfer:
    def __init__(self, env):
        self.s = env
        self.motion = Motion(env)

    def sample(self):
        s, c = self.s, self.s.contacts
        return dict(step=s.ticks, time_s=max(0, s.ticks-1)/s.hz, phase=self.phase,
                    bottom_m=s.data.xpos[s.target].copy(), axis=s.data.xmat[s.target, 2::3].copy(),
                    pad_n=c.loads.copy(), support_rack=c.floor, floor_n=c.floor_n,
                    sleeping=bool(s.data.body_awake[s.target] == 0),
                    finger_touch=c.finger_touch, worst_um=c.worst*1e6)

    def monitor(self):
        s = self.s
        self.checks.inventory()
        if self.phase in LOADED:
            self.checks.retained(self.phase)
        if self.phase == "opening":
            if s.contacts.floor is None and min(s.contacts.loads) < MIN_FINGER_NORMAL_N:
                raise Stop("unsupported_opening")
        if self.phase in ("withdraw", "dwell"):
            self.checks.released()

    def drive(self, phase, commands):
        self.phase = phase
        start = perf_counter()
        s = self.s
        for q, width in commands:
            if self.record:
                self.actions.append([*q, width])
            sample = (s.ticks + s.hz // CONTROL_HZ) % (s.hz // OBS_HZ) == 0
            s.command(q, width, self.monitor, self.frames if self.record and sample else None)
            if sample:
                self.trace.append(self.sample())
        events = self.result["events"]
        wall = events.get(phase, {}).get("wall_s", 0) + perf_counter()-start
        events[phase] = self.sample() | dict(wall_s=wall)

    def wait(self, phase, commands):
        u = self.s.data.ctrl
        self.drive(phase, [(u[:6].copy(), 2*u[6])] * commands)

    def follow(self, phase, path):
        width = 2*self.s.data.ctrl[6]
        self.drive(phase, ((q, width) for q in self.motion.samples(path)))

    def grip(self, phase, end, commands):
        u = self.s.data.ctrl
        start, q = 2*u[6], u[:6].copy()
        self.drive(phase, ((q, start+(end-start)*smooth_fraction(i/commands))
                           for i in range(1, commands+1)))

    def pickup(self):
        s, p = self.s, self.plan
        self.wait("settle", 15)
        if s.contacts.floor != s.src[0]:
            raise Stop("source_not_supported")
        self.follow("descent", p["descent"])
        self.wait("pause", 15)
        self.grip("clamp", p["closed_gap_m"], 60)
        self.wait("close", 15)
        if min(s.contacts.loads) < MIN_FINGER_NORMAL_N:
            raise Stop("no_bilateral_grip")
        z = s.relative(s.src)[0][2]
        self.follow("lift", p["lift"])
        self.wait("hold", CONTROL_HZ // 2)
        self.result["lift_mm"] = 1000*(s.relative(s.src)[0][2]-z)

    def carry(self):
        s = self.s
        pitch = s.info["geometry"]["rack"]["pitch_m"]
        self.follow("rise", self.motion.move([0, 0, pitch], .09))
        center, rot = s.mouth(s.dst)
        start = self.plan["lift"]
        lift = self.motion.arm.fk(start[-1])[2, 3] - self.motion.arm.fk(start[0])[2, 3]
        goal = center + rot[:, 2] * (lift-s.depth[s.src[0]]+pitch)
        turn = self.plan.get("turn_deg", 0.)
        self.follow("travel", self.motion.traverse(goal - s.data.xpos[s.target], .15, turn))
        self.wait("brake", 15)
        p, _ = s.relative(s.dst)
        self.result["carry_xy_error_mm"] = 1000*np.linalg.norm(p[:2])
        if abs(p[:2]).max() >= s.half or p[2] <= 0 or s.contacts.floor:
            raise Stop("not_above_destination")

    def seat(self):
        depth = self.checks.depth
        self.follow("entry", self.motion.align(.003, .06))
        self.wait("align", 15)
        self.result["entry"] = self.checks.target()
        self.follow("insert", self.motion.align(-depth+.001, .04252))
        self.wait("fine", 15)
        self.follow("seat", self.motion.align(-depth+RESTING_GAP_M, .004))
        self.wait("support", 15)
        self.result["before_release"] = self.checks.require_support()

    def release(self):
        self.checks.require_support()
        self.grip("opening", self.plan["entry_gap_m"], 30)
        self.s.solve_awake()
        self.result["after_release"] = self.checks.released()

    def place(self):
        s = self.s
        self.follow("withdraw", self.motion.move([0, 0, .024], .09))
        self.wait("settle_out", 30)
        # A stationary assembly omits its internal contacts. Recompute
        # all floor reactions awake at every 30 Hz terminal observation.
        for _ in range(20):
            self.wait("dwell", CONTROL_HZ // OBS_HZ)
            s.solve_awake()
            self.checks.terminal.append(self.checks.released())
        final = self.result["terminal"] = self.checks.terminal_result()
        if not final["passed"]:
            raise Stop("unstable_placement")
        self.result["final_supported"] = s.verify_inventory([s.dst, *s.order[1:]])
        source = s.stock_positions(s.src[0]) - s.local[s.src]
        if (abs(source[:, :2]).max(axis=1) < s.half).any():
            raise Stop("source_occupied")
        self.result["source_empty"] = True
        self.result["destination_xy_error_mm"] = 1000*np.linalg.norm(s.relative(s.dst)[0][:2])

    def run(self, source, destination, *, until="place", record=False):
        if until not in STAGES:
            raise ValueError(f"Unknown stage {until}")
        start = perf_counter()
        s = self.s
        self.phase, self.record = "reset", record
        self.trace, self.frames, self.actions = [], [], []
        self.checks = None
        self.result = r = dict(source=source, destination=destination, until=until,
                               stages={k: None for k in STAGES}, events={}, success=False)
        try:
            s.reset(source, destination)
            r.update(source=s.src, destination=s.dst)
            self.plan = s.plan_for(s.src, s.dst)
            if s.tips == "slim":
                r["approach"] = {k: self.plan[k] for k in
                                 ("yaw_deg", "turn_deg", "depth_m", "entry_gap_m", "closed_gap_m")}
            self.checks = Checks(s)
            r["initial_supported"] = s.verify_inventory(s.order)
            for stage in STAGES:
                r["stages"][stage] = False
                getattr(self, stage)()
                r["stages"][stage] = True
                if stage == until:
                    break
            r["success"] = True
        except Stop as exc:
            # The forcing sample may have failed before drive() logged it.
            if len(self.frames) > len(self.trace):
                self.trace.append(self.sample())
            r["failure"] = str(exc)
            r["sample"] = self.sample()
        r.update(phase=self.phase, warnings=s.data.warning.number.copy(),
                 steps=s.ticks, sim_s=s.ticks/s.hz, episode_wall_s=perf_counter()-start)
        r["realtime_factor"] = r["sim_s"]/r["episode_wall_s"]
        if self.checks is not None:
            r["neighbor_max_mm"] = 1000*self.checks.neighbor_motion
            if np.isfinite(self.checks.min_load).all():
                r.update(min_pad_n=self.checks.min_load, max_grip_drift_mm=1000*self.checks.max_drift)
        return r
