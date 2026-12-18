"""Physical episodes with the stock transfer judge. The judge can reject, never steer."""
import json
import numpy as np

from m2_retention import MIN_FINGER_NORMAL_N
from mj_station.station import Stop
from vial_stock_center_v4.station import Transfer
from vial_task.checks import Checks

from .motion import MotionPlan, PICK_HOLD, PICK_END, PLACE_END
from .sensor import wrist_uv, CAP_Z, MOUTH_Z


class Episode(Transfer):
    def __init__(self, env):
        super().__init__(env)
        self.divider = np.char.find(env.contacts.names, "_Dividers_") >= 0

    def begin(self, pair, record=False):
        s = self.s
        self.record = record
        self.phase = "reset"
        self.actions, self.frames, self.trace = [], [], []
        self.held = self.side = 0
        self.opened = self.opening = False
        self.result = dict(source=pair[0],destination=pair[1],events={},success=False,
                           model_key=s.model_key,tips=s.tips)
        s.reset(*pair)
        self.checks = Checks(s)
        self.result["initial_supported"] = s.verify_inventory(s.order)
        self.wait("survey", 30)

    def approach(self, wrist, *, planner=MotionPlan):
        s = self.s
        self.plan = m = planner(self.motion.arm,s.info["pinch_in_flange_m"],
                                  s.survey,s.src,s.dst,wrist)
        self.result["registration_mm"] = m.xy
        self.drive("approach",m.approach())
        self.wait("settle",16)
        if s.contacts.floor != s.src[0] or s.contacts.finger_touch:
            raise Stop("invalid_pregrasp")
        self.pick_z0 = s.relative(s.src)[0][2]
        self.result["pick_start"] = s.ticks

    def cue(self):
        """RGB exposure and deployable data, separate from any outcome and critic."""
        m = self.plan
        xy = m.xy[m.src if m.pick else m.dst]
        uv = wrist_uv(xy,CAP_Z if m.pick else MOUTH_Z,m.flange)
        return self.s.data.qpos.copy(),uv,m.history()

    def monitor(self):
        super().monitor()
        if self.phase == "clamp" and self.s.contacts.floor is None:
            if min(self.s.contacts.loads) < MIN_FINGER_NORMAL_N:
                raise Stop("unsupported_pick")

    def pick_step(self, action):
        s,m = self.s,self.plan
        k = m.k
        if k == 42:
            if min(s.contacts.loads) < MIN_FINGER_NORMAL_N:
                raise Stop("no_bilateral_grip")
            self.result["grasp"] = True
        if k == PICK_HOLD:
            self.result["lift_command_mm"] = m.u[2] - m.seat_origin
            if self.result["lift_command_mm"] < 36.:
                raise Stop("short_lift_command")
            self.result["hold_start"] = s.ticks
        phase = ("descent" if k < 20 else "clamp" if k < 42
                 else "lift" if k < PICK_HOLD else "hold")
        self.drive(phase,m.command(action))
        if m.k == PICK_END:
            if self.held != 360:
                raise Stop("incomplete_hold")
            self.result.update(pick=True,hold_ticks=self.held,
                               lift_mm=(s.relative(s.src)[0][2]-self.pick_z0)*1000,
                               pick_end=s.ticks,pick_width_mm=m.u[5])
            return True
        return False

    def carry(self):
        for phase,commands in self.plan.travel():
            self.drive(phase,commands)
            self.wait("brake",16)
        s = self.s
        p,_ = s.relative(s.dst)
        self.result["arrival_mm"] = p*1000
        if abs(p[:2]).max() >= s.half or p[2] <= 0 or s.contacts.floor:
            raise Stop("not_above_destination")
        self.result.update(carry=True,place_start=s.ticks)

    def place_step(self,action):
        m,s = self.plan,self.s
        previous_z = m.u[2]
        cmds = m.command(action)
        if not self.opening and m.u[5] > m.width:
            # The new opening command has already been produced. The judge
            # rejects early release instead of holding or retrying for the actor.
            self.phase = "before_release"
            self.result["release_command"] = m.k
            self.result["release_z_mm"] = previous_z
            self.result["unload_attempt"] = self.checks.target()
            self.result["before_release"] = self.checks.require_support()
            self.opening = True
        phase = "withdraw" if self.opened else "opening" if self.opening else "insert"
        self.drive(phase,cmds)
        if not self.opened and m.u[5] >= 8.4:
            s.solve_awake()
            self.result["after_release"] = self.checks.released()
            self.opened = True
        if m.k == PLACE_END:
            if not self.opened:
                raise Stop("incomplete_opening")
            if m.u[2] - self.result["release_z_mm"] < 24.:
                raise Stop("incomplete_withdrawal")
            self.terminal()
            return True
        return False

    def terminal(self):
        """Same final checks as vial_task.transfer.Transfer.place after learned withdrawal."""
        s = self.s
        self.wait("settle_out",30)
        for _ in range(20):
            self.wait("dwell",4)
            s.solve_awake()
            self.checks.terminal.append(self.checks.released())
        final = self.result["terminal"] = self.checks.terminal_result()
        if not final["passed"]:
            raise Stop("unstable_placement")
        self.result["final_supported"] = s.verify_inventory([s.dst,*s.order[1:]])
        source = s.stock_positions(s.src[0])-s.local[s.src]
        if (abs(source[:,:2]).max(axis=1) < s.half).any():
            raise Stop("source_occupied")
        self.result.update(source_empty=True,success=True,
                           destination_xy_error_mm=1000*np.linalg.norm(s.relative(s.dst)[0][:2]))

    def summary(self):
        s,r = self.s,self.result
        r.update(phase=self.phase,steps=s.ticks,hold_ticks=self.held,divider_ticks=self.side,
                 warnings=s.data.warning.number.copy(),sim_s=s.ticks/s.hz,
                 neighbor_max_mm=self.checks.neighbor_motion*1000,
                 max_grip_drift_mm=self.checks.max_drift*1000)
        if np.isfinite(self.checks.min_load).all():
            r["min_pad_n"] = self.checks.min_load
        return r

    def save(self, out):
        np.savez_compressed(out/"states.npz",qpos=np.asarray(self.frames),actions=np.asarray(self.actions))
        save_json(out/"trace.json",self.trace)


def json_scalar(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(type(value).__name__)


def save_json(path, obj):
    with path.open("x") as handle:
        json.dump(obj,handle,default=json_scalar,indent=2,allow_nan=False)
        handle.write("\n")
