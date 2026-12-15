"""Direct local Pick curriculum. All SI conversions are outside the actor."""
from time import perf_counter

import numpy as np

from .physics import Physics, FAULTS, TICK, WIDTH, LOW, HIGH, SCALE
from .vision import Wrist

COMPONENTS = ("xy", "attitude", "depth", "closure", "bilateral", "lift", "hold",
              "success", "side", "neighbor", "tilt", "slip", "motion", "fault", "time")


class Pick(Physics):
    def __init__(self, n, tips, horizon=128, offset=(0., 0.), profile="pilot"):
        super().__init__(n, tips, horizon, offset)
        self.filtered = profile == "filtered"
        self.velocity = np.zeros(n)
        self.eye = Wrist(n, tips=tips, yaw=self.prep.plan["yaw_deg"])
        self.seed_uv = self.eye.seed(self.prep.above)
        s = self.start
        self.z0 = s.relative(s.src)[0][2]
        self.flange = s.model.site("Robot_flange").id
        self.spec = dict(task="AF5_BF6_open_at_depth_curriculum", tips=tips, n=n, horizon=horizon,
                         inventory=199, physics_hz=720, control_hz=120, policy_hz=30,
                         axis_scale=SCALE.tolist(), low=LOW.tolist(), high=HIGH.tolist(),
                         width_m=WIDTH, width_alpha=.1, offset_mm=offset, tick_fields=TICK,
                         faults=FAULTS, components=COMPONENTS, dynamics=s.model_key, render=self.eye.key,
                         prelude_ticks=s.ticks, seed_uv=self.seed_uv.tolist(), profile=profile,
                         z_alpha=.15 if self.filtered else 1.)
        self.names = (*COMPONENTS, "empty_rise") if self.filtered else COMPONENTS
        self.spec["components"] = self.names
        self.steps = np.zeros(n, int)
        self.credit = np.zeros((n, len(self.names)))
        self.best = np.zeros((n, 7))
        self.peak = np.zeros(n)
        self.lost = np.zeros(n, int)
        self.serial = np.zeros(n, int)

    def measure(self):
        # Training and judge information only. All geometry uses the last solve.
        s = self.start
        q = np.stack([d.qpos[:8] for d in self.batch.data])
        base = np.stack([d.xpos[s.target] for d in self.batch.data])
        axis = np.stack([d.xmat[s.target, 2::3] for d in self.batch.data])
        R = np.stack([d.site_xmat[self.flange].reshape(3, 3) for d in self.batch.data])
        pinch = np.stack([d.site_xpos[self.flange] for d in self.batch.data]) + R @ self.tip
        offset = (pinch - base - axis*(s.height-.011))*1000
        z = np.array([(d.xpos[s.target]-d.xpos[self.ids[1]]) @ d.xmat[self.ids[1], 2::3]
                      for d in self.batch.data])-self.cfg[0]
        lift = (z-self.z0)*1000
        tilt = np.linalg.norm(axis[:, :2], axis=1)
        width = (q[:, 6]-q[:, 7])*1000
        load = self.batch._rows[:, 13:15]
        grip = self.j[:, 1]
        err = np.linalg.norm(offset[:, :2], axis=1)
        rot = np.linalg.norm(R @ (self.pose[:3, :3].T @ [0., 0., 1.])-axis, axis=1)
        # Progress records pay only new bests, never for repeatedly cycling.
        xy = np.exp(-err/.15)
        approach = np.exp(-abs(offset[:, 2])/2)
        depth = xy*approach
        pressure = np.clip(load.min(1)/2.4, 0, 1)
        closure = np.clip((8.4-width)/1.4, 0, 1)
        progress = np.column_stack((.6*xy, .25*np.exp(-rot/.005), .8*depth,
                                    .8*closure*depth, grip*(1.5+.8*pressure),
                                    8*grip*np.clip(lift/36, 0, 1), 2*self.j[:, 2]/360))
        state = np.column_stack((q[:, :6], offset[:, :2]*5, offset[:, 2]/4, axis[:, :2]*100,
                                 lift/36, (width-7.7)/.7, load/3, self.batch._rows[:, 18]*10,
                                 self.u[:, :5]/HIGH, (self.u[:, 5]-.0077)/.0007,
                                 grip, self.j[:, 2]/360, self.j[:, 3]*1000, self.j[:, 0]/720,
                                 self.steps/self.horizon, self.previous))
        if self.filtered:
            state = np.column_stack((state, self.velocity))
        return state.astype(np.float32), progress, lift, tilt, offset

    def restart(self, ids):
        self.reset_worlds(ids)
        self.eye.reset(ids)
        self.steps[ids] = self.peak[ids] = self.lost[ids] = 0
        self.credit[ids] = 0
        self.velocity[ids] = 0
        state, progress, *_ = self.measure()
        self.best[ids] = progress[ids]
        return state

    def reset(self):
        state = self.restart(np.arange(self.n))
        return dict(self.eye.observe(self.batch.data), state=state)

    def step(self, action, *, auto_reset=True):
        stamp, uv = self.eye.timestamps.copy(), self.eye.uv.copy()
        self.lost += ~np.isfinite(uv[:, 0])
        first = self.j[:, 4].astype(int)
        begin = perf_counter()
        filtered = action.copy()
        if self.filtered:
            # Causal low-pass on vertical velocity. No simulated contact or pose feedback.
            self.velocity += .15*(action[:, 2]-self.velocity)
            filtered[:, 2] = self.velocity
        commands = self.execute(filtered)
        physics = perf_counter()-begin
        self.steps += 1
        last = self.j[:, 4].astype(int)
        counts = last-first
        idx = np.arange(24)[None, :]
        samples = self.trace[np.arange(self.n)[:, None], first[:, None]+idx]
        samples[idx >= counts[:, None]] = 0
        flags = samples[:, :, 12].astype(int)
        side = (flags > 0).sum(1)
        neighbor = samples[:, :, 11].max(1)
        failure = self.j[:, 5].astype(int)
        win = self.j[:, 6].astype(bool)
        term = win | (failure != 0)
        trunc = (self.steps == self.horizon) & ~term
        delta = action-self.previous
        self.previous[:] = action
        state, progress, lift, tilt, offset = self.measure()
        self.peak = np.maximum(self.peak, lift)
        pieces = np.zeros_like(self.credit)
        pieces[:, :7] = np.maximum(0., progress-self.best)
        pieces[failure != 0, :7] = 0
        self.best = np.maximum(self.best, progress)
        pieces[:, 7] = 10*win
        pieces[:, 8] = -.02*side - .01*((flags & 1) > 0).sum(1)
        pieces[:, 9] = -np.minimum(neighbor*1000, 1) - 2*((flags & 2) > 0).any(1)
        pieces[:, 10] = -np.minimum(tilt, .1)
        pieces[:, 11] = -.005*self.j[:, 3]/self.cfg[3]
        pieces[:, 12] = -.002*(delta**2).mean(1) - .002*(action**2).mean(1)
        pieces[:, 13] = -5.*(failure != 0)
        pieces[:, 14] = -.003
        if self.filtered:
            # Charge for vertical separation of the pinch point and intended cap.
            # A free-spinning wrist cannot earn lift by leaving the vial behind.
            pieces[:, 15] = -.12*np.clip(offset[:, 2]/2., 0., 1.)*(1-self.j[:, 1])
        reward = pieces.sum(1)
        self.credit += pieces
        ids = np.flatnonzero(term | trunc)
        episodes = []
        for i in ids:
            trace = self.trace[i, :last[i]]
            mask = int(np.bitwise_or.reduce(trace[:, 12].astype(int)))
            collision = int(failure[i]) in (2, 3, 4, 5, 6)
            reason = "strict" if win[i] else FAULTS[failure[i]] if term[i] else "timeout"
            if mask & 2 and failure[i] == 2:
                reason = "wrong_vial_contact"
            episodes.append(dict(lane=int(i), episode=int(self.serial[i]), length=int(self.steps[i]),
                strict=bool(win[i]), grasp=bool(self.j[i, 1]), lift=bool(self.peak[i] > -1000*self.z0 and self.j[i, 1]),
                side=bool(mask), collision=collision, light_only=bool(mask and not collision),
                side_ticks=int(np.count_nonzero(trace[:, 12])), mask=mask, peak_normal_N=float(trace[:, 13].max()),
                bottom_mm=float(lift[i]+1000*self.z0), peak_lift_mm=float(self.peak[i]),
                lost_frames=int(self.lost[i]), hold_ticks=int(self.j[i, 2]), drift_mm=float(1000*self.j[i, 3]),
                reason=reason, reward=float(self.credit[i].sum()), components=dict(zip(self.names,self.credit[i].tolist()))))
        history = dict(stamp=stamp, uv=uv, cmds=commands, command_pose=self.u.copy(),
                       applied_ctrl=np.stack([d.ctrl[:8] for d in self.batch.data]),
                       joints=np.stack([d.qpos[:8] for d in self.batch.data]), length=self.steps.copy(),
                       episode=self.serial.copy(), filtered=filtered, lift_mm=lift, xyz_error_mm=offset,
                       ticks=counts, solves=samples, judge=self.j.copy(), pieces=pieces)
        now = perf_counter()
        final_state = state
        if auto_reset and len(ids):
            self.serial[ids] += 1
            state = self.restart(ids)
        obs = dict(self.eye.observe(self.batch.data), state=state)
        info = dict(episodes=episodes, ticks=int(counts.sum()), physics_s=physics,
                    render_s=perf_counter()-now, frames=self.n, history=history, final_state=final_state)
        return obs, reward, term, trunc, info

    def close(self):
        self.eye.close()
