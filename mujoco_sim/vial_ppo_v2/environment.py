"""Direct local Pick curriculum. All SI conversions are outside the actor."""
from time import perf_counter

import numpy as np

from .physics import Physics, FAULTS, TICK, WIDTH, LOW, HIGH, SCALE
from vial_ppo_v1.vision import Wrist, PickRGB, address
from dataclasses import asdict
from .starts import Case
from .alignment import xy_from_uv
from .reward import extra, TERMS

COMPONENTS = ("xy", "attitude", "depth", "closure", "bilateral", "lift", "hold",
              "success", "side", "neighbor", "tilt", "slip", "motion", "fault", "time")


class Camera(Wrist):
    def configure(self, starts):
        self.origins = []
        self.addresses = []
        for i,(w,p) in enumerate(starts):
            self.trackers[i] = PickRGB(w.src,p.plan["yaw_deg"])
            self.trackers[i].seed(self.render(p.above))
            self.origins.append(self.trackers[i].grid.previous.copy())
            self.addresses.append(address(w.src)+address(w.dst))
        self.origin = self.origins[0]
        self.addr = np.array(self.addresses[0],np.int64)

    def reset(self, ids=None):
        for i in range(len(self.trackers)) if ids is None else ids:
            self.trackers[i].reset(self.origins[i])
            self.uv[i] = np.nan
            self.timestamps[i] = np.nan
            self.frames[i] = None

    def observe(self,data,ids=None):
        obs = super().observe(data,ids)
        obs["addr"] = np.array(self.addresses,np.int64) if ids is None else np.array(self.addresses,np.int64)[ids]
        return obs


class Pick(Physics):
    def __init__(self, n, tips, cases=None, objective="agent", horizon=128, align=False):
        if cases is None:
            cases = [Case("AF5")]*n
        assert len(cases)==n
        super().__init__(cases,tips,horizon)
        self.objective = objective
        self.align = align
        self.estimate = np.zeros((n,2))
        self.velocity = np.zeros(n)
        self.eye = Camera(n,tips=tips)
        self.eye.configure(self.starts)
        # Derive the reference solely from arm commands. The first slim waypoint
        # is a commanded 24 mm above grasp. Never read the case height here.
        self.z_reference = np.array([self.arm.fk(p.plan["descent"][0])[2,3]
                                     for _,p in self.starts]) - .024
        s = self.start
        self.z0 = np.array([w.relative(w.src)[0][2] for w,_ in self.starts])
        self.flange = s.model.site("Robot_flange").id
        self.names = (*COMPONENTS, *TERMS)
        self.spec = dict(task="mixed_physical_pick",tips=tips,n=n,horizon=horizon,
                         inventory=199, physics_hz=720, control_hz=120, policy_hz=30,
                         axis_scale=SCALE.tolist(), low=LOW.tolist(), high=HIGH.tolist(),
                         width_m=WIDTH,width_alpha=.1,tick_fields=TICK,objective=objective,
                         faults=FAULTS,components=self.names,dynamics=s.model_key,render=self.eye.key,
                         cases=[asdict(c) for c in cases],yaw_deg=self.yaws.tolist(),z_alpha=.15,align=align)
        self.fixed_xy = np.array([w.data.xpos[w.target,:2] for w,_ in self.starts])
        self.max_empty = np.zeros(n)
        self.lower_hits = np.zeros(n,int)
        self.upper_hits = np.zeros(n,int)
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
        z = np.array([(d.xpos[s.target]-d.xpos[ids[1]]) @ d.xmat[ids[1], 2::3]
                      for d,ids in zip(self.batch.data,self.ids)])-self.cfg[:,0]
        lift = (z-self.z0)*1000
        tilt = np.linalg.norm(axis[:, :2], axis=1)
        width = (q[:, 6]-q[:, 7])*1000
        load = self.batch._rows[:, 13:15]
        grip = self.j[:, 1]
        err = np.linalg.norm(offset[:, :2], axis=1)
        rot = np.linalg.norm(np.einsum("ijk,ik->ij",R,self.pose[:,2,:3])-axis, axis=1)
        # Progress records pay only new bests, never for repeatedly cycling.
        xy = np.exp(-err/.15)
        approach = np.exp(-abs(offset[:, 2])/2)
        depth = xy*approach
        pressure = np.clip(load.min(1)/2.4, 0, 1)
        closure = np.clip((8.4-width)/1.4, 0, 1)
        progress = np.column_stack((.6*xy, .25*np.exp(-rot/.005), .8*depth,
                                    .8*closure*depth, grip*(1.5+.8*pressure),
                                    8*grip*np.clip(lift/36, 0, 1), 2*self.j[:, 2]/360))
        if self.objective in ("stationary","hybrid"):
            # Credit only progress of the hand toward the original pick site.
            # A pad pushing the vial toward the hand cannot earn this term.
            dist = np.linalg.norm(pinch[:,:2]-self.fixed_xy,axis=1)*1000
            progress[:,0] = (2 if self.objective=="stationary" else .6)*np.exp(-dist/.1)*(1-grip)
        state = np.column_stack((q[:, :6], offset[:, :2]*5, offset[:, 2]/4, axis[:, :2]*100,
                                 lift/36, (width-7.7)/.7, load/3, self.batch._rows[:, 18]*10,
                                 self.u[:, :5]/[.0003,.0003,.036,.005,.005], (self.u[:, 5]-.0077)/.0007,
                                 grip, self.j[:, 2]/360, self.j[:, 3]*1000, self.j[:, 0]/720,
                                 self.steps/self.horizon, self.previous))
        state = np.column_stack((state, self.velocity))
        return state.astype(np.float32), progress, lift, tilt, offset

    def restart(self, ids):
        self.reset_worlds(ids)
        self.eye.reset(ids)
        self.steps[ids] = self.peak[ids] = self.lost[ids] = 0
        self.credit[ids] = 0
        self.velocity[ids] = 0
        self.max_empty[ids] = self.lower_hits[ids] = self.upper_hits[ids] = 0
        state, progress, *_ = self.measure()
        self.best[ids] = progress[ids]
        return state

    def commands(self):
        # Deployable controller history. No encoder, judge or scripted phase enters the actor.
        travel = (self.u[:,2]-self.heights)*1000
        z = 1000*(self.pose[:,2,3]-self.z_reference) + travel
        cmd = np.column_stack((travel,self.velocity,(self.u[:,5]-.0077)/.0007,z))
        if self.align:
            cmd = np.column_stack((cmd,self.estimate,self.u[:,:2]*1000))
        return cmd.astype(np.float32)

    def observe(self, state):
        frames = self.eye.observe(self.batch.data)
        if self.align:
            z = self.commands()[:,3]
            for i in np.flatnonzero(self.steps==0):
                if not np.isfinite(self.eye.uv[i]).all():
                    raise ValueError("No handover RGB estimate")
                self.estimate[i] = xy_from_uv(self.eye.uv[i],z[i])
        return dict(frames,state=state,command=self.commands())

    def reset(self):
        state = self.restart(np.arange(self.n))
        return self.observe(state)

    def step(self, action, *, auto_reset=True):
        stamp, uv = self.eye.timestamps.copy(), self.eye.uv.copy()
        self.lost += ~np.isfinite(uv[:, 0])
        first = self.j[:, 4].astype(int)
        begin = perf_counter()
        filtered = action.copy()
        prior = self.commands()
        self.velocity += .15*(action[:, 2]-self.velocity)
        filtered[:, 2] = self.velocity
        commands = self.execute(filtered)
        physics = perf_counter()-begin
        self.steps += 1
        self.lower_hits += self.blocked < 0
        self.upper_hits += self.blocked > 0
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
        pieces[:, 11] = -.005*self.j[:, 3]/self.cfg[:,3]
        pieces[:, 12] = -.002*(delta**2).mean(1) - .002*(action**2).mean(1)
        pieces[:, 13] = -5.*(failure != 0)
        pieces[:, 14] = -.003
        extra(self,pieces,action,lift,offset,win)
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
            hold = trace[-int(self.j[i,2]):,4] if self.j[i,2] else np.array([0.])
            lift_index = np.flatnonzero((trace[:,4]>self.z0[i]+.0001) & (trace[:,15]==0))
            episodes.append(dict(case=asdict(self.cases[i]),lower_hits=int(self.lower_hits[i]),
                upper_hits=int(self.upper_hits[i]),hold_span_mm=float(np.ptp(hold)*1000),
                lift_onset=int(lift_index[0]//24+1) if lift_index.size else None,
                final_z_cmd_mm=float(self.u[i,2]*1000),last_request=float(action[i,2]),lane=int(i), episode=int(self.serial[i]), length=int(self.steps[i]),
                strict=bool(win[i]), grasp=bool(self.j[i, 1]), lift=bool(self.peak[i] > -1000*self.z0[i] and self.j[i, 1]),
                side=bool(mask), collision=collision, light_only=bool(mask and not collision),
                side_ticks=int(np.count_nonzero(trace[:, 12])), mask=mask, peak_normal_N=float(trace[:, 13].max()),
                bottom_mm=float(lift[i]+1000*self.z0[i]), peak_lift_mm=float(self.peak[i]),
                lost_frames=int(self.lost[i]), hold_ticks=int(self.j[i, 2]), drift_mm=float(1000*self.j[i, 3]),
                reason=reason, reward=float(self.credit[i].sum()), components=dict(zip(self.names,self.credit[i].tolist()))))
        history = dict(command=prior,blocked=self.blocked.copy(),stamp=stamp, uv=uv, cmds=commands, command_pose=self.u.copy(),
                       applied_ctrl=np.stack([d.ctrl[:8] for d in self.batch.data]),
                       joints=np.stack([d.qpos[:8] for d in self.batch.data]), length=self.steps.copy(),
                       episode=self.serial.copy(), filtered=filtered, lift_mm=lift, xyz_error_mm=offset,
                       ticks=counts, solves=samples, judge=self.j.copy(), pieces=pieces)
        now = perf_counter()
        final_state = state
        if auto_reset and len(ids):
            self.serial[ids] += 1
            state = self.restart(ids)
        obs = self.observe(state)
        info = dict(episodes=episodes, ticks=int(counts.sum()), physics_s=physics,
                    render_s=perf_counter()-now, frames=self.n, history=history, final_state=final_state)
        return obs, reward, term, trunc, info

    def close(self):
        self.eye.close()
