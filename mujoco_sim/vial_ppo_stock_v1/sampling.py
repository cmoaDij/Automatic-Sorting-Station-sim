"""Independent scalar MuJoCo worlds, one worker per lane. Parent owns both RGB streams."""
from copy import copy, deepcopy
import multiprocessing as mp
from time import perf_counter
import traceback

import mujoco as mj
import numpy as np

from mj_station.station import Stop
from m2_retention import MIN_FINGER_NORMAL_N
from vial_stock_center_v4.station import Center
from vial_ppo_v1.vision import address

from .episode import Episode
from .sensor import Cameras, images

TERMS = ("align","approach","closure","grip","elevation","hold","seat","opening",
         "withdraw","pass","fault","contact","drift","motion","time","retention","height")
CASES = [("AF5","BF6"),("BF6","AF5"),("AG7","BE4"),("BG7","AE4"),
         ("AJ5","BC7"),("BJ5","AC7"),("AC3","BH8"),("BH8","AC3")]


class Prepared:
    """Only training resets restore an exact copy of a physically reached start."""
    def __init__(self,e):
        self.d = mj.MjData(e.s.model)
        mj.mj_copyData(self.d,e.s.model,e.s.data)
        self.ticks = e.s.ticks
        self.loads = e.s.contacts.loads.copy()
        self.c = copy(e.s.contacts)
        self.plan = copy(e.plan)
        self.checks = copy(e.checks)
        self.checks.min_load = e.checks.min_load.copy()
        self.held,self.side = e.held,e.side
        self.result = deepcopy(e.result)

    def restore(self,e):
        mj.mj_copyData(e.s.data,e.s.model,self.d)
        e.s.contacts = copy(self.c)
        e.s.contacts.loads = self.loads.copy()
        e.s.ticks = self.ticks
        e.plan = copy(self.plan)
        e.checks = copy(self.checks)
        e.checks.lift_ends = list(self.checks.lift_ends)
        e.checks.min_load = self.checks.min_load.copy()
        e.checks.terminal = []
        e.held,e.side = self.held,self.side
        e.opened = e.opening = False
        e.result = deepcopy(self.result)
        e.trace = []
        e.phase = "start"


class TrainingEpisode:
    def __init__(self,e):
        self.e = e
        self.start = Prepared(e)
        self.pick = e.plan.pick
        self.step = e.pick_step if self.pick else e.place_step
        self.serial = 0
        self.reset()

    def reset(self):
        self.start.restore(self.e)
        self.serial += 1
        self.best = np.zeros(9)
        self.total = np.zeros(len(TERMS))
        self.previous = np.zeros(6)
        self.grasp = self.raised = False
        self.peak = 0.

    def metrics(self):
        e = self.e
        s,m = e.s,e.plan
        p,axis = s.relative(s.src if self.pick else s.dst)
        z = 1000*p[2]
        lift = z-1000*e.pick_z0
        gap = z+1000*e.checks.depth
        w = (s.data.qpos[6]-s.data.qpos[7])*1e3
        grip = min(s.contacts.loads) >= MIN_FINGER_NORMAL_N
        tilt = np.linalg.norm(axis[:2])
        site = s.data.site("Robot_flange")
        hand = site.xpos + site.xmat.reshape(3,3) @ m.tip
        offset = (hand-s.data.xpos[s.target]-s.data.xmat[s.target,2::3]*(s.height-.008))*1e3
        err = np.linalg.norm(offset[:2]) if self.pick else np.linalg.norm(p[:2])*1e3
        state = np.r_[m.k/100,m.u/[.16,.16,36,1.8,1.8,8.4],offset/[.2,.2,36],
                      p[:2]*1e4,z/36,axis[:2]*100,s.contacts.loads/3,s.contacts.floor_n,
                      w/8.4,e.checks.max_drift*1e3,grip]
        progress = np.zeros(9)
        if self.pick:
            aligned = np.exp(-err/.12)
            approach = np.exp(-abs(offset[2])/2.)
            progress[:6] = [aligned,1.5*approach*aligned,
                            2.*approach*aligned*np.clip((8.4-w)/1.4,0,1),
                            grip*(2.+min(min(s.contacts.loads),1.)),
                            8.*grip*np.clip(lift/36.,0.,1.),3.*e.held/360.]
        else:
            supported = s.contacts.floor == s.dst[0] and s.contacts.floor_n > 0.
            progress[0] = np.exp(-err/.1)
            progress[1] = 4.*np.clip((36.-gap)/36.,0.,1.)
            progress[6:] = [2.*np.exp(-abs(gap-.017)/.15)+3.*supported,
                            2.*supported*np.clip((w-m.width)/(8.4-m.width),0,1),
                            2.*e.opened*np.clip(m.u[2]/24.,0.,1.)]
        return state,progress,bool(grip),lift,tilt,gap

    def obs(self):
        return (*self.e.cue(),self.metrics()[0])

    def advance(self,action):
        e = self.e
        before,side = e.s.ticks,e.side
        fail = None
        success = False
        try:
            success = self.step(action)
        except Stop as exc:
            if str(exc).startswith("solver_warning"):
                raise
            fail = str(exc)
        ticks = e.s.ticks-before
        state,progress,grip,lift,tilt,gap = self.metrics()
        self.grasp |= grip
        self.raised |= grip and lift > -1000*e.pick_z0
        self.peak = max(self.peak,lift)
        parts = np.zeros(len(TERMS))
        if fail is None:
            parts[:9] = np.maximum(progress-self.best,0.)
        self.best = np.maximum(progress,self.best)
        parts[9] = 12.*success
        parts[10] = -6.*(fail is not None)
        parts[11] = -.02*(e.side-side)
        parts[12] = -.005*e.checks.max_drift*1000 - min(.1,tilt)
        parts[13] = -.01*np.mean((action-self.previous)**2)
        parts[14] = -.003
        if self.pick and not fail and grip:
            # Pay sustained opposed pressure over the finite closure interval.
            # A single force spike before unloading cannot collect a full grip.
            if e.plan.k <= 42:
                parts[15] = min(min(e.s.contacts.loads),1.)
            if e.plan.k >= 65:
                parts[16] = .35*np.exp(-abs(lift-36.)/.4)
        self.previous = action
        self.total += parts
        ep = None
        if success or fail:
            ep = dict(source=e.s.src,destination=e.s.dst,episode=self.serial,
                      length=e.plan.k,strict=bool(success),reason=fail or "strict",
                      phase=e.phase,peak_lift_mm=self.peak,grasp=bool(self.grasp),lift=bool(self.raised),
                      side=e.side>self.start.side,divider_ticks=e.side-self.start.side,
                      collision=bool(fail and fail.startswith(("robot_contact","unexpected_grip",
                                                              "negative_separation","neighbor_contact"))),
                      hold=e.held,drift_mm=1000*e.checks.max_drift,final_gap_mm=gap,
                      final_command=e.plan.u,release=e.result.get("release_command"),
                      support=e.result.get("unload_attempt"),reward=self.total.sum(),
                      components=dict(zip(TERMS,self.total.tolist())))
            self.reset()
        return self.obs(),parts.sum(),ep,ticks,state


def worker(pipe,world,pair):
    try:
        e = Episode(world)
        e.begin(pair)
        pipe.send(e.s.data.qpos.copy())
        e.approach(pipe.recv())
        pipe.send(e.cue())
        while True:
            op,item = pipe.recv()
            if op == "close":
                return
            if op == "pick":
                if e.pick_step(item):
                    e.carry()
                pipe.send(e.cue())
            elif op == "train":
                t = TrainingEpisode(e)
                pipe.send((t.obs(), e.summary()))
            else:
                pipe.send(t.advance(item))
    except EOFError:
        raise
    except Exception:
        pipe.send(traceback.format_exc())
        raise
    finally:
        pipe.close()


def receive(pipe):
    answer = pipe.recv()
    if isinstance(answer,str):
        raise RuntimeError(answer)
    return answer


class Batch:
    def __init__(self,pairs):
        self.pairs = pairs
        self.n = len(pairs)
        self.address = np.array([address(a)+address(b) for a,b in pairs],np.int64)
        self.pipes,self.workers = [],[]
        world = Center()
        self.key = world.model_key
        ctx = mp.get_context("fork")
        for pair in pairs:
            parent,client = ctx.Pipe()
            proc = ctx.Process(target=worker,args=(client,world,pair),daemon=True)
            proc.start()
            client.close()
            self.pipes.append(parent)
            self.workers.append(proc)
        self.eye = Cameras()

    def collect(self):
        return [receive(p) for p in self.pipes]

    def request(self,op,items):
        for p,x in zip(self.pipes,items,strict=True):
            p.send((op,x))
        return self.collect()

    def observe(self,views):
        rgb,crop = zip(*(images(self.eye.frames(v[0]),v[1]) for v in views))
        return dict(rgb=np.stack(rgb),crop=np.stack(crop),addr=self.address,
                    command=np.stack([v[2] for v in views]))

    def prepare(self,pick_actor=None):
        survey = self.collect()
        for p,q in zip(self.pipes,survey):
            p.send(self.eye.frames(q)[0])
        cues = self.collect()
        if pick_actor is not None:
            import torch
            from .motion import PICK_END
            h = torch.zeros(self.n,128)
            with torch.inference_mode():
                for _ in range(PICK_END):
                    ob = self.observe(cues)
                    tensors = [torch.as_tensor(ob[key]) for key in ("rgb","crop","addr","command")]
                    a,h = pick_actor(*tensors,h)
                    cues = self.request("pick",a.numpy())
        views,self.starts = zip(*self.request("train",[None]*self.n))
        return self.observe(views) | dict(state=np.stack([v[3] for v in views]))

    def step(self,action):
        start = perf_counter()
        views,r,episodes,ticks,states = zip(*self.request("step",action))
        mid = perf_counter()
        obs = self.observe(views) | dict(state=np.stack([v[3] for v in views]))
        done = np.array([e is not None for e in episodes])
        eps = [e | dict(lane=i) for i,e in enumerate(episodes) if e is not None]
        return obs,np.array(r),done,np.stack(states),eps,sum(ticks),mid-start,perf_counter()-mid

    def close(self):
        self.eye.close()
        for p,w in zip(self.pipes,self.workers):
            if w.is_alive():
                p.send(("close",None))
            p.close()
        for w in self.workers:
            w.join()
