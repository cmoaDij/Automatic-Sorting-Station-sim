"""Warm-start a recurrent actor, then optimize it with on-policy MuJoCo rollouts."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import shutil

import cv2
import mujoco
import numpy as np
import torch

from vial_ppo_stock_v1.episode import save_json, json_scalar
from vial_ppo_stock_v1.network import PPO, Settings
from .sampling import Batch, CASES
from .station import ROOT, COUNT


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def emit(stream,entry):
    stream.write(json.dumps(entry,default=json_scalar,allow_nan=False)+"\n")
    stream.flush()


def snapshot(out):
    # Capture all inputs changed for this run, including the live actor,
    # judge, optimizer, rollout and registration code.
    folder=out/"source"
    paths=[]
    for package in ("handoff_v5","vial_ppo_stock_v1","vial_ppo_v2","vial_task","vial_rgb_eval_v2",
                    "vial_stock_center_v1","vial_stock_center_v4","vial_fast_rgb_v1","mj_station"):
        for f in sorted((ROOT.parent/package).glob("*")):
            if f.suffix in {".py",".c",".json",".h"} and f.is_file():
                target=folder/f.relative_to(ROOT.parent)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(f,target)
                paths.append(f)
    return {str(p.relative_to(ROOT.parent)):digest(p) for p in paths}


def run(a):
    start=perf_counter()
    out=a.out
    out.mkdir(exist_ok=False,parents=True)
    sources=snapshot(out)
    pairs=[CASES[i] for i in a.lanes]
    b=Batch(pairs,a.seed,not a.no_photo,side_map=a.side_map)
    try:
        torch.set_num_threads(1)
        torch.manual_seed(a.seed)
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        frozen=torch.jit.load(str(a.pick),map_location="cpu").eval() if a.pick else None
        obs=b.prepare(frozen)
        save_json(out/"starts.json",b.starts)
        state_dim=obs["state"].shape[1]
        if a.resume:
            agent,initial=PPO.load(a.resume)
            assert agent.cfg.task==a.task and state_dim==agent.state_dim
        else:
            initial=0
            cfg=Settings(task=a.task,seed=a.seed,std=a.std,lr=a.lr,head_lr=a.head_lr,
                         rollout=a.rollout,seq=a.seq,minibatch=a.minibatch,epochs=a.epochs)
            agent=PPO(state_dim,cfg)
            warm=torch.jit.load(str(a.warm),map_location="cpu")
            expected=torch.tensor([.08,.08,.16,.065,.065,.75] if a.task=="pick"
                                  else [.05,.05,.07,.04,.04,.38])
            if not torch.equal(warm.units,expected):
                raise ValueError("Incompatible actor task")
            agent.actor.load_state_dict(warm.state_dict())
        cfg=agent.cfg
        before={k:v.detach().clone() for k,v in agent.actor.named_parameters()}
        agent.reset(b.n)
        conf=dict(settings=asdict(cfg),seed=a.seed,pairs=pairs,updates=a.updates,initial=initial,
                  photo=not a.no_photo,inventory=COUNT,marks=[m.record() for m in b.marks],
                  pixel_map=digest(a.side_map) if a.side_map else None,
                  device=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
                  mujoco=mujoco.__version__,cv=cv2.__version__,dynamics=b.key,visual=b.eye.key,
                  source=sources,sha256={str(p):digest(p) for p in (a.warm,a.pick,a.resume) if p},
                  setup_s=perf_counter()-start)
        save_json(out/"config.json",conf)
        agent.save(out/f"step_{initial:03}.pt",initial)
        print(a.task,"ready",round(conf["setup_s"],1),pairs,flush=True)
        decisions=cfg.rollout*b.n
        total=Counter()
        with (out/"metrics.jsonl").open("x") as metrics,(out/"episodes.jsonl").open("x") as episodes:
            for i in range(1,a.updates+1):
                tick=perf_counter()
                j=initial+i
                eps=[]
                physics=render=0.
                for t in range(cfg.rollout):
                    action=agent.act(obs)
                    obs,reward,done,last,events,n,sim_s,rgb_s=b.step(action)
                    agent.record(reward,done,np.zeros_like(done),last)
                    eps.extend(events)
                    for e in events:
                        emit(episodes,e | dict(update=j,t=t))
                    physics+=sim_s
                    render+=rgb_s
                stats=agent.update(obs)
                delta={k:float((v-before[k]).detach().norm()) for k,v in agent.actor.named_parameters()}
                reasons=Counter(e["reason"] for e in eps)
                total.update(reasons)
                averages={k:float(np.mean([e[k] for e in eps])) if eps else None for k in
                          ("strict","grasp","lift","collision","side","length","reward","peak_lift_mm")}
                elapsed=perf_counter()-tick
                row=dict(update=j,decisions=decisions,episodes=len(eps),reasons=reasons,delta=delta,
                         wall_s=elapsed,steps_s=decisions/elapsed,physics_s=physics,rgb_s=render,
                         wrist_keyframes=dict(b.stats),**stats,**averages)
                emit(metrics,row)
                b.stats.clear()
                print(j,dict(reasons),"hz",round(decisions/elapsed,1),"kl",round(stats["approx_kl"],5),
                      "clip",round(stats["clip_fraction"],3),"reward",averages["reward"],flush=True)
                if i%a.save_every==0 or i==a.updates:
                    agent.save(out/f"step_{j:03}.pt",j)
                    error=agent.export(out/f"actor_{j:03}.pt",obs)
                    if error>1e-4:
                        raise RuntimeError(f"TorchScript verification failed at {j} with {error}")
        shutil.copyfile(out/f"actor_{j:03}.pt",out/"actor.pt")
        if not any(d>0 and k.startswith("cnn.") for k,d in delta.items()):
            raise RuntimeError("No PPO update to the vision network")
        save_json(out/"summary.json",dict(last=j,decisions=a.updates*decisions,
                  episodes=sum(total.values()),reasons=total,delta=delta,wall_s=perf_counter()-start,
                  export_max_error=error,actor_sha256=digest(out/"actor.pt")))
        print("complete",j,error,flush=True)
    finally:
        b.close()


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=["pick","place"],required=True)
    p.add_argument("--out",type=Path,required=True)
    init=p.add_mutually_exclusive_group(required=True)
    init.add_argument("--warm",type=Path)
    init.add_argument("--resume",type=Path)
    p.add_argument("--pick",type=Path)
    p.add_argument("--seed",type=int,default=1217)
    p.add_argument("--lanes",nargs="+",type=int,choices=range(len(CASES)),default=list(range(len(CASES))))
    p.add_argument("--rollout",type=int,default=128)
    p.add_argument("--seq",type=int,default=32)
    p.add_argument("--minibatch",type=int,default=256)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--updates",type=int,required=True)
    p.add_argument("--save-every",type=int,default=4)
    p.add_argument("--lr",type=float,default=.000025)
    p.add_argument("--head-lr",type=float,default=.00022)
    p.add_argument("--std",type=float,default=.105)
    p.add_argument("--no-photo",action="store_true")
    p.add_argument("--side-map",type=Path,help="Use registered D415 reference pixels as the instruction")
    a=p.parse_args()
    if (a.task=="place")!=bool(a.pick) or min(a.updates,a.save_every)<1:
        p.error("Only placement requires frozen pick weights. Use a positive update count.")
    run(a)


if __name__=="__main__":
    main()
