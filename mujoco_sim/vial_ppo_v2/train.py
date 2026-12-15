"""Small fixed-budget PPO updates and paired deterministic probes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import os
from time import perf_counter

import numpy as np
import pynvml
import torch

from vial_ppo_v1.train import iteration, log, cpu_capacity
from .environment import Pick
from .learn import Config, PPO
from .starts import Case, HISTORIC

A = "AF5"
AXIS = [Case(A), Case(A,.1),Case(A,-.1),Case(A,0,.1),Case(A,0,-.1)]
DIAG = [(x,y) for x in (.1,-.1) for y in (.1,-.1)]


def cases(name):
    if name == "center":
        return [Case(A)]*8
    if name == "axis":
        return AXIS + [Case(A),Case(A,.1),Case(A,-.1)]
    if name == "early":
        return [Case(A,x,y,.6) for x,y in DIAG]+[Case(A,height=.6),Case(A),
                                                    Case("BG7",height=.6),Case("BJ5",height=.6)]
    if name == "risk":
        return [Case(A,x,y,2.) for x,y in DIAG]+[Case(src,*xy,2.) for src,xy in HISTORIC.items()]+[
            Case("BG7",height=2.),Case("BJ5",height=2.)]
    if name == "mixed":
        return AXIS+[Case(A,height=2.),Case("BG7",height=2.),Case("BJ5",height=2.)]
    raise ValueError(name)


def evaluate(env, agent, out):
    out.mkdir()
    obs = env.reset()
    agent.reset(env.n)
    records, history = {}, []
    for _ in range(env.horizon):
        action = agent.predict(obs)
        obs, reward, term, trunc, info = env.step(action)
        h = info["history"]
        history.append({k:h[k] for k in ("command","command_pose","joints","applied_ctrl","filtered","ticks",
                        "xyz_error_mm","lift_mm","judge","stamp","uv","solves","pieces","cmds")} |
                       dict(action=action,reward=reward))
        for e in info["episodes"]:
            records.setdefault(e["lane"],e)
        if len(records)==env.n:
            break
    for i in range(env.n):
        e = records[i]
        data = {k:np.stack([s[k][i] for s in history[:e["length"]]]) for k in history[0]}
        np.savez_compressed(out/f"lane_{i}.npz",**data)
        log(out/"episodes.jsonl",e)
        print(i,e["case"],e["reason"],"lift",round(e["peak_lift_mm"],2),"start",e["lift_onset"],
              "hold",e["hold_ticks"],"span",round(e["hold_span_mm"],3),"side",e["side_ticks"],flush=True)


def run(args, env):
    if args.resume:
        agent, first = PPO.load(args.resume,lr=args.lr)
        if args.head_lr is not None:
            agent.optimizer.param_groups[1]["lr"] = agent.cfg.head_lr = args.head_lr
    else:
        cfg = Config(std=args.std,lr=args.lr or .00004,head_lr=args.head_lr or .004,
                     anticipate=args.anticipate,align=args.align)
        agent = PPO.warm_start(args.base,cfg)
        first = 0
    record = dict(args=vars(args),ppo=asdict(agent.cfg),env=env.spec,first_update=first,
                  hardware=torch.cuda.get_device_name(),torch=torch.__version__)
    (args.out/"config.json").write_text(json.dumps(record,default=str,indent=2))
    if args.before:
        evaluate(env,agent,args.out/"before")
    obs = env.reset()
    agent.reset(env.n)
    save = lambda u: agent.save(args.out/f"step_{u:03d}.pt",u)
    if not args.resume:
        save(first)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for j in range(1,args.updates+1):
            t0 = perf_counter()
            u = first+j
            obs, row = iteration(args,env,agent,obs,u,pool,cpu_capacity())
            if j%4==0 or j==args.updates:
                save(u)
            row.update(wall_s=perf_counter()-t0,feedback=agent.actor.feedback.weight.detach().cpu().tolist())
            log(args.out/"metrics.jsonl",row)
            print(u,"sps",round(row["sps"],1),"return",row["episode_reward"],"lift",row["peak_lift_mm"],
                  "success",row["strict_rate"],"KL",row["approx_kl"],"Z",np.round(row["feedback"][2],4),flush=True)
    if args.updates:
        error = agent.export(args.out/"actor.pt",obs)
        log(args.out/"export.json",dict(max_error=error))
    evaluate(env,agent,args.out/"after")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",required=True,choices=["slim"])
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--updates",type=int,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--base",type=Path,default=Path("../outputs/m2_pick_ppo_v1/resume/step_018.pt"))
    p.add_argument("--before",action="store_true")
    p.add_argument("--bank",choices=["center","axis","early","risk","mixed"],default="axis")
    p.add_argument("--objective",choices=["agent","control","bounded","stationary","hybrid"],default="agent")
    p.add_argument("--anticipate",action="store_true")
    p.add_argument("--align",action="store_true")
    p.add_argument("--lr",type=float)
    p.add_argument("--head-lr",type=float)
    p.add_argument("--std",type=float,default=.14)
    p.add_argument("--seed",type=int,default=42)
    a = p.parse_args()
    a.out.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.allow_tf32 = False
    pynvml.nvmlInit()
    batch = cases(a.bank)
    a.envs = len(batch)
    if a.resume:
        config = torch.load(a.resume,weights_only=True,map_location="cpu")["cfg"]
        a.align = config.get("align",False)
        a.anticipate = config.get("anticipate",False)
    env = Pick(a.envs,a.tips,batch,a.objective,align=a.align)
    try:
        run(a,env)
    finally:
        env.close()
        pynvml.nvmlShutdown()
