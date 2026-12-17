"""Small, resumable PPO runs. Save the exact source, metrics, and actor-only export."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import pynvml
import torch

from vial_task.model import inputs
from .episode import save_json, json_scalar
from .network import PPO, Settings
from .sampling import Batch, CASES, TERMS


def usage():
    return int(Path("/sys/fs/cgroup/cpu.stat").read_text().split()[1])*1e-6


def emit(file, row):
    file.write(json.dumps(row,default=json_scalar,allow_nan=False)+"\n")
    file.flush()


def copy_source(out):
    source = Path(__file__).parent
    folder = out/"source"
    folder.mkdir()
    for path in source.glob("*"):
        if path.is_file():
            shutil.copyfile(path,folder/path.name)


def run(args):
    wall = perf_counter()
    out = args.out
    out.mkdir()
    copy_source(out)
    pairs = [CASES[i%args.cases] for i in range(args.envs)]
    b = Batch(pairs)
    try:
        torch.set_num_threads(1)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(args.seed)
        pick = torch.jit.load(str(args.pick),map_location="cpu").eval() if args.pick else None
        obs = b.prepare(pick)
        save_json(out/"starts.json",b.starts)
        state_dim = obs["state"].shape[1]
        if args.resume:
            agent,initial = PPO.load(args.resume,lr=args.lr)
            assert agent.cfg.task == args.task and agent.state_dim == state_dim
            if args.std:
                agent.log_std.detach().add_(np.log(args.std/agent.cfg.std))
                agent.cfg.std = args.std
            if args.head_lr:
                agent.cfg.head_lr = args.head_lr
                agent.optimizer.param_groups[1]["lr"] = args.head_lr
        else:
            initial = 0
            cfg = Settings(task=args.task,seed=args.seed,std=args.std or .25,
                           lr=args.lr or .00025,head_lr=args.head_lr or .0025,
                           rollout=args.rollout,seq=args.seq,minibatch=args.minibatch)
            agent = PPO(state_dim,cfg)
        cfg = agent.cfg
        agent.reset(b.n)
        pynvml.nvmlInit()
        gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        spec = dict(settings=asdict(cfg),args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                    pairs=pairs,inputs=inputs("stock"),dynamics=b.key,visual=b.eye.key,
                    gpu=pynvml.nvmlDeviceGetName(gpu),torch=torch.__version__,cuda=torch.version.cuda,
                    cpu_max=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),initial=initial,
                    dependencies={str(p):sha256(p.read_bytes()).hexdigest() for p in
                                  [args.resume,args.pick] if p is not None},
                    setup_s=perf_counter()-wall)
        save_json(out/"config.json",spec)
        agent.save(out/f"step_{initial:03}.pt",initial)
        print(args.task,"initialized",spec["setup_s"],"seconds",pairs,flush=True)
        with (out/"metrics.jsonl").open("x") as metrics, (out/"episodes.jsonl").open("x") as episodes:
            for j in range(1,args.updates+1):
                begin = perf_counter()
                cpu = usage()
                update = initial+j
                actions,eps,util,memory = [],[],[],[]
                physics = render = inference = 0.
                ticks = 0
                for t in range(cfg.rollout):
                    start = perf_counter()
                    a = agent.act(obs)
                    inference += perf_counter()-start
                    obs,r,done,states,events,n,sim_s,rgb_s = b.step(a)
                    agent.record(r,done,np.zeros_like(done),states)
                    actions.append(a)
                    eps.extend(events)
                    for e in events:
                        emit(episodes,e | dict(update=update,t=t))
                    ticks += n
                    physics += sim_s
                    render += rgb_s
                    if t%8 == 0:
                        util.append(pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu)
                        memory.append(pynvml.nvmlDeviceGetMemoryInfo(gpu).used/2**30)
                collected = perf_counter()
                stats = agent.update(obs)
                trained = perf_counter()
                if j%args.save_every==0 or j==args.updates:
                    agent.save(out/f"step_{update:03}.pt",update)
                count = cfg.rollout*b.n
                length = perf_counter()-begin
                arr = np.stack(actions)
                results = {k:np.mean([e[k] for e in eps]) if eps else None for k in
                           ("strict","grasp","lift","collision","side","length","reward","peak_lift_mm")}
                reasons = Counter(e["reason"] for e in eps)
                pieces = {k:np.mean([e["components"][k] for e in eps]) for k in TERMS} if eps else {}
                row = dict(update=update,decisions=count,episodes=len(eps),reasons=reasons,
                           components=pieces,steps_s=count/length,collect_steps_s=count/(collected-begin),
                           physics_hz=ticks/physics,rgb_hz=2*count/render,wall_s=length,physics_s=physics,
                           rgb_s=render,inference_ms=1000*inference/cfg.rollout,update_s=trained-collected,
                           cpu_cores=(usage()-cpu)/length,gpu_pct=np.mean(util),gpu_gib=max(memory),
                           action_mean=arr.mean((0,1)),action_std=arr.std((0,1)),
                           saturation=(abs(arr)>.99).mean((0,1)),**results,**stats)
                emit(metrics,row)
                print(update,dict(reasons),"reward",results["reward"],"hz",round(row["steps_s"],1),
                      "kl",round(stats["approx_kl"],4),"clip",round(stats["clip_fraction"],3),flush=True)
        error = agent.export(out/"actor.pt",obs)
        save_json(out/"summary.json",dict(last=initial+args.updates,decisions=args.updates*cfg.rollout*b.n,
                                          wall_s=perf_counter()-wall,export_max_error=error))
        print("complete",args.out,"export error",error)
    finally:
        b.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--task",choices=["pick","place"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",type=Path)
    p.add_argument("--pick",type=Path,help="Frozen pick actor for physical place starts")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--envs",type=int,default=8)
    p.add_argument("--cases",type=int,choices=range(1,len(CASES)+1),default=1)
    p.add_argument("--rollout",type=int,default=128)
    p.add_argument("--seq",type=int,default=32)
    p.add_argument("--minibatch",type=int,default=256)
    p.add_argument("--updates",type=int,required=True)
    p.add_argument("--save-every",type=int,default=2)
    p.add_argument("--lr",type=float)
    p.add_argument("--head-lr",type=float)
    p.add_argument("--std",type=float)
    a = p.parse_args()
    if (a.task=="place") != bool(a.pick):
        p.error("Only Place requires a frozen Pick actor")
    run(a)


if __name__=="__main__":
    main()
