"""Episodic PPO refinement of the recurrent actor's command-basis weights.

The sampled action is a subset of actor coefficients held over one trajectory.
The RGB network still observes and commands at 30 Hz. The distribution mean
is folded into that same network at export. No alternate execution path.
"""
import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.distributions import Normal
import pynvml

from .episode import save_json
from .network import PPO
from .sampling import Batch, CASES, receive
from .train import copy_source, emit, usage


@torch.no_grad()
def episodes(batch, first, actor, weights):
    n = batch.n
    memory = torch.zeros(n,128,device=weights.device)
    alive = list(range(n))
    rows = [None]*n
    obs = first
    ticks = decisions = 0
    physics = render = inference = 0.
    while alive:
        start = perf_counter()
        rgb,crop,addr,cmd = [torch.as_tensor(obs[k],device=weights.device)
                             for k in ("rgb","crop","addr","command")]
        h = actor.gru(actor.encode(rgb,crop,addr),memory[alive])
        memory[alive] = h
        feedback = torch.bmm(weights[alive],actor.basis(cmd)[:,:,None]).squeeze(-1)
        actions = ((actor.mu(h)+feedback)*actor.units).tanh().cpu().numpy()
        inference += perf_counter()-start
        start = perf_counter()
        for i,a in zip(alive,actions,strict=True):
            batch.pipes[i].send(("step",a))
        views,remaining = [],[]
        for i in alive:
            view,r,ep,count,state = receive(batch.pipes[i])
            decisions += 1
            ticks += count
            if ep is None:
                views.append(view)
                remaining.append(i)
            else:
                rows[i] = ep | dict(lane=i)
        physics += perf_counter()-start
        alive = remaining
        if alive:
            start = perf_counter()
            obs = batch.observe(views)
            obs["addr"] = batch.address[alive]
            render += perf_counter()-start
    return rows,dict(ticks=ticks,decisions=decisions,physics_s=physics,rgb_s=render,
                     inference_s=inference,physics_hz=ticks/physics,rgb_hz=2*(decisions-n)/render)


def clipped_update(mean,optimizer,actions,score):
    # A one-action episode. Use the batch mean as the baseline.
    advantage = (score-score.mean())/(score.std(unbiased=False)+1e-8)
    old = Normal(mean.detach().clone(),1.).log_prob(actions).sum(-1)
    history = []
    for _ in range(4):
        log_ratio = Normal(mean,1.).log_prob(actions).sum(-1)-old
        ratio = log_ratio.exp()
        loss = -torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_([mean],.5,error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            history.append([loss.item(),grad.item(),(ratio-1.-log_ratio).mean().item(),
                            (abs(ratio-1.)>.2).float().mean().item()])
    return dict(zip(("actor_loss","grad_norm","approx_kl","clip_fraction"),np.mean(history,axis=0)))


def run(args):
    start = perf_counter()
    out = args.out
    out.mkdir()
    copy_source(out)
    pairs = [CASES[i%args.cases] for i in range(args.envs)]
    if args.scanner:
        from .post_scan import PostScanBatch,seat_bonus,calibrate
        batch = PostScanBatch(pairs,args.pick,args.scanner,out,args.cases)
    else:
        batch = Batch(pairs)
    try:
        torch.set_num_threads(1)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if args.scanner:
            obs = batch.prepare()
            visual = "printed_curve"
        else:
            pick = torch.jit.load(str(args.pick),map_location="cpu").eval() if args.pick else None
            obs = batch.prepare(pick)
            visual = batch.eye.key
        save_json(out/"starts.json",batch.starts)
        agent,initial = PPO.load(args.base)
        task = agent.cfg.task
        if (task=="place") != bool(args.pick):
            raise ValueError("A physical start from Pick is required only for Place")
        torch.manual_seed(args.seed)
        net = agent.actor.eval()
        # Choose direct coefficients in the existing action head. Explore a
        # coherent lift target and aperture or the final seated position.
        if args.scanner:
            calibrate(net)
            indices = [(0,0),(1,0),(3,0),(4,0),(2,2)]
            std = [.16,.16,.15,.13,.055/3.2]
        elif args.alignment:
            assert task=="place"
            indices = [(1,0),(3,0)]
            std = [.28,.55]
        elif task=="pick":
            indices = [(2,2),(5,3)]
            std = [.50/3.2,.28]
        else:
            indices = [(2,2)]
            std = [.145/3.2]
        axis,feature = zip(*indices)
        tied = len(indices)-1 if args.scanner else len(indices) if args.alignment else 0
        scale = torch.tensor(std,device=agent.device)/net.units[list(axis)]
        weights = net.feedback.weight.detach().clone()
        center = weights[axis,feature]
        mean = torch.nn.Parameter(center/scale)
        optimizer = torch.optim.Adam([mean],lr=args.lr)
        offset = 0
        if args.resume:
            previous = torch.load(args.resume,map_location=agent.device,weights_only=True)
            if previous["base"] != str(args.base):
                raise ValueError("Use the original base checkpoint")
            mean.detach().copy_(previous["mean"])
            optimizer.load_state_dict(previous["optimizer"])
            offset = previous["update"]
            torch.cuda.set_rng_state(previous["rng"].cpu())
        pynvml.nvmlInit()
        gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        save_json(out/"config.json",dict(mode="episodic_ppo",task=task,pairs=batch.pairs,initial=initial,
            args={k:str(x) if isinstance(x,Path) else x for k,x in vars(args).items()},
            indices=indices,std=std,start=mean.detach().tolist(),scale=scale.tolist(),offset=offset,
            dynamics=batch.key,visual=visual,setup_s=perf_counter()-start))
        with (out/"episodes.jsonl").open("x") as events,(out/"metrics.jsonl").open("x") as metrics:
            for k in range(offset+1,offset+args.updates+1):
                begin = perf_counter()
                cpu = usage()
                # Paired Gaussian draws keep positive and negative changes balanced.
                noise = torch.randn(batch.n//2,len(indices),device=agent.device)
                samples = mean.detach()+torch.cat((noise,-noise))
                w = weights.repeat(batch.n,1,1)
                w[:,axis,feature] = samples*scale
                if tied:
                    w[:,list(axis[:tied]),:4] = (weights[list(axis[:tied]),:4]+
                        (samples*scale-center)[:,:tied,None])
                rows,timing = episodes(batch,obs,net,w)
                if args.scanner:
                    # Post-scan lanes render inside the worker. Only observation
                    # stacking remains in the parent, so separate rates would be misleading.
                    timing = dict(ticks=timing["ticks"],decisions=timing["decisions"],
                                  inference_s=timing["inference_s"],
                                  worker_physics_and_rgb_s=timing["physics_s"],
                                  stack_s=timing["rgb_s"])
                    for r in rows:
                        r["components"]["center"] = seat_bonus(r)
                        r["reward"] += r["components"]["center"]
                elif args.alignment:
                    for r in rows:
                        bonus = 0.
                        if r["strict"]:
                            seat = r["support"]
                            xy = np.linalg.norm(seat["tube_base_in_slot_mm"][:2])
                            lean = 43.6*np.linalg.norm(seat["tube_axis_in_slot"][:2])
                            clearance = (12.095-11.8)/2
                            bonus = 4*np.exp(-xy/clearance)+3*np.exp(-lean/clearance)
                        r["components"]["center"] = bonus-.20*r["divider_ticks"]
                        r["reward"] += r["components"]["center"]
                returns = torch.tensor([r["reward"] for r in rows],device=agent.device,dtype=torch.float32)
                for r,s in zip(rows,samples):
                    emit(events,r | dict(update=k,parameters=s.tolist()))
                before = perf_counter()
                stats = clipped_update(mean,optimizer,samples,returns)
                net.feedback.weight.detach()[axis,feature] = mean.detach()*scale
                if tied:
                    net.feedback.weight.detach()[list(axis[:tied]),:4] = (weights[list(axis[:tied]),:4]+
                        (mean.detach()*scale-center)[:tied,None])
                if k%args.save_every==0 or k==offset+args.updates:
                    agent.save(out/f"step_{initial+k:03}.pt",initial+k)
                    with (out/f"search_{k:03}.pt").open("xb") as handle:
                        torch.save(dict(update=k,base=str(args.base),mean=mean.detach(),
                                        optimizer=optimizer.state_dict(),rng=torch.cuda.get_rng_state()),handle)
                total = perf_counter()-begin
                reasons = Counter(r["reason"] for r in rows)
                scores = {key:np.mean([r[key] for r in rows]) for key in
                          ("strict","grasp","lift","side","collision","reward","length")}
                values = (mean.detach()*torch.tensor(std,device=agent.device)).cpu().numpy()
                report = dict(update=k,episodes=batch.n,reasons=reasons,mean=values,wall_s=total,
                            steps_s=timing["decisions"]/total,update_s=perf_counter()-before,
                            gpu_pct=pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu,
                            gpu_gib=pynvml.nvmlDeviceGetMemoryInfo(gpu).used/2**30,
                            cpu_cores=(usage()-cpu)/total,**scores,**timing,**stats)
                emit(metrics,report)
                print(k,dict(reasons),round(scores["reward"],3),values,round(total,2),flush=True)
        err = agent.export(out/"actor.pt",obs)
        save_json(out/"summary.json",dict(wall_s=perf_counter()-start,export_max_error=err,last=k))
    finally:
        batch.close()


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips",choices=["stock"],required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--pick",type=Path)
    p.add_argument("--alignment",action="store_true")
    p.add_argument("--scanner",type=Path)
    p.add_argument("--resume",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--envs",type=int,default=8)
    p.add_argument("--cases",choices=[1,2,4,8],type=int,default=4)
    p.add_argument("--seed",type=int,default=80)
    p.add_argument("--lr",type=float,default=.115)
    p.add_argument("--updates",type=int,required=True)
    p.add_argument("--save-every",type=int,default=2)
    args = p.parse_args()
    if args.scanner and (not args.pick or args.alignment):
        p.error("--scanner requires a frozen Pick and selects its own placement coefficients")
    if args.envs%(2*args.cases):
        p.error("Use paired lanes for each order")
    run(args)
