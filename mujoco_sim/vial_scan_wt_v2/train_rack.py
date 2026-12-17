"""Refine the direction-dependent post-scan seating bias on development prefixes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch
from torch import nn

from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.network import PPO
from vial_ppo_stock_v1.stroke import clipped_update,episodes
from vial_ppo_stock_v1.train import emit,usage
from .train_top_place import alignment,Batch,DIMS


class Seat(nn.Module):
    """The source rack is already in the requested order. Keep the RGB actor API."""

    def __init__(self,net,bias):
        super().__init__()
        self.base = net
        self.register_buffer("bias",bias)

    def forward(self,rgb,crop,addr,command,hidden):
        state = self.base.gru(self.base.encode(rgb,crop,addr),hidden)
        mean = self.base.mean(state,command)
        return (mean+self.bias[addr[:,0].long()]).tanh(),state


def fit_prior(root):
    """Estimate two local response matrices from noisy training trajectories."""
    logs = [json.loads(line) for line in (root/"episodes.jsonl").read_text().splitlines()]
    scale = json.loads((root/"config.json").read_text())["scale"]
    initial = []
    for rack in "AB":
        group = [r for r in logs if r["source"][0]==rack and r["support"]]
        x = np.asarray([r["parameters"] for r in group])*scale
        y = np.asarray([r["support"]["tube_base_in_slot_mm"][:2]+r["support"]["tube_axis_in_slot"][:2]
                        for r in group])*[1.,1.,1000.,1000.]
        w = np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0]
        initial.append(np.linalg.solve(w[1:].T,-w[0]))
    return np.asarray(initial)


def run(args):
    start = perf_counter()
    root = args.out
    root.mkdir()
    source = root/"source"
    source.mkdir()
    for f in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(f,source/f.name)
    prior = fit_prior(args.prior)
    batch = Batch(args)
    try:
        torch.set_num_threads(1)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        obs = batch.prepare()
        save_json(root/"starts.json",batch.starts)
        agent,initial = PPO.load(args.base)
        device,net = agent.device,agent.actor.eval()
        torch.manual_seed(args.seed)
        scale = torch.tensor([.045,.045,.07,.05],device=device)
        means = [nn.Parameter(torch.tensor(p,device=device,dtype=torch.float32)/scale) for p in prior]
        opts = [torch.optim.Adam([m],lr=args.lr) for m in means]
        idx = torch.tensor(batch.address[:,0],device=device)
        hashes = {str(f):sha256(f.read_bytes()).hexdigest() for f in
                  (args.base,args.scanner,args.pick,args.prior/"config.json",args.prior/"episodes.jsonl")}
        save_json(root/"config.json",dict(parents=hashes,prior=prior,scale=scale.tolist(),initial=initial,
            setup_s=perf_counter()-start,args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}))

        def export(k):
            bias = torch.zeros(2,6,device=device)
            bias[:,list(DIMS)] = torch.stack(means).detach()*scale
            torch.jit.save(torch.jit.script(Seat(net,bias).eval()),str(root/f"place_{k:03d}.pt"))
            torch.save(dict(parents=hashes,update=k,bias=bias,means=torch.stack(means).detach(),
                            optimizers=[o.state_dict() for o in opts],rng=torch.cuda.get_rng_state()),
                       root/f"search_{k:03d}.pt")
            return bias.tolist()

        export(0)
        with (root/"episodes.jsonl").open("x") as events,(root/"metrics.jsonl").open("x") as metrics:
            for k in range(1,args.updates+1):
                begin,cpu = perf_counter(),usage()
                noise = torch.randn(args.cases,len(DIMS),device=device)
                samples = torch.stack(means).detach()[idx]+torch.cat((noise,-noise))
                weights = net.feedback.weight.detach().repeat(batch.n,1,1)
                weights[:,list(DIMS),:4] += (samples*scale/net.units[list(DIMS)])[:,:,None]
                rows,timing = episodes(batch,obs,net,weights)
                for r,s in zip(rows,samples,strict=True):
                    r["components"]["center"] = alignment(r)
                    r["reward"] += r["components"]["center"]
                    emit(events,r | dict(update=k,parameters=s.tolist()))
                scores = torch.tensor([r["reward"] for r in rows],device=device,dtype=torch.float32)
                stats = [clipped_update(means[i],opts[i],samples[idx==i],scores[idx==i]) for i in range(2)]
                bias = export(k)
                elapsed = perf_counter()-begin
                count = Counter(r["reason"] for r in rows)
                emit(metrics,dict(update=k,episodes=batch.n,reasons=count,shift=bias,reward=float(scores.mean()),
                     decisions=timing["decisions"],ticks=timing["ticks"],steps_s=timing["decisions"]/elapsed,
                     cpu_cores=(usage()-cpu)/elapsed,wall_s=elapsed,per_rack=stats))
                print(k,dict(count),round(float(scores.mean()),4),np.array(bias).round(4).tolist(),
                      round(elapsed,2),flush=True)
        shutil.copyfile(root/f"place_{k:03d}.pt",root/"actor.pt")
        save_json(root/"summary.json",dict(wall_s=perf_counter()-start,update=k,shift=bias))
    finally:
        batch.close()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",required=True,choices=["stock"])
    for name in ("base","pick","scanner","prior","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--cases",type=int,choices=(2,8),default=8)
    p.add_argument("--lr",type=float,default=.045)
    p.add_argument("--seed",type=int,default=274)
    p.add_argument("--updates",type=int,required=True)
    run(p.parse_args())
