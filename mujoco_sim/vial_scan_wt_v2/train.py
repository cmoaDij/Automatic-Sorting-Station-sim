"""On-policy categorical PPO over measured wrist RGB, overhead RGB and device receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from vial_ppo_stock_v1.episode import save_json
from .policy import Encoder,Ranking,Scanner,WIDTH,N,HOME
from .vision import OFFSETS

SLOTS = ("AF5","BF6","AJ5")
GAMMA, LAMBDA, CLIP = .95,.95,.2


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_rows(folders,source):
    files = sorted((p for f in folders for p in f.glob(source+"_*.npz")),key=lambda p:p.name)
    if [f.name for f in files] != [f"{source}_{i:02d}.npz" for i in range(N)]:
        raise ValueError(f"Incomplete optical table for {source}")
    return files


class Bank:
    def __init__(self,folders,encoder,device):
        self.device = device
        self.hashes = {}
        wrists,top,hits,occluded = [],[],[],[]
        for code in SLOTS:
            for f in load_rows(folders,code):
                self.hashes[str(f)] = sha(f)
                with np.load(f) as row:
                    w = row["wrist"]
                    wrists.append(encoder.profile(torch.as_tensor(w,device=device)))
                    top.append(row["top"])
                    hits.append(row["read"])
                    # For diagnostics only. A rotationally hidden print is
                    # compared against the same stationary view at -90 degrees.
                    occluded.append(np.all(w==w[90],axis=(1,2)))
        self.tex = torch.stack(wrists).reshape(len(SLOTS),N,360,-1)
        self.pose = encoder.pose(torch.as_tensor(np.stack(top),device=device)).reshape(len(SLOTS),N)
        self.detect = torch.as_tensor(np.stack(hits),device=device).reshape(len(SLOTS),N,360)
        self.hidden = torch.as_tensor(np.stack(occluded),device=device).reshape(len(SLOTS),N,360)
        assert (self.pose==torch.arange(N,device=device)).all()
        self.bins = torch.arange(N,device=device)
        deg = torch.as_tensor(OFFSETS,device=device)
        ramp = (deg[:,None]-deg).abs()*torch.pi/180.*120*1.5/1.8
        self.seconds = (ramp.ceil().clamp_min(24.)+8.)/120.

    @torch.no_grad()
    def collect(self,agent,episodes,validation=False,baseline=False):
        device = self.device
        if validation:
            start = torch.arange(360,device=device)
            order = torch.full_like(start,2)
        else:
            start = torch.randint(360,(episodes,),device=device)
            order = torch.randint(2,(episodes,),device=device)
        current = torch.full_like(start,HOME)
        seen = torch.zeros((len(order),N),device=device,dtype=torch.bool)
        active = ~self.detect[order,current,start]
        hidden = active & self.hidden[order,current,start]
        needed = active.clone()
        counts = torch.zeros_like(order)
        timer = torch.zeros(len(order),device=device)
        rows = []
        path = [current]
        fixed = [*range(HOME+1,N),*range(HOME-1,-1,-1)]
        for k in range(N-1):
            if not active.any():
                break
            pose = self.pose[order,current]
            seen = seen.scatter(1,pose[:,None],True)
            features = self.tex[order,current,start]
            logits = agent.rank(features,pose,seen)
            if validation:
                action = torch.full_like(start,fixed[k]) if baseline else logits.argmax(1)
            else:
                dist = Categorical(logits=logits)
                action = dist.sample()
            elapsed = self.seconds[current,action]
            match = self.detect[order,action,start]
            if not validation:
                # No angular supervision. Reward the actual receipt and charge
                # time according to the same bounded cubic turn used in physics.
                reward = match.float()-.075*elapsed
                rows.append((features,pose,seen,action,dist.log_prob(action),
                             agent.value(features,pose,seen),reward,active))
            timer += elapsed*active
            counts += active
            current = torch.where(active,action,current)
            path.append(current)
            active = active & ~match
        d = dict(episodes=len(order),needed=int(needed.sum()),hidden=int(hidden.sum()),
                 hidden_by8=int((hidden & (counts<=8) & ~active).sum()),
                 visible_by1=int((needed & ~hidden & (counts==1) & ~active).sum()),
                 by8=int((needed & (counts<=8) & ~active).sum()),
                 solved=int((needed & ~active).sum()),missed=int(active.sum()),
                 mean_turns=float(counts[needed].float().mean()),
                 mean_s=float(timer[needed].mean()),max_s=float(timer.max()))
        if validation:
            return d,dict(degrees=(start-180).tolist(),moves=counts.tolist(),
                          indices=torch.stack(path,1).tolist(),failed=(start[active]-180).tolist())
        x,p,h,a,logp,v,r,valid = [torch.stack(t) for t in zip(*rows)]
        gae = torch.empty_like(v)
        for k in reversed(range(len(rows))):
            gae[k] = r[k]-v[k]
            if k+1<len(rows):
                gae[k] += GAMMA*valid[k+1]*(v[k+1]+LAMBDA*gae[k+1])
        return d, [t[valid] for t in (x,p,h,a,logp,gae,v+gae)]


class Agent:
    def __init__(self,lr,device):
        self.rank = Ranking().to(device)
        self.critic = nn.Sequential(nn.Linear(2*WIDTH+N+1,96),nn.Tanh(),
                                    nn.Linear(96,64),nn.Tanh(),nn.Linear(64,1)).to(device)
        self.params = list(self.rank.parameters()) + list(self.critic.parameters())
        self.opt = torch.optim.Adam(self.params,lr=lr,eps=1e-5)

    def value(self,x,p,h):
        cond = torch.cat([x,p[:,None].float()/N,h.float()],1)
        return self.critic(cond).squeeze(1)

    def update(self,batch,args,entropy):
        x,p,h,action,logp,adv,returns = batch
        adv = (adv-adv.mean())/(adv.std()+1e-8)
        stats = []
        for _ in range(args.epochs):
            for i in torch.randperm(len(x),device=x.device).split(args.minibatch):
                dist = Categorical(logits=self.rank(x[i],p[i],h[i]))
                diff = dist.log_prob(action[i])-logp[i]
                ratio = diff.exp()
                pg = -torch.min(adv[i]*ratio,adv[i]*ratio.clamp(1-CLIP,1+CLIP)).mean()
                val = (self.value(x[i],p[i],h[i])-returns[i]).square().mean()
                ent = dist.entropy().mean()
                self.opt.zero_grad(set_to_none=True)
                (pg+.5*val-entropy*ent).backward()
                norm = nn.utils.clip_grad_norm_(self.params,.5,error_if_nonfinite=True)
                self.opt.step()
                with torch.no_grad():
                    stats.append(torch.stack([pg,val,ent,norm,(ratio-1-diff).mean(),
                                              ((ratio-1).abs()>CLIP).float().mean()]))
        return dict(zip(("policy","value","entropy","grad_norm","kl","clip_fraction"),
                        torch.stack(stats).mean(0).tolist()))


def train(args):
    t = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(args.out)
    out.mkdir()
    copy = out/"source"
    copy.mkdir()
    for f in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(f,copy/f.name)
    top = np.load(args.calibration)
    assert np.array_equal(top["offsets"],OFFSETS)
    encoder = Encoder(top["templates"]).to(args.device)
    bank = Bank([Path(f) for f in args.table],encoder,args.device)
    agent = Agent(args.lr,args.device)
    idx = count = 0
    if args.resume:
        ck = torch.load(args.resume,map_location=args.device,weights_only=True)
        agent.rank.load_state_dict(ck["rank"])
        agent.critic.load_state_dict(ck["critic"])
        agent.opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["cpu_rng"].cpu())
        if args.device=="cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        idx,count = ck["update"],ck["decisions"]
    save_json(out/"config.json",dict(args=vars(args),table=bank.hashes,
        reference=sha(Path(args.calibration)),train=SLOTS[:2],development=SLOTS[2],offsets=OFFSETS,
        seed=args.seed,gamma=GAMMA,gae=LAMBDA,clip=CLIP,torch=torch.__version__,
        device=torch.cuda.get_device_name() if args.device=="cuda" else "cpu",initial=idx))
    base,detail = bank.collect(agent,360,True,True)
    save_json(out/"fixed.json",dict(metrics=base,**detail))
    with (out/"metrics.jsonl").open("x") as stream:
        for k in range(idx,args.updates+1):
            record = dict(update=k)
            if k!=idx:
                record["train"],batch = bank.collect(agent,args.episodes)
                count += len(batch[0])
                record["ppo"] = agent.update(batch,args,.012-.010*k/args.updates)
            if k%10==0 or k in (idx,args.updates):
                metrics,detail = bank.collect(agent,360,True)
                record["dev"] = metrics
                print(k,count,metrics,round(perf_counter()-t,2),flush=True)
                save_json(out/f"dev_{k:03d}.json",dict(metrics=metrics,**detail))
            if k%25==0 or k in (idx,args.updates):
                torch.save(dict(rank=agent.rank.state_dict(),critic=agent.critic.state_dict(),
                    optimizer=agent.opt.state_dict(),update=k,decisions=count,cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if args.device=="cuda" else None),
                    out/f"step_{k:03d}.pt")
                export = torch.jit.script(Scanner(encoder,agent.rank).eval())
                torch.jit.save(export,str(out/f"actor_{k:03d}.pt"))
                agent.rank.train()
            record.update(decisions=count,wall_s=perf_counter()-t)
            stream.write(json.dumps(record,allow_nan=False)+"\n")
            stream.flush()
    shutil.copyfile(out/f"actor_{args.updates:03d}.pt",out/"actor.pt")
    save_json(out/"summary.json",dict(wall_s=perf_counter()-t,updates=args.updates,
              decisions=count,dev=metrics,fixed=base,actor=sha(out/"actor.pt")))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--calibration",default="calibration01/top.npz")
    p.add_argument("--table",nargs="+",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--resume")
    p.add_argument("--seed",type=int,default=213)
    p.add_argument("--episodes",type=int,default=768)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--minibatch",type=int,default=1024)
    p.add_argument("--updates",type=int,default=150)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    train(p.parse_args())
