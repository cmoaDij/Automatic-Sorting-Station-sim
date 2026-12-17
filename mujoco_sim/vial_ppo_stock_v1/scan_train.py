"""On-policy discrete PPO in a calibrated optical model of the scanner."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .episode import save_json
from .scan_policy import HORIZON,INPUTS,STEPS,ScanActor,observation,targets
from .train import copy_source,emit

GAMMA = .97
GAE = .95
CLIP = .2


def utility(success,travel,old_deg,new_deg,final):
    # A matching optical decode is the objective. Angular progress is a
    # simulator-only shaping term, and makes no contribution to inference.
    d0 = old_deg.abs().clamp_max(100)
    d1 = new_deg.abs().clamp_max(100)
    return success.float()-.06-.0004*travel.abs()+.006*(d0-d1)-.5*(~success)*final


class Agent:
    def __init__(self,lr,device):
        self.device = device
        self.actor = ScanActor().to(device)
        self.critic = nn.Sequential(nn.Linear(INPUTS,96),nn.Tanh(),nn.Linear(96,64),
                                    nn.Tanh(),nn.Linear(64,1)).to(device)
        self.params = list(self.actor.parameters())+list(self.critic.parameters())
        self.opt = torch.optim.Adam(self.params,lr=lr,eps=1e-5)

    def save(self,out,step):
        torch.save(dict(actor=self.actor.state_dict(),critic=self.critic.state_dict(),
                        optimizer=self.opt.state_dict(),step=step),out/f"step_{step:03d}.pt")

    def export(self,path):
        module = torch.jit.script(self.actor.eval())
        torch.jit.save(module,str(path))
        self.actor.train()

    def update(self,batch,epochs,minibatch,entropy):
        x,blocked,action,old_logp,adv,returns = batch
        adv = (adv-adv.mean())/(adv.std()+1e-8)
        stats = []
        for _ in range(epochs):
            for i in torch.randperm(len(x),device=self.device).split(minibatch):
                dist = Categorical(logits=self.actor(x[i],blocked[i]))
                delta = dist.log_prob(action[i])-old_logp[i]
                ratio = torch.exp(delta)
                surrogate = torch.minimum(adv[i]*ratio,adv[i]*ratio.clamp(1-CLIP,1+CLIP))
                values = self.critic(x[i])[:,0]
                critic = (values-returns[i]).square().mean()
                bonus = dist.entropy().mean()
                loss = -surrogate.mean()+.5*critic-entropy*bonus
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.params,.5,error_if_nonfinite=True)
                self.opt.step()
                with torch.no_grad():
                    stats.append(torch.stack((-surrogate.mean(),critic,bonus,norm,
                        ((ratio-1)-delta).mean(),((ratio-1).abs()>CLIP).float().mean())))
        return dict(zip(("policy","value","entropy","grad_norm","approx_kl","clip_fraction"),
                        torch.stack(stats).mean(0).cpu().tolist()))


class Optical:
    def __init__(self,bank,device):
        data = np.load(bank)
        self.command = torch.as_tensor(data["command"],device=device)
        self.obs = torch.as_tensor(data["obs"],device=device)
        self.read = torch.as_tensor(data["reads"],device=device)
        self.turns = torch.tensor(STEPS,device=device)
        self.device = device

    def frame(self,slot,offset,angle):
        # Interpolate by nearest calibrated wrist bin. The image, decoding
        # and descriptors at that bin were measured on the rendered tube.
        delta = (offset[:,None]-self.command+180).remainder(360)-180
        idx = torch.argmin(delta.abs(),dim=1)
        loc = (slot,idx,angle+180)
        return self.obs[loc],self.read[loc]

    @torch.no_grad()
    def episodes(self,agent,n,validation=False):
        device = self.device
        if validation:
            angle = torch.arange(-180,180,device=device)
            slot = torch.full_like(angle,2)
        else:
            angle = torch.randint(-180,180,(n,),device=device)
            slot = torch.randint(0,2,(n,),device=device)
        start = angle
        offset = torch.zeros_like(slot)
        last = torch.zeros_like(slot)
        features,ok = self.frame(slot,offset,angle)
        active = ~ok
        needed = active.clone()
        hidden = (features[:,1]==0)&active
        path = [offset]
        counts = torch.zeros_like(slot)
        travel = torch.zeros_like(slot)
        rows = []
        for k in range(HORIZON):
            x = observation(features,offset,last,k)
            choices = targets(offset,self.turns)
            blocked = (choices[:,:,None]==torch.stack(path,dim=1)[:,None]).any(2)
            dist = Categorical(logits=agent.actor(x,blocked))
            action = dist.probs.argmax(1) if validation else dist.sample()
            next_offset = torch.where(active,choices.gather(1,action[:,None])[:,0],offset)
            next_angle = (angle+offset-next_offset+180).remainder(360)-180
            features,read = self.frame(slot,next_offset,next_angle)
            reward = utility(read,next_offset-offset,angle,next_angle,k==HORIZON-1)
            rows.append((x,blocked,action,dist.log_prob(action),agent.critic(x)[:,0],
                         reward,active))
            counts += active
            travel += (next_offset-offset).abs()
            active = active & ~read
            angle,offset,last = next_angle,next_offset,self.turns[action]
            path.append(offset)
        x,blocked,actions,logp,values,r,valid = (torch.stack(a) for a in zip(*rows))
        adv = torch.zeros_like(r)
        for k in reversed(range(HORIZON)):
            adv[k] = r[k]-values[k]
            if k+1<HORIZON:
                adv[k] += GAMMA*valid[k+1]*(values[k+1]+GAE*adv[k+1])
        metrics = dict(episodes=len(slot),initial=int(ok.sum()),needed=int(needed.sum()),
                       hidden=int(hidden.sum()),hidden_solved=int((hidden&~active).sum()),
                       solved=int((needed&~active).sum()),misses=int(active.sum()),
                       mean_moves=float(counts[needed].float().mean()),
                       mean_travel_deg=float(travel[needed].float().mean()),
                       mean_return=float((valid*r).sum(0)[needed].mean()))
        if validation:
            details = dict(degrees=start.cpu().tolist(),issued=torch.stack(path,1).cpu().tolist(),
                           moves=counts.cpu().tolist(),failed=start[active].cpu().tolist())
            return metrics,details
        batch = [t[valid] for t in (x,blocked,actions,logp,adv,values+adv)]
        return metrics,batch


def run(args):
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out
    out.mkdir()
    copy_source(out)
    agent = Agent(args.lr,args.device)
    model = Optical(args.bank,args.device)
    save_json(out/"config.json",dict(bank=str(args.bank),bank_sha256=sha256(args.bank.read_bytes()).hexdigest(),
              training_indices=[0,1],validation_index=2,seed=args.seed,device=args.device,
              gpu=torch.cuda.get_device_name() if args.device=="cuda" else None,
              gamma=GAMMA,gae=GAE,clip=CLIP,horizon=HORIZON,steps=STEPS,epochs=args.epochs,
              lr=args.lr,updates=args.updates,minibatch=args.minibatch,episodes_per_update=args.episodes))
    count = 0
    with (out/"metrics.jsonl").open("x") as f:
        for step in range(args.updates+1):
            line = dict(step=step)
            if step:
                metrics,b = model.episodes(agent,args.episodes)
                count += len(b[0])
                stats = agent.update(b,args.epochs,args.minibatch,.012-.009*step/args.updates)
                line.update(train=metrics,ppo=stats)
            if step%10==0 or step==args.updates:
                m,details = model.episodes(agent,360,validation=True)
                line.update(dev=m)
                save_json(out/f"dev_{step:03d}.json",dict(metrics=m,**details))
                print(step,count,m,flush=True)
            if step%25==0 or step==args.updates:
                agent.save(out,step)
            if step==0:
                agent.export(out/"initial_actor.pt")
            emit(f,dict(**line,transitions=count,wall_s=perf_counter()-start))
    agent.export(out/"actor.pt")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--episodes",type=int,default=512)
    p.add_argument("--updates",type=int,default=150)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--minibatch",type=int,default=512)
    p.add_argument("--seed",type=int,default=116)
    p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    run(p.parse_args())
