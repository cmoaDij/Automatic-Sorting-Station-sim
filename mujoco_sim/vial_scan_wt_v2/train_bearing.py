"""One inspection per episode. Categorical PPO rewards an optical receipt on arrival."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from vial_ppo_stock_v1.episode import save_json
from .bearing import Bearing,MIN_DEG,MAX_DEG,unit_vectors,proposals
from .vision import OFFSETS

# Four distinct training codes, including two views of the A/F5 grasp.
TRAIN = ("topctl01","topctl02","topctl04","topctl05","topctl06")
DEV = "topctl03"


def optical(folders):
    """Interpolate the measured device responses between the 12 degree stops.

    The nearest physically reached bin contributes a receipt curve. Rotate the
    argument to account for the within-bin heading. The table models rigid grip.
    """
    deg = np.arange(MIN_DEG,MAX_DEG+1)
    gaps = (deg[:,None]-OFFSETS+180)%360-180
    idx = np.argmin(np.abs(gaps),axis=1)
    az = (np.arange(360)[:,None]-gaps[np.arange(360),idx])%360
    tables = []
    for src in ("AF5","BF6","AJ5"):
        files = sorted((f for root in folders for f in root.glob(src+"_*.npz")),key=lambda p:p.name)
        if [p.name for p in files]!=[f"{src}_{i:02d}.npz" for i in range(len(OFFSETS))]:
            raise ValueError(f"Incomplete receipt table for {src}")
        read = np.stack([np.load(f)["read"] for f in files])
        tables.append(read[idx,az])
    return torch.from_numpy(np.stack(tables))


def dataset(root):
    wrist,top = [],[]
    for name in (*TRAIN,DEV):
        with np.load(root/f"{name}.npz") as d:
            wrist.append(d["wrist"])
            top.append(d["top"])
    return torch.from_numpy(np.stack(wrist)),torch.from_numpy(np.stack(top))


@torch.no_grad()
def validate(actor,x,reads):
    chosen = actor.logits(x).argmax(1)
    a = torch.arange(len(x),device=x.device)
    hit = reads[a,chosen]
    delta = (chosen+MIN_DEG-(a-180)+180)%360-180
    seq = np.array([proposals(i+MIN_DEG) for i in chosen.tolist()])
    matched = reads[a[:,None],torch.as_tensor(seq-MIN_DEG,device=x.device)]
    solved = matched.any(1)
    metrics = dict(first=int(hit.sum()),solved=int(solved.sum()),total=len(x),
                   mae=float(delta.float().abs().mean()),max_deg=int(delta.abs().max()))
    return metrics,dict(bearing=(chosen+MIN_DEG).tolist(),error=delta.tolist(),
                        first=hit.tolist(),missed=(a[~solved]-180).tolist())


def train(args):
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.out
    out.mkdir()
    copy = out/"source"
    copy.mkdir()
    for name in ("bearing.py","train_bearing.py","top_data.py","top_route.py","vision.py","policy.py"):
        shutil.copyfile(Path(__file__).parent/name,copy/name)
    device = args.device
    w,t = dataset(args.data)
    white = t[:-1].float().mean(-1).flatten(0,1).median(0).values
    actor = Bearing(white).to(device)
    critic = nn.Sequential(nn.Linear(174,64),nn.Tanh(),nn.Linear(64,1)).to(device)
    params = list(actor.parameters())+list(critic.parameters())
    opt = torch.optim.Adam(params,lr=args.lr,eps=1e-5)
    receipt = optical(args.table).to(device)
    # A circular shaping signal from the set of working receiver angles.
    # There is no printed angle or reader input to either trainable network.
    normal = nn.functional.normalize(receipt.float() @ unit_vectors().to(device),dim=2)
    score = normal @ unit_vectors().to(device).T
    x = actor.features(w.flatten(0,1).to(device),t.flatten(0,1).to(device))
    train_x,dev_x = x[:-360],x[-360:]
    initial = 0
    if args.resume:
        ck = torch.load(args.resume,map_location=device,weights_only=True)
        actor.load_state_dict(ck["actor"])
        critic.load_state_dict(ck["critic"])
        opt.load_state_dict(ck["optimizer"])
        initial = ck["update"]
        torch.set_rng_state(ck["rng"].cpu())
        if device=="cuda":
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
    conf = dict(train=TRAIN,development=DEV,receipt_sources=["AF5","BF6"],held_out_receipts="AJ5",
                measurement_hash=sha256(receipt.cpu().numpy().tobytes()).hexdigest(),
                image_hash=sha256(w.numpy().tobytes()+t.numpy().tobytes()).hexdigest(),
                args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!="table"},
                initial=initial,device=torch.cuda.get_device_name() if device=="cuda" else "cpu")
    save_json(out/"config.json",conf)
    with (out/"metrics.jsonl").open("x") as stream:
        for k in range(initial,args.updates+1):
            row = dict(update=k,episodes=k*args.episodes)
            if k>initial:
                temperature = math.radians(40*(3/40)**min(1.,(k-1)/(.8*args.updates)))**2
                with torch.no_grad():
                    i = torch.randint(len(train_x),(args.episodes,),device=device)
                    table = torch.randint(2,(args.episodes,),device=device)
                    features = train_x[i]
                    dist = Categorical(logits=actor.logits(features)/temperature)
                    action = dist.sample()
                    old = dist.log_prob(action)
                    hit = receipt[table,i%360,action]
                    reward = hit.float()+score[table,i%360,action]
                    adv = reward - critic(features)[:,0]
                    adv = (adv-adv.mean())/(adv.std()+1.e-8)
                stats = []
                for _ in range(args.epochs):
                    for m in torch.randperm(len(i),device=device).split(args.minibatch):
                        d = Categorical(logits=actor.logits(features[m])/temperature)
                        diff = d.log_prob(action[m])-old[m]
                        ratio = diff.exp()
                        pg = -torch.minimum(ratio*adv[m],ratio.clamp(.8,1.2)*adv[m]).mean()
                        val = (critic(features[m])[:,0]-reward[m]).square().mean()
                        entropy = d.entropy().mean()
                        opt.zero_grad(set_to_none=True)
                        (pg+.5*val-.001*entropy).backward()
                        grad = nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True)
                        opt.step()
                        with torch.no_grad():
                            stats.append(torch.stack((pg,val,entropy,grad,(ratio-1-diff).mean(),
                                                      ((ratio-1).abs()>.2).float().mean())))
                row.update(first=float(hit.float().mean()),reward=float(reward.mean()),temp=temperature,
                           ppo=dict(zip(("policy","value","entropy","grad_norm","approx_kl","clip_fraction"),
                                        torch.stack(stats).mean(0).tolist())))
            if k%20==0 or k in (initial,args.updates):
                metrics,detail = validate(actor,dev_x,receipt[2])
                row["dev"] = metrics
                save_json(out/f"dev_{k:04d}.json",dict(metrics=metrics,**detail))
                print(k,metrics,round(perf_counter()-start,2),flush=True)
            if k%100==0 or k in (initial,args.updates):
                torch.save(dict(update=k,actor=actor.state_dict(),critic=critic.state_dict(),
                                optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state() if device=="cuda" else None),
                           out/f"step_{k:04d}.pt")
                torch.jit.save(torch.jit.script(actor.eval()),str(out/f"actor_{k:04d}.pt"))
                actor.train()
            row.update(wall_s=perf_counter()-start)
            stream.write(json.dumps(row,allow_nan=False)+"\n")
            stream.flush()
    shutil.copyfile(out/f"actor_{args.updates:04d}.pt",out/"actor.pt")
    save_json(out/"summary.json",dict(dev=metrics,episodes=args.updates*args.episodes,
              wall_s=perf_counter()-start,sha256=sha256((out/"actor.pt").read_bytes()).hexdigest()))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--table",nargs="+",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--resume",type=Path)
    p.add_argument("--seed",type=int,default=321)
    p.add_argument("--updates",type=int,default=400)
    p.add_argument("--episodes",type=int,default=1024)
    p.add_argument("--minibatch",type=int,default=512)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--lr",type=float,default=.0006)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    train(p.parse_args())
