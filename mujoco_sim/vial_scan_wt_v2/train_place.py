"""Episodic PPO from physical two-camera scan prefixes. No actor sees ground truth."""
import argparse
from collections import Counter
import hashlib
import multiprocessing as mp
from pathlib import Path
import shutil
from time import perf_counter
import traceback

import numpy as np
import torch

from vial_ppo_v1.vision import address
from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.network import PPO
from vial_ppo_stock_v1.reader import Reader,identity
from vial_ppo_stock_v1.sampling import TrainingEpisode,CASES,receive
from vial_ppo_stock_v1.scan_setup import AtReader
from vial_ppo_stock_v1.sensor import images
from vial_ppo_stock_v1.stroke import episodes,clipped_update
from vial_ppo_stock_v1.train import emit,usage
from .evaluate import transaction
from .place import PlaceActor,travel_fraction
from .simulation import ScanViews,CodePort,TransferViews


# Six long searches and two short searches. None of these eight pairs is a grid order.
ANGLES = (-142.,-144.,-134.,-151.,-138.,-146.,141.,110.)
DIMS = (0,1,3,4)


def train_worker(pipe,pair,angle,pick,scanner,out):
    try:
        torch.set_num_threads(1)
        out.mkdir()
        code = identity(pair[0])
        eye = Reader(code)
        try:
            eye.install(angle)
            actor = torch.jit.load(str(scanner),map_location="cpu").eval()
            runner = AtReader(pick,cameras=TransferViews(eye.model))
            try:
                runner.approach_reader(pair)
                e = runner.env
                views = ScanViews(eye.model)
                try:
                    issued = transaction(e,views,CodePort(eye),actor,code,out)
                finally:
                    views.close()
                e.depart()
                trainer = TrainingEpisode(e)

                def expose(view):
                    q,uv,history,critic = view
                    rgb,crop = images(runner.cameras.frames(q),uv)
                    return rgb,crop,history,critic

                start = e.summary() | dict(angle_deg=angle,issued=issued,arc=travel_fraction(issued))
                pipe.send((expose(trainer.obs()),start))
                while True:
                    op,action = pipe.recv()
                    if op=="close":
                        return
                    view,reward,episode,ticks,state = trainer.advance(action)
                    pipe.send((expose(view),reward,episode,ticks,state))
            finally:
                runner.close()
        finally:
            eye.close()
    except Exception:
        pipe.send(traceback.format_exc())
        raise
    finally:
        pipe.close()


class Batch:
    def __init__(self,args):
        self.n = 2*args.cases
        pairs = CASES[:args.cases]*2
        self.address = np.array([address(a)+address(b) for a,b in pairs],np.int64)
        self.pipes,self.workers = [],[]
        ctx = mp.get_context("fork")
        for i,pair in enumerate(pairs):
            parent,client = ctx.Pipe()
            params = (client,pair,ANGLES[i%args.cases],args.pick,args.scanner,args.out/f"prefix_{i:02d}")
            p = ctx.Process(target=train_worker,args=params,daemon=True)
            p.start()
            client.close()
            self.pipes.append(parent)
            self.workers.append(p)

    def prepare(self):
        views,self.starts = zip(*(receive(p) for p in self.pipes))
        return self.observe(views)

    def observe(self,views):
        rgb,crop,history,state = zip(*views)
        return dict(rgb=np.stack(rgb),crop=np.stack(crop),command=np.stack(history),
                    addr=self.address,state=np.stack(state))

    def close(self):
        for p,w in zip(self.pipes,self.workers):
            if w.is_alive():
                p.send(("close",None))
            p.close()
        for w in self.workers:
            w.join()


def alignment(row):
    penalty = -.20*row["divider_ticks"]
    s = row["support"]
    if not s:
        return penalty
    bottom = np.asarray(s["tube_base_in_slot_mm"])
    mouth = bottom[:2]-bottom[2]*np.asarray(s["tube_axis_in_slot"][:2])
    mid = np.linalg.norm(.5*(bottom[:2]+mouth))
    clearance = (12.095-11.8)/2
    return penalty+5*np.exp(-mid/clearance)+4*s["immersed_wall_clearance_mm"]/clearance


def run(args):
    start = perf_counter()
    out = args.out
    out.mkdir()
    copy = out/"source"
    copy.mkdir()
    for f in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(f,copy/f.name)
    batch = Batch(args)
    try:
        torch.set_num_threads(1)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        obs = batch.prepare()
        save_json(out/"starts.json",batch.starts)
        agent,initial = PPO.load(args.base)
        torch.manual_seed(args.seed)
        net = agent.actor.eval()
        device = agent.device
        arc = torch.tensor([s["arc"] for s in batch.starts],device=device)
        print("Travel",arc.tolist(),flush=True)
        # Search normalized pre-tanh offsets in the lateral and tilt channels.
        scale = torch.tensor([.10,.10,.21,.12],device=device)
        mean = torch.nn.Parameter(torch.zeros(len(DIMS),device=device))
        optimizer = torch.optim.Adam([mean],lr=args.lr)
        offset = 0
        hashes = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.base,args.pick,args.scanner)}
        if args.resume:
            ck = torch.load(args.resume,map_location=device,weights_only=True)
            assert ck["parents"]==hashes
            optimizer.load_state_dict(ck["optimizer"])
            mean.detach().copy_(ck["mean"])
            torch.cuda.set_rng_state(ck["rng"].cpu())
            offset = ck["update"]
        save_json(out/"config.json",dict(parents=hashes,cases=CASES[:args.cases],angles=ANGLES[:args.cases],
                scale=scale.tolist(),units=net.units.tolist(),initial_step=initial,setup_s=perf_counter()-start,
                args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}))
        with (out/"episodes.jsonl").open("x") as events,(out/"metrics.jsonl").open("x") as metrics:
            for k in range(offset+1,offset+args.updates+1):
                begin,cpu = perf_counter(),usage()
                noise = torch.randn(args.cases,len(DIMS),device=device)
                samples = mean.detach()+torch.cat((noise,-noise))
                weights = net.feedback.weight.detach().repeat(batch.n,1,1)
                # These four place basis functions always sum to one.
                delta = samples*scale*arc[:,None].square()/net.units[list(DIMS)]
                weights[:,list(DIMS),:4] += delta[:,:,None]
                rows,timing = episodes(batch,obs,net,weights)
                for r,s in zip(rows,samples):
                    r["components"]["center"] = alignment(r)
                    r["reward"] += r["components"]["center"]
                    emit(events,r | dict(update=k,parameters=s.tolist()))
                scores = torch.tensor([r["reward"] for r in rows],device=device,dtype=torch.float32)
                stats = clipped_update(mean,optimizer,samples,scores)
                shift = torch.zeros(6,device=device)
                shift[list(DIMS)] = mean.detach()*scale
                if k%args.save_every==0 or k==offset+args.updates:
                    torch.save(dict(parents=hashes,mean=mean.detach(),optimizer=optimizer.state_dict(),
                                rng=torch.cuda.get_rng_state(),update=k,shift=shift),out/f"search_{k:03d}.pt")
                    torch.jit.save(torch.jit.script(PlaceActor(net,shift).eval()),str(out/f"place_{k:03d}.pt"))
                count = Counter(r["reason"] for r in rows)
                elapsed = perf_counter()-begin
                emit(metrics,dict(update=k,episodes=batch.n,reasons=count,shift=shift.tolist(),
                     reward=float(scores.mean()),decisions=timing["decisions"],ticks=timing["ticks"],
                     steps_s=timing["decisions"]/elapsed,cpu_cores=(usage()-cpu)/elapsed,
                     wall_s=elapsed,**stats))
                print(k,dict(count),round(float(scores.mean()),4),np.round(shift.cpu().numpy(),4),
                      round(elapsed,2),flush=True)
        shutil.copyfile(out/f"place_{k:03d}.pt",out/"actor.pt")
        save_json(out/"summary.json",dict(wall_s=perf_counter()-start,update=k,shift=shift.tolist()))
    finally:
        batch.close()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips",required=True,choices=["stock"])
    for name in ("base","pick","scanner","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--resume",type=Path)
    p.add_argument("--cases",type=int,choices=(1,2,4,8),default=8)
    p.add_argument("--seed",type=int,default=314)
    p.add_argument("--lr",type=float,default=.075)
    p.add_argument("--updates",type=int,required=True)
    p.add_argument("--save-every",type=int,default=2)
    run(p.parse_args())
