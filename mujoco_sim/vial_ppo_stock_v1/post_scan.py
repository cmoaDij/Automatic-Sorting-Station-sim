"""Continuous Pick and Scan prefixes for post-scan Place policy training."""
import multiprocessing as mp
import traceback

import numpy as np
import torch

from vial_ppo_v1.vision import address
from .reader import Reader,identity
from .scan_evaluate import PrintedCameras,scan
from .scan_setup import AtReader
from .sampling import TrainingEpisode,receive
from .sensor import images

# Keep both directions and distinct combinations of short and long wrist turns.
ANGLES = [152.75,-113.5,-56.25,.0,97.5,67.25,-126.75,174.25]


def train_worker(pipe,pair,angle,paths):
    pick,scanner,out = paths
    try:
        torch.set_num_threads(1)
        actor = torch.jit.load(str(scanner),map_location="cpu").eval()
        reader = Reader(identity(pair[0]))
        reader.install(angle)
        try:
            v = AtReader(pick,cameras=PrintedCameras(reader))
            try:
                v.approach_reader(pair)
                e = v.env
                out.mkdir()
                scan(e,reader,actor,identity(pair[0]),out)
                e.depart()
                trainer = TrainingEpisode(e)

                def expose(view):
                    q,uv,history,critic = view
                    rgb,crop = images(v.cameras.frames(q),uv)
                    return rgb,crop,history,critic

                start = e.summary() | dict(angle_deg=angle)
                pipe.send((expose(trainer.obs()),start))
                while True:
                    op,action = pipe.recv()
                    if op=="close":
                        return
                    view,reward,episode,ticks,state = trainer.advance(action)
                    pipe.send((expose(view),reward,episode,ticks,state))
            finally:
                v.close()
        finally:
            reader.close()
    except Exception:
        pipe.send(traceback.format_exc())
        raise
    finally:
        pipe.close()


class PostScanBatch:
    def __init__(self,pairs,pick,scanner,out,cases):
        self.pairs = pairs
        self.n = len(pairs)
        self.address = np.array([address(a)+address(b) for a,b in pairs],np.int64)
        self.pipes,self.workers = [],[]
        ctx = mp.get_context("fork")
        for i,pair in enumerate(pairs):
            parent,client = ctx.Pipe()
            paths = (pick,scanner,out/f"prefix_{i:02d}")
            p = ctx.Process(target=train_worker,args=(client,pair,ANGLES[i%cases],paths),daemon=True)
            p.start()
            client.close()
            self.pipes.append(parent)
            self.workers.append(p)

    def prepare(self):
        views,self.starts = zip(*(receive(p) for p in self.pipes))
        self.key = self.starts[0]["model_key"]
        return self.observe(views)

    def observe(self,views):
        rgb,crop,history,state = zip(*views)
        return dict(rgb=np.stack(rgb),crop=np.stack(crop),command=np.stack(history),addr=self.address,
                    state=np.stack(state))

    def close(self):
        for p,w in zip(self.pipes,self.workers):
            if w.is_alive():
                p.send(("close",None))
            p.close()
        for w in self.workers:
            w.join()


def seat_bonus(row):
    seat = row["support"]
    penalty = -.20*row["divider_ticks"]
    if not seat:
        return penalty
    # Center the axis through the full immersed height. A tilted vial can
    # have a centered base while the neck rubs a divider.
    bottom = np.array(seat["tube_base_in_slot_mm"])
    mouth = bottom[:2]-bottom[2]*np.array(seat["tube_axis_in_slot"][:2])
    center = np.linalg.norm(.5*(bottom[:2]+mouth))
    clearance = (12.095-11.8)/2
    return penalty+5*np.exp(-center/clearance)+4*seat["immersed_wall_clearance_mm"]/clearance


def calibrate(net):
    """Warm-start the existing action head for the new units and loaded approach."""
    from .scan_route import PLACEMENT_SPAN
    w = net.feedback.weight.detach()
    # Shift all four knots by the same amount. The rollout learner will
    # optimize these coefficients, including release height, from this prior.
    for d,initial in ((0,0.),(1,.01),(3,5.),(4,-2.)):
        shift = np.arctanh(initial/PLACEMENT_SPAN[d])/net.units[d]-w[d,0]
        w[d,:4].add_(shift)
    w[2,2] += .08/PLACEMENT_SPAN[2]/net.units[2]
