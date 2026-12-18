"""Forked MuJoCo rollouts using the same image boundary as continuous evaluation."""
from collections import Counter
import multiprocessing as mp
import os
from pathlib import Path
import traceback

import cv2
import numpy as np
import torch

from vial_fast_rgb_v1.contacts import NativeContacts
from vial_ppo_stock_v1.motion import PICK_END
from vial_ppo_stock_v1.sampling import Batch as StockBatch, TrainingEpisode
from .shaft import sample, confirm

from .motion import Transfer
from .rgb import Instruction, observations, address_codes
from .side_map import read as read_map, pixels
from .station import Station, Cameras, ROOT
from .wrist import Survey, mark_wrist

# G4 -> E4, the recorded demonstration, is held out from all PPO batches.
CASES = (("AF5","BE6"), ("AG7","BD5"), ("BG6","AH5"), ("BF6","AH8"),
         ("AG8","BF3"), ("AE6","BE7"), ("BF4","AJ8"), ("AF4","BH8"),
         ("AB2","BB9"), ("AC4","BC3"), ("BD3","AH8"), ("BJ9","AC7"),
         ("BE2","AH5"), ("AJ5","BC8"), ("AD6","BD7"), ("AF3","BB7"))


class Rollout(TrainingEpisode):
    """Keep the native contact buffer and its load view paired after restoration."""
    def __init__(self, e):
        self.initial_contacts = e.s.contacts._state.copy()
        super().__init__(e)

    def reset(self):
        super().reset()
        c = self.e.s.contacts
        c._state[:] = self.initial_contacts
        c.loads = c._state[:2]
        assert c._state.ctypes.data == c._args[-1]
        assert np.array_equal(c.loads,self.start.loads)


def worker(pipe, world, pair):
    try:
        e = Transfer(world)
        e.begin(pair)
        pipe.send(e.s.data.qpos.copy())
        e.approach(pipe.recv())
        pipe.send(e.cue())
        while True:
            op,item = pipe.recv()
            if op=="close":
                return
            if op=="pick":
                e.pick_step(item)
                pipe.send(e.cue())
            elif op=="carry":
                e.carry()
                pipe.send(e.cue())
            elif op=="train":
                rollout=Rollout(e)
                pipe.send((rollout.obs(),e.summary()))
            elif op=="step":
                pipe.send(rollout.advance(item))
            else:
                raise ValueError(op)
    except (EOFError,BrokenPipeError):
        return
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


def exposure(rng):
    gains = rng.uniform(.77,1.09,(2,1))*rng.uniform(.90,1.10,(2,3))
    gammas = rng.uniform(.88,1.15,(2,1,1))
    levels = (np.arange(256)/255.)[None,:,None]**gammas
    return np.uint8(np.clip(255*levels*gains[:,None,:]+rng.uniform(-7,7,(2,1,1)),0,255))


class Batch(StockBatch):
    def __init__(self,pairs,seed,photo=True,side_map=None):
        cv2.setNumThreads(1)
        self.pairs,self.n = pairs,len(pairs)
        self.pipes,self.workers = [],[]
        self.photo = photo
        self.catalog=read_map(side_map) if side_map else None
        self.rng = np.random.default_rng(seed)
        self.luts = [None]*self.n
        self.stats=Counter()
        world=Station()
        world.contacts=NativeContacts(world.model,Path(os.environ.get("FAST",ROOT.parent/".cache/v5")))
        self.key=world.model_key
        self.eye=None
        ctx=mp.get_context("fork")
        try:
            for pair in pairs:
                parent,client=ctx.Pipe()
                proc=ctx.Process(target=worker,args=(client,world,pair),daemon=True)
                proc.start()
                client.close()
                self.pipes.append(parent)
                self.workers.append(proc)
            self.eye=Cameras()
        except BaseException:
            self.close()
            raise

    def observe(self,views,preparing=False):
        images=[]
        for i,(q,(uv,flange),cmd,*_) in enumerate(views):
            wrist,side = self.eye.frames(q)
            k=int(cmd[0])
            mark=self.marks[i]
            if preparing and k==39:
                self.before[i]=sample(mark,side)
            marked,event = mark_wrist(wrist,self.surveys[i],flange,self.pick,k)
            if event is not None:
                self.stats["measured" if "pixel_uv" in event else "omitted"]+=1
            if self.photo and not preparing:
                if k==0:
                    self.luts[i] = exposure(self.rng)
                w,s = self.luts[i]
                # Apply matched photometric variation to the raw wrist crop
                # and its context. Overlay symbols keep their designated RGB.
                wrist=cv2.LUT(wrist,w[None])
                side=cv2.LUT(side,s[None])
                if event is not None and "pixel_uv" in event:
                    from .wrist import annotate
                    marked=annotate(wrist,event,self.pick)
                else:
                    marked=wrist
            images.append(observations((wrist,side),uv,mark,marked_wrist=marked))
        rgb,crop=zip(*images)
        return dict(rgb=np.stack(rgb),crop=np.stack(crop),addr=self.address,
                    command=np.stack([v[2] for v in views]))

    def prepare(self,pick_actor=None):
        self.marks,self.surveys=[],[]
        self.before=[None]*self.n
        self.pick=True
        for pair,q,p in zip(self.pairs,self.collect(),self.pipes,strict=True):
            wrist,side=self.eye.frames(q)
            if self.catalog is None:
                mark=Instruction.read(side,order=pair)
            else:
                mark=Instruction.read(side,clicks=pixels(self.catalog,pair))
            if mark.pair!=pair:
                raise RuntimeError("Incorrect D415 decode")
            scan=Survey.read(wrist,mark.pair)
            self.marks.append(mark)
            self.surveys.append(scan)
            p.send(scan)
        self.address=np.array([address_codes(i.pair) for i in self.marks])
        cues=self.collect()
        if pick_actor is not None:
            h=torch.zeros(self.n,128)
            with torch.inference_mode():
                for _ in range(PICK_END):
                    ob=self.observe(cues,preparing=True)
                    a,h=pick_actor(*(torch.as_tensor(ob[k]) for k in ("rgb","crop","addr","command")),h)
                    cues=self.request("pick",a.numpy())
            for m,x,v in zip(self.marks,self.before,cues,strict=True):
                if not confirm(x,sample(m,self.eye.frames(v[0],("SideD415",))[0]))["detected"]:
                    raise RuntimeError(f"No visible lifted shaft in D415 for {m.pair}")
            self.request("carry",[None]*self.n)
            self.pick=False
            self.stats.clear()
        views,self.starts=zip(*self.request("train",[None]*self.n))
        return self.observe(views) | dict(state=np.stack([v[3] for v in views]))

    def close(self):
        if self.eye:
            self.eye.close()
        for p in self.pipes:
            try:
                p.send(("close",None))
            except (EOFError,BrokenPipeError,OSError):
                pass
            p.close()
        for w in self.workers:
            w.join(3)
            if w.is_alive():
                w.terminate()
                w.join()
