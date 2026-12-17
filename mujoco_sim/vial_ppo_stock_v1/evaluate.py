"""Independent continuous actor-only evaluation using the original MuJoCo judge."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from mj_station.station import Stop
from vial_stock_center_v1.station import central_order
from vial_stock_center_v4.station import Center

from .episode import Episode, save_json
from .motion import PICK_END, PLACE_END
from .network import PPO, Settings
from .sensor import Cameras, observation, shaft_profile, held_in_view


def policy(task, path, device, seed):
    if path:
        if path.name.endswith("actor.pt"):
            return torch.jit.load(str(path),map_location=device).eval()
        agent,_ = PPO.load(path,device)
        if agent.cfg.task != task:
            raise ValueError(f"Expected {task} checkpoint")
    else:
        torch.manual_seed(seed)
        agent = PPO(20,Settings(task=task, seed=seed),device)
    return agent.actor.eval()


class Evaluation:
    def __init__(self, pick, place, device="cpu", seed=42):
        self.env = Episode(Center())
        self.pick = policy("pick",pick,device,seed)
        self.place = policy("place",place,device,seed)
        self.cameras = Cameras()
        self.device = device

    @torch.inference_mode()
    def rollout(self, task):
        e = self.env
        pick = task == "pick"
        actor = self.pick if pick else self.place
        step = e.pick_step if pick else e.place_step
        h = torch.zeros(1,128,device=self.device)
        logs = []
        self.logs[task] = logs
        for _ in range(PICK_END if pick else PLACE_END):
            frames = self.cameras.frames(e.s.data.qpos)
            if pick and e.plan.k == 39:
                self.before = shaft_profile(frames[1],e.plan.xy[e.plan.src])
            obs = observation(frames,e.plan)
            x = [torch.as_tensor(obs[key],device=self.device)[None] for key in
                 ("rgb","crop","addr","command")]
            a,h = actor(*x,h)
            action = a[0].cpu().numpy()
            row = dict(step=e.s.ticks,action=action,history=e.plan.history())
            if e.record:
                row.update(obs)
            logs.append(row)
            try:
                done = step(action)
            finally:
                row.update(output=e.plan.u.copy(),loads=e.s.contacts.loads.copy(),
                           drift_mm=e.checks.max_drift*1e3,
                           bottom_mm=e.s.relative(e.s.src if pick else e.s.dst)[0]*1e3,
                           support=e.s.contacts.floor_n,axis=e.s.data.xmat[e.s.target,2::3].copy())
            if done:
                break

    def confirm_lift(self):
        e = self.env
        side = self.cameras.frames(e.s.data.qpos)[1]
        after = shaft_profile(side,e.plan.xy[e.plan.src])
        ok = held_in_view(self.before,after)
        e.result["side_visual"] = dict(before=self.before,after=after,detected=ok)
        if not ok:
            raise Stop("side_rgb_lift_unconfirmed")

    def run(self,pair,out,until="place",record=False):
        start = perf_counter()
        out.mkdir(parents=True)
        e = self.env
        self.logs = {}
        try:
            e.begin(pair,record=record)
            frames = self.cameras.frames(e.s.data.qpos)
            e.approach(frames[0])
            self.rollout("pick")
            self.confirm_lift()
            if until != "pick":
                e.carry()
                if until == "place":
                    self.rollout("place")
            e.result["completed"] = True
        except Stop as exc:
            e.result.update(completed=False,failure=str(exc),sample=e.sample())
            if len(e.frames)>len(e.trace):
                e.trace.append(e.sample())
        for task,rows in self.logs.items():
            if rows:
                np.savez_compressed(out/(task+".npz"),**{k:[r[k] for r in rows] for k in rows[0]})
        if record:
            e.save(out)
        row = e.summary()
        row.update(until=until,wall_s=perf_counter()-start)
        save_json(out/"report.json",row)
        print(pair,row["phase"],row.get("failure","pass"),"hold",row["hold_ticks"],
              "side",row["divider_ticks"],"drift",round(row["max_grip_drift_mm"],4),
              "lift",row.get("lift_mm"),"arrival",row.get("arrival_mm"),
              "support",row.get("unload_attempt"),"wall",round(row["wall_s"],2),flush=True)
        return row

    def close(self):
        self.cameras.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tips",required=True,choices=["stock"])
    p.add_argument("--pick",type=Path)
    p.add_argument("--place",type=Path)
    p.add_argument("--source",default="AF5")
    p.add_argument("--destination",default="BF6")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--until",choices=["pick","carry","place"],default="place")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--record",action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    ev = Evaluation(args.pick,args.place,args.device,args.seed)
    try:
        pair = central_order(args.source,args.destination)
        row = ev.run(pair,args.out,args.until,args.record)
    finally:
        ev.close()
    return int(not row["completed"])


if __name__ == "__main__":
    raise SystemExit(main())
