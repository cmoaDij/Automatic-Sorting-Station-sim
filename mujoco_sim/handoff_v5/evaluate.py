"""One continuous native transfer. The strict physical judge never steers."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import cv2
import mujoco as mj
import numpy as np
from PIL import Image
import torch

from mj_station.station import Stop
from vial_fast_rgb_v1.contacts import NativeContacts
from vial_ppo_stock_v1.episode import save_json
from vial_ppo_stock_v1.motion import PICK_END, PLACE_END
from .shaft import sample, confirm
from . import side_map
from vial_stock_center_v1.station import central_order

from .rgb import Instruction, InvalidMarks, address_codes, observations
from .station import Station, Cameras, ROOT, COUNT
from .motion import Transfer, CENTER_MM
from .wrist import Survey, mark_wrist


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def memory():
    """Acceptance diagnostics only. Never read these values in control."""
    values=dict(peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    status=Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                values["rss_kib"]=int(line.split()[1])
    gpu=os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if gpu is not None:
        try:
            line=subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],timeout=3,text=True,stderr=subprocess.DEVNULL)
            values["device_total_used_mib"]=int(line)
        except (OSError,ValueError,subprocess.SubprocessError):
            pass
    return values


def prepared():
    s = Station()
    s.contacts = NativeContacts(s.model,Path(os.environ.get("FAST",ROOT.parent/".cache/v5")))
    return s


def load(actor):
    return torch.jit.load(str(actor),map_location="cpu").eval()


def infer(actor, images, cmd, marks, hidden):
    args = (*images, address_codes(marks.pair), cmd)
    action,hidden = actor(*(torch.as_tensor(x)[None] for x in args),hidden)
    return action[0].numpy(), hidden


class Evaluation:
    def __init__(self,pick,place):
        self.e = Transfer(prepared())
        self.eye = Cameras()
        self.actor = {"pick":load(pick), "place":load(place)}

    @torch.inference_mode()
    def rollout(self, task, marks, out, log, until):
        e, eye = self.e,self.eye
        pick = task == "pick"
        step = e.pick_step if pick else e.place_step
        hidden = torch.zeros(1,128)
        for k in range(PICK_END if pick else PLACE_END):
            q,(uv,flange),cmd = e.cue()
            views = eye.frames(q)
            if pick and k==39:
                before = sample(marks,views[1])
                before_rgb=views[1].copy()
            marked,event = mark_wrist(views[0],self.survey,flange,pick,k)
            if event is not None:
                e.result["wrist_marks"][task].append(event)
                self.exposures.append((task,k,e.s.ticks,q.copy()))
                if e.record and "pixel_uv" in event:
                    Image.fromarray(marked).save(out/f"{task}_{k:03}_marked.png")
            rgb,crop = observations(views,uv,marks,marked_wrist=marked)
            action,hidden = infer(self.actor[task],(rgb,crop),cmd,marks,hidden)
            if k in (0,18,39,68,86,104) and e.record:
                Image.fromarray(views[0]).save(out/f"{task}_{k:03}_wrist.png")
                Image.fromarray(marks.mark(views[1],True)).save(out/f"{task}_{k:03}_side.png")
            row = dict(k=k,step=e.s.ticks,action=action,command=cmd)
            if e.record:
                raw=np.concatenate([cv2.resize(v,(96,96),interpolation=cv2.INTER_AREA) for v in views],axis=-1)
                row.update(rgb=rgb,raw=raw,crop=crop,addr=address_codes(marks.pair),camera_qpos=q)
            log.append(row)
            done = step(action)
            if until=="clamp" and k==42:
                return
            if done:
                break
        if pick:
            after_rgb=eye.frames(e.s.data.qpos,("SideD415",))[0]
            e.result["side_visual"] = confirm(before,sample(marks,after_rgb))
            if e.record or not e.result["side_visual"]["detected"]:
                Image.fromarray(before_rgb).save(out/"before_lift.png")
                Image.fromarray(after_rgb).save(out/"after_lift.png")
            if not e.result["side_visual"]["detected"]:
                raise Stop("side_rgb_lift_unconfirmed")

    def run(self,pair,out,record=False,until="place",clicks=None):
        start = time.perf_counter()
        out.mkdir(parents=True)
        e=self.e
        logs={"pick":[], "place":[]}
        self.exposures=[]
        try:
            e.begin(pair,record=record)
            wrist,side = self.eye.frames(e.s.data.qpos)
            marks = Instruction.read(side,order=pair if clicks is None else None,clicks=clicks)
            e.result["instruction"] = marks.record()
            if record:
                Image.fromarray(wrist).save(out/"survey_wrist.png")
                Image.fromarray(marks.mark(side,True)).save(out/"survey_side.png")
            # A different order would name a different physical target.
            # Do not silently switch the payload tracked by the independent judge.
            if marks.pair != pair:
                raise Stop("D415_instruction_mismatch")
            self.survey=Survey.read(wrist,marks.pair)
            e.result["wrist_marks"]={"pick":[], "place":[]}
            e.result["survey_states"]=self.survey.states
            e.approach(self.survey)
            self.rollout("pick",marks,out,logs["pick"],until)
            if until in ("carry","place"):
                e.carry()
            if until=="place":
                self.rollout("place",marks,out,logs["place"],until)
            e.result["completed"] = True
        except (Stop,InvalidMarks) as exc:
            e.result.update(failure=str(exc),completed=False,sample=e.sample())
            if len(e.frames)>len(e.trace):
                e.trace.append(e.sample())
        if record:
            e.save(out)
        for task, rows in logs.items():
            if rows:
                np.savez_compressed(out/(task+".npz"),**{k:[r[k] for r in rows] for k in rows[0]})
        result = e.summary()
        result.update(until=until,memory=memory(),wall_s=time.perf_counter()-start)
        save_json(out/"report.json",result)
        if self.exposures:
            from .exposure_check import review
            peak=review(self.eye.model,e.s.info["slots"][pair[1]],self.exposures,
                        result["wrist_marks"],out)
            print("Post-run wrist peak (px)",peak,flush=True)
        print(*pair,result["phase"],result.get("failure","ok"),"lift",result.get("lift_mm"),
              "support",result.get("final_supported"),"tip load",result.get("min_pad_n"),
              "seconds",round(result["wall_s"],2),flush=True)
        return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pick",type=Path,required=True)
    p.add_argument("--place",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--order",nargs=2,default=["AG4","BE4"])
    input_mode=p.add_mutually_exclusive_group()
    input_mode.add_argument("--clicks",nargs=4,type=float)
    input_mode.add_argument("--side-map",type=Path,help="D415 reference pixels for all orders")
    p.add_argument("--orders",type=Path)
    p.add_argument("--record",action="store_true")
    p.add_argument("--until",choices=["clamp","pick","carry","place"],default="place")
    a=p.parse_args()
    if a.clicks and a.orders:
        p.error("Two clicks specify one order only")
    pairs = [central_order(*a.order)]
    if a.orders:
        with a.orders.open() as f:
            pairs = [central_order(r["source"],r["destination"]) for r in csv.DictReader(f)]
    if not pairs or len(set(pairs))!=len(pairs):
        p.error("Expected distinct orders")
    clicks = np.reshape(a.clicks,(2,2)) if a.clicks else None
    cells=side_map.read(a.side_map) if a.side_map else None
    if cells is not None:
        for pair in pairs:
            side_map.pixels(cells,pair)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=False)
    save_json(a.out/"config.json",dict(orders=pairs, inventory=COUNT,until=a.until,clicks=clicks,
             placement_zero_xy_mm=CENTER_MM.tolist(),
              pixel_map=digest(a.side_map) if a.side_map else None,
              orders_sha256=digest(a.orders) if a.orders else None,
              source_sha256={f.name:digest(f) for f in sorted(ROOT.glob("*.py"))},
              weights={str(f):digest(f) for f in (a.pick,a.place)},mujoco=mj.__version__,
              torch=torch.__version__,registration=digest(ROOT/"registration.json")))
    ev=Evaluation(a.pick,a.place)
    results=[]
    try:
        for pair in pairs:
            uv=side_map.pixels(cells,pair) if cells is not None else clicks
            r=ev.run(pair,a.out/"_".join(pair),a.record,a.until,uv)
            results.append({key:r.get(key,False) for key in ("source","destination","grasp","pick","carry",
                "success","completed","failure","lift_mm","final_supported","destination_xy_error_mm","wall_s")})
            if not r["completed"]:
                break
    finally:
        ev.eye.close()
    with (a.out/"orders.csv").open("x") as stream:
        f=csv.DictWriter(stream,fieldnames=results[0])
        f.writeheader()
        f.writerows(results)
    totals={k:sum(x[k] for x in results) for k in ("grasp","pick","carry","success","completed")}
    save_json(a.out/"summary.json",dict(scheduled=len(pairs),attempted=len(results),**totals))
    if totals["completed"]!=len(pairs):
        raise SystemExit(1)


if __name__=="__main__":
    main()
