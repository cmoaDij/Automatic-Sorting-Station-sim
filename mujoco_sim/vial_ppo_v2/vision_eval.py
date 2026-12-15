"""One deterministic, physical RGB disturbance trial. All projections are audit-only."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from vial_track_v2.render import label
from vial_rgb_eval_v2.grid import PRINCIPAL, PITCH
from .disturb import Stream, PROBES, OCCLUSION, DROPS, perturb


def archived_fit(folder, tips, out):
    """Measure sensitivity of two independent AF5 estimates on archived poses."""
    import cv2
    import mujoco as mj
    from mj_station.plan import ArmPath
    from mj_station.station import Stop
    from vial_pick_v2.bridge import Start
    from vial_pick_v2.sweep import settings
    from vial_ppo_v1.common import locate, near_cap
    from vial_rgb_eval_v2.grid import caps

    # V1 common_near captures the second RGB after the 177th command, at the
    # end of the settled approach. Reproduce only the six joint readings.
    cfg = settings(dict(source="AF5",destination="BF6",lift_samples=6,pick_mm=[0.,0.]),out,tips)
    s = Start(cfg)
    s.reset("AF5","BF6")
    cmds = np.load(folder/"approach.npz")["cmds"]
    for cmd in cmds[:177]:
        s.step(cmd)
    q = s.data.qpos[:6].copy()
    fk = ArmPath(s.model,mj.MjData(s.model),s.info).fk(q)
    survey = np.asarray(Image.open(folder/"survey.png"))
    near = np.asarray(Image.open(folder/"near.png"))
    cases = {}
    for case in ("clean","cy","fx","dark","bright"):
        row = cases[case] = dict(probe=PROBES[case])
        frame = perturb(survey,case)
        bgr = cv2.cvtColor(frame,cv2.COLOR_RGB2BGR)
        centers = caps(bgr)
        row["survey_count"] = len(centers)
        row["red_saturated_fraction"] = float(np.mean(frame[:,:,0]==255))
        if case=="bright":
            row["inverse_gain_count"] = len(caps(cv2.convertScaleAbs(bgr,alpha=1/1.15)))
        if case in ("clean","bright"):
            # Diagnostic overlays never enter a detector.
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image)
            for u,v in centers:
                draw.ellipse((u-8,v-8,u+8,v+8),outline="#00ffff")
            image.save(out/(case+"_survey.png"))
        try:
            pair = locate(frame)
            row["occupied"] = pair["AF5"]["state"]
            row["empty"] = pair["BF6"]["state"]
            row["survey_mm"] = pair["AF5"]["cap_mm"]
        except Stop as e:
            row["survey_failure"] = str(e)
        try:
            row["near_mm"] = (1000*near_cap(perturb(near,case),fk)).tolist()
        except Stop as e:
            row["near_failure"] = str(e)
    # Check against the archived fit only after running both estimators.
    ref = json.loads((folder/"fit.json").read_text())["measurements"]
    for view,key,clean in (("survey","survey_mm",ref["AF5"]["cap_mm"]),
                           ("near","near_mm",ref["local_cap_mm"])):
        np.testing.assert_allclose(cases["clean"][key],clean,atol=1e-8,rtol=0)
        for row in cases.values():
            if key in row:
                delta = np.subtract(row[key],cases["clean"][key])
                row[view+"_shift_mm"] = delta.tolist()
                row[view+"_xy_shift_mm"] = float(np.linalg.norm(delta[:2]))
    result = dict(tips=tips,archive=str(folder),near_command_count=177,
                  q_rad=q.tolist(),fk_m=fk.tolist(),cases=cases,
                  scope="Fixed archived survey and near RGB estimates. Changes relative to clean, no policy steps.")
    (out/"report.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(cases,indent=2))


def judge(eye, target, height):
    data = eye.data
    cap = data.xpos[target] + height*data.xmat[target,2::3]
    return label(eye.renderer.scene,eye.model,data,dict(cap=cap))["cap"]


def error(uv,gt,case):
    # Score the unwarped ray only. No label enters the receiver or actor.
    pixel = uv.copy()
    if case == "cy":
        pixel[1] += .25
    if case == "fx":
        pixel[0] = (pixel[0]-PRINCIPAL[0])/1.001+PRINCIPAL[0]
    h = np.linalg.solve(gt["plane"],np.r_[pixel+.5,1.])
    return np.linalg.norm(pixel+.5-gt["uv"]), h[:2]/h[2]


def compare(out,clean_dir):
    """Find the first changed image before any feedback from different controls."""
    clean = dict(np.load(clean_dir/"inputs.npz"))
    ref = json.loads((clean_dir/"report.json").read_text())
    rows = {}
    for file in sorted(out.glob("*/inputs.npz")):
        if file.parent.name=="clean":
            continue
        probe = dict(np.load(file))
        meta = json.loads((file.parent/"report.json").read_text())
        for key in ("checkpoint","version","tips","start"):
            assert meta.get(key)==ref.get(key)
        n = min(len(probe["rgb"]),len(clean["rgb"]))
        differences = [(probe[k][:n]!=clean[k][:n]).any((1,2,3)) for k in ("rgb","crop")]
        align = "command" in clean and clean["command"].shape[1]==8
        if align:
            differences.append((probe["command"][:n,4:6]!=clean["command"][:n,4:6]).any(1))
        changed = np.flatnonzero(np.logical_or.reduce(differences))
        t = int(changed[0]) if len(changed) else n
        # Equal past RGB, commands and actions imply equal deterministic GRU memory.
        for k in clean:
            stop = min(n,t+1) if k in ("command","addr") else t
            if k=="command" and align:
                # Only the handover RGB estimate may differ at the first intervention.
                idx = [0,1,2,3,6,7]
                np.testing.assert_array_equal(clean[k][:stop,idx],probe[k][:stop,idx])
            else:
                np.testing.assert_array_equal(clean[k][:stop],probe[k][:stop])
        if t==n:
            rows[meta["case"]] = dict(first_changed_input=None,matched_steps=n)
            continue
        delta = probe["action"][:n]-clean["action"][:n]
        rows[meta["case"]] = dict(first_changed_input=t,matched_steps=t,
            first_delta=delta[t].tolist(),first_max=float(abs(delta[t]).max()),
            trajectory_max=float(abs(delta).max()),common_length=n)
        if align:
            delta_xy = probe["command"][0,4:6]-clean["command"][0,4:6]
            rows[meta["case"]]["handover_xy_delta_mm"] = delta_xy.tolist()
    result = dict(checkpoint=ref["checkpoint"],clean_dir=str(clean_dir),order=["X","Y","Z","roll","pitch","width"],
        scope="Normalized probe minus clean action. Only the first delta isolates an image change. "
              "Later actions also reflect different trajectory and recurrent memory.",cases=rows)
    with (out/"paired.json").open("x") as stream:
        json.dump(result,stream,allow_nan=False,indent=2)
    print(json.dumps(rows))


@torch.inference_mode()
def swap(out,checkpoint,clean_dir):
    """Replay one decision from the clean hidden state with another pair of images."""
    ref = json.loads((clean_dir/"report.json").read_text())
    paired = json.loads((out/"paired.json").read_text())["cases"]
    if ref["version"]=="v1":
        from vial_ppo_v1.learn import Actor
        keys = ("rgb","crop","addr")
    else:
        from .learn import Actor
        keys = ("rgb","crop","addr","command")
    weights = torch.load(checkpoint,map_location="cpu",weights_only=True)
    assert weights["update"]==ref["update"]
    align = weights["cfg"].get("align",False)
    if ref["version"]=="v2":
        actor = Actor(anticipate=weights["cfg"].get("anticipate",False),align=align)
    else:
        actor = Actor()
    actor.eval()
    actor.load_state_dict(weights["actor"])
    with np.load(clean_dir/"inputs.npz") as trace:
        clean = {k:torch.from_numpy(trace[k]) for k in keys}
        recorded = torch.from_numpy(trace["action"])
    # Each replay starts from the clean observation history at exactly that step.
    history = [torch.zeros(1,128)]
    for i in range(len(recorded)):
        _,memory = actor(*(clean[k][i:i+1] for k in keys),history[-1])
        history.append(memory)
    memory = torch.cat(history[:-1])
    rows = {}
    for case, pair in paired.items():
        with np.load(out/case/"inputs.npz") as trace:
            images = {k:torch.from_numpy(trace[k]) for k in ("rgb","crop")}
            if align:
                xy = torch.from_numpy(trace["command"][:,4:6])
        n = min(len(images["rgb"]),len(recorded))
        base = {k:v[:n] for k,v in clean.items()}
        control = actor(*base.values(),memory[:n])[0]
        row = rows[case] = dict(length=n,clean_cpu_gpu_max=float((control-recorded[:n]).abs().max()))
        first = pair["first_changed_input"]
        variants = {"both":("rgb","crop"),"global":("rgb",),"crop":("crop",)}
        if align:
            variants.update(handover_only=(),all_visual=("rgb","crop"))
        for name,sub in variants.items():
            inputs = dict(base)
            for k in sub:
                inputs[k] = images[k][:n]
            if name in ("handover_only","all_visual"):
                inputs["command"] = base["command"].clone()
                inputs["command"][:,4:6] = xy[:n]
            difference = actor(*inputs.values(),memory[:n])[0]-control
            row[name] = dict(max_abs=float(difference.abs().max()),
                             mean_abs=difference.abs().mean(0).tolist(),
                             first_delta=difference[first].tolist() if first is not None else None)
    result = dict(order=["X","Y","Z","roll","pitch","width"],version=ref["version"],
        update=ref["update"],scope="CPU actor-only normalized action changes at fixed clean GRU memory, "
        "address and controller history. Both swaps the two RGB arrays. Only handover_only and "
        "all_visual swap the initial visual XY. Later images include the effects of earlier controls.",cases=rows)
    with (out/"cpu_swap.json").open("x") as stream:
        json.dump(result,stream,allow_nan=False,indent=2)
    print("Max clean CPU-GPU difference",max(row["clean_cpu_gpu_max"] for row in rows.values()))
    for case, row in rows.items():
        print(case,*(round(row[name]["max_abs"],6) for name in variants))


def preview(out,case,frames,trace):
    text = ImageFont.load_default(size=17)
    snaps = []
    start = OCCLUSION.get(case,DROPS.get(case,60))
    snapshots = (start-1,start+2,start+6,start+10)
    for i,(frame,crop) in enumerate(frames):
        if i not in snapshots and case not in OCCLUSION:
            continue
        card = Image.new("RGB",(768,318),"#122536")
        card.paste(Image.fromarray(frame).resize((384,288)),(0,30))
        card.paste(Image.fromarray(crop).resize((288,288)),(432,30))
        draw = ImageDraw.Draw(card)
        err = trace[i]["frame_error_px"]
        desc = "No track" if err is None else f"Audit error {err:.3f} px"
        if trace[i]["held_crop"]:
            desc += f" / Crop age {trace[i]['crop_age_steps']}"
        draw.text((12,4),f"{case.upper()}   /   Input {i}   /   Frame {trace[i]['received']}",fill="white",font=text)
        draw.text((433,4),desc,fill="#98eedb",font=text)
        if i in snapshots:
            snaps.append(np.asarray(card))
        if case in OCCLUSION:
            yield card.tobytes()
    if snaps:
        Image.fromarray(np.vstack(snaps)).save(out/"inspection.jpg",quality=93)


def assess(args):
    start = perf_counter()
    if args.version == "v1":
        from vial_ppo_v1.environment import Pick
        from vial_ppo_v1.learn import PPO
        env = Pick(1,args.tips,profile="filtered")
    else:
        from .environment import Pick
        from .learn import PPO
        from .starts import Case
        # Use only four controller channels from the live environment. Any visual
        # handover feature must be estimated by the independently impaired receiver.
        env = Pick(1,args.tips,cases=[Case("AF5",height=args.height)],align=False)
    try:
        agent, update = PPO.load(args.checkpoint)
        align = args.version=="v2" and agent.cfg.align
        if align:
            from .alignment import xy_from_uv
        agent.reset(1)
        eye = env.eye
        stream = Stream(args.case,eye.render(env.prep.above),env.start.src,env.prep.plan["yaw_deg"],args.history)
        obs = env.reset()
        scores, rows, frames, records = [],[],[],[]
        for t in range(env.horizon):
            rx,frame,rgb,crop,uv = stream.receive(t,eye.frames[0])
            actor = dict(rgb=rgb[None],crop=crop[None],addr=obs["addr"])
            if "command" in obs:
                actor["command"] = obs["command"]
                if align:
                    if t==0:
                        if not np.isfinite(uv).all():
                            raise ValueError("Handover RGB did not resolve a target")
                        first_xy = xy_from_uv(uv,obs["command"][0,3])
                    actor["command"] = np.column_stack((obs["command"],first_xy[None],
                                                        env.u[:,:2]*1000)).astype(np.float32)
            if args.case == "clean":
                for k in ("rgb","crop"):
                    np.testing.assert_array_equal(actor[k],obs[k])
            action = agent.predict(actor)
            scores.append(judge(eye,env.start.target,env.start.height))
            px, xy = error(uv,scores[rx],args.case)
            _, now = error(uv,scores[t],args.case)
            frames.append((frame,crop))
            obs, _, term, trunc, info = env.step(action,auto_reset=False)
            h = info["history"]
            records.append(dict(actor,action=action,uv=uv[None],judge=env.j.copy(),
                                solves=h["solves"],ticks=h["ticks"],cmds=h["cmds"]))
            ok = bool(np.isfinite(uv).all())
            rows.append(dict(step=t,received=rx,stale=t-rx,valid=ok,
                             crop_age_steps=stream.crop_age,held_crop=not ok and stream.crop_age is not None,
                             frame_error_px=float(px) if ok else None,
                             current_xy_mm=now.tolist() if ok else None,
                             frame_xy_mm=xy.tolist() if ok else None,
                             correct_cell=bool(ok and np.max(abs(xy))<PITCH/2),
                             lift_mm=float(h["lift_mm"][0])))
            if term[0] or trunc[0]:
                break
        episode = info["episodes"][0]
    finally:
        env.close()
    data = {k:np.concatenate([r[k] for r in records]) for k in records[0]}
    np.savez_compressed(args.out/"inputs.npz",**data)
    (args.out/"trace.json").write_text(json.dumps(rows,allow_nan=False,indent=2))
    valid = [r for r in rows if r["valid"]]
    result = dict(episode)
    result.update(crop_history=args.history,held_crop_steps=sum(r["held_crop"] for r in rows),
                  max_crop_age_steps=max(r["crop_age_steps"] or 0 for r in rows))
    if align:
        result["handover_xy_mm"] = first_xy.tolist()
    if "case" in result:
        result["start"] = result.pop("case")
    # Environment-side tracking is unmodified. Count losses in the actor's stream.
    result["clean_renderer_losses"] = result.pop("lost_frames",None)
    result.update(case=args.case,probe=PROBES[args.case],tips=args.tips,checkpoint=str(args.checkpoint),
                  version=args.version,update=update,lost_frames=len(rows)-len(valid),
                  stale_frames=sum(r["stale"]>0 for r in rows),max_age_steps=max(r["stale"] for r in rows),
                  wrong_cell=sum(not r["correct_cell"] for r in valid),
                  max_frame_error_px=max(r["frame_error_px"] for r in valid),
                  max_current_error_mm=max(np.linalg.norm(r["current_xy_mm"]) for r in valid))
    if args.case in OCCLUSION:
        begin = OCCLUSION[args.case]
        clear = begin + 6
        result["first_correct_after_clear"] = next((r["step"] for r in rows[clear:] if r["correct_cell"]),None)
        result["missed_during_occlusion"] = sum(not r["valid"] for r in rows[begin:clear])
        if len(rows)>clear:
            result["first_visible_error_px"] = rows[clear]["frame_error_px"]
            result["target_shift_px"] = float(np.linalg.norm(np.subtract(scores[clear]["uv"],scores[begin-1]["uv"])))
        cmd = ["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","768x318",
               "-r","15","-i","-","-an","-c:v","libx264","-threads","2","-crf","17",
               "-pix_fmt","yuv420p","-movflags","+faststart",str(args.out/"input.mp4")]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as ff:
            for part in preview(args.out,args.case,frames,rows):
                ff.stdin.write(part)
            ff.stdin.close()
            if ff.wait():
                raise RuntimeError("FFmpeg failed")
    else:
        list(preview(args.out,args.case,frames,rows))
    result["wall_s"] = perf_counter()-start
    (args.out/"report.json").write_text(json.dumps(result,allow_nan=False,indent=2))
    print(args.case, result["reason"],result["length"],result["peak_lift_mm"],result["lost_frames"],
          result["wrong_cell"],result["max_frame_error_px"],result["wall_s"],flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips",choices=["slim"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--clean-dir",type=Path,help="External clean trial directory for --compare and --swap")
    p.add_argument("--history",action="store_true",help="Reuse the last detected RGB crop for up to six lost frames")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--case",choices=list(PROBES))
    mode.add_argument("--archive",type=Path,help="Offline perturbation audit on the V1 common_near archive")
    mode.add_argument("--compare",action="store_true",help="Compare completed trials in --out to the clean trial")
    mode.add_argument("--swap",action="store_true",help="Replay paired images on the CPU with fixed history")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--version",choices=["v1","v2"])
    p.add_argument("--height",type=float,default=0.,help="Earlier handover in millimetres for v2")
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    clean_dir = args.clean_dir or args.out/"clean"
    if args.swap:
        if not args.checkpoint:
            p.error("--swap requires --checkpoint")
        swap(args.out,args.checkpoint,clean_dir)
    elif args.compare:
        compare(args.out,clean_dir)
    elif args.archive:
        args.out.mkdir(parents=True)
        archived_fit(args.archive,args.tips,args.out)
    else:
        if not args.version or not args.checkpoint:
            p.error("--case requires --version and --checkpoint")
        args.out = args.out/args.case
        args.out.mkdir(parents=True)
        assess(args)
