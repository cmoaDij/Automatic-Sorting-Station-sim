"""Fresh physical Pick episodes with deterministic checkpoints or exact rollout replay."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from vial_task.replay import camera
from .environment import Pick
from .learn import PPO


def video(path, title, views, trace, result):
    encoder = ["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1280x604",
               "-r","15","-i","-","-an","-c:v","libx264","-threads","3","-crf","17","-pix_fmt",
               "yuv420p","-movflags","+faststart",str(path)]
    font, small = [ImageFont.load_default(size=i) for i in (24,18)]
    stills = []
    with subprocess.Popen(encoder,stdin=subprocess.PIPE) as ff:
        for i, (view, row) in enumerate(zip(views,trace,strict=True)):
            frame = Image.new("RGB",(1280,604),"#102032")
            frame.paste(Image.fromarray(view),(0,54))
            draw = ImageDraw.Draw(frame)
            draw.text((20,14),title,fill="white",font=font)
            draw.text((660,14),"Wrist RGB    /    0.5x speed",font=font,fill="#8ae3da")
            draw.text((1258,17),"A/F5     /     open at depth",anchor="rt",font=small,fill="white")
            status = result["reason"] if i == len(views)-1 else f'{row["hold_ticks"]} / 360 hold ticks'
            draw.text((18,552),f'{row["time_s"]:.2f} s    |    Rise {row["lift_mm"]:.3f} mm    |    Slide {row["width_mm"]:.3f} mm    |    Pads {row["left"]:.2f} / {row["right"]:.2f} N',font=small,fill="white")
            draw.text((1258,552),status,font=small,anchor="rt",fill="#ffcf88")
            draw.rectangle((0,598,1280*(i+1)/len(views),604),fill="#8ae3da")
            if i in (0,len(views)//2,len(views)-1):
                stills.append(np.asarray(frame.resize((768,362))))
            ff.stdin.write(frame.tobytes())
        for _ in range(12):
            ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("ffmpeg failed")
    Image.fromarray(np.vstack(stills)).save(path.with_suffix(".jpg"),quality=93)


def run(env, checkpoint, out, replay=None, save_video=True, blank=False):
    out.mkdir()
    raw = np.load(replay) if replay else None
    if replay:
        update = int(raw["rollout"])
    else:
        agent, update = PPO.load(checkpoint)
        agent.reset(1)
    eye = env.eye
    obs = env.reset()
    d = env.batch.data[0]
    close = camera([.129,-.056,.90], .144, 104, -21)
    views, trace, history, frames = [], [], [], []
    for idx in range(env.horizon):
        if raw is None:
            actor = {k: obs[k] for k in ("rgb", "crop", "addr")}
            if blank:
                actor["rgb"] = np.zeros_like(actor["rgb"])
                actor["crop"] = np.zeros_like(actor["crop"])
            action = agent.predict(actor)
        else:
            action = raw["actions"][idx:idx+1]
        frames.append((obs["rgb"][0],obs["crop"][0],obs["addr"][0]))
        obs, reward, term, trunc, info = env.step(action,auto_reset=False)
        h = info["history"]
        history.append(dict(h, action=action, reward=reward, qpos=d.qpos[None].copy()))
        k = h["ticks"][0]-1
        left, right = h["solves"][0,k,1:3]
        trace.append(dict(time_s=d.time-env.start.data.time,lift_mm=float(h["lift_mm"][0]),
                          hold_ticks=int(env.j[0,2]),width_mm=float(1000*(d.qpos[6]-d.qpos[7])),
                          left=float(left),right=float(right), action=action[0].tolist(),
                          commanded=h["command_pose"][0].tolist(),reward=float(reward[0])))
        if save_video:
            eye.renderer.update_scene(eye.data,camera=close)
            views.append(np.hstack((eye.renderer.render(),eye.frames[0])))
        if term[0] or trunc[0]:
            break
    result = info["episodes"][0]
    mode = "Rollout replay" if replay else "Blind control" if blank else "Deterministic"
    result.update(mode=mode, update=update, checkpoint=None if replay else str(checkpoint), env=env.spec)
    if raw is not None:
        result.update(lane=int(raw["lane"]), episode=int(raw["episode"]), replay=str(replay))
        assert len(trace)==len(raw["actions"])
        np.testing.assert_array_equal([r["lift_mm"] for r in trace],raw["lift_mm"])
        np.testing.assert_array_equal(env.j[0],raw["judge"][-1])
    (out/"report.json").write_text(json.dumps(result,indent=2))
    (out/"trace.json").write_text(json.dumps(trace,indent=2))
    data = {key:np.stack([x[key][0] for x in history]) for key in history[0]}
    np.savez_compressed(out/"states.npz",**data,rgb=[x[0] for x in frames],
                        crop=[x[1] for x in frames],addr=[x[2] for x in frames])
    if save_video:
        label = f"Recorded actions    /    Rollout {update}" if replay else f"{mode}    /    Pick PPO    /    Update {update}"
        video(out/"pick.mp4",label,views,trace,result)
    print(out.name, result["reason"],result["length"],result["peak_lift_mm"],result["side_ticks"],flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips",choices=["slim"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--offset",type=float,nargs=2,default=(0.,0.),help="Physical approach error, mm")
    p.add_argument("--replay",type=Path)
    p.add_argument("--no-video",action="store_true")
    p.add_argument("--blank",action="store_true")
    p.add_argument("checkpoints",type=Path,nargs="+")
    a = p.parse_args()
    a.out.mkdir(parents=True)
    parent = a.checkpoints[0].parent
    profile = json.loads((parent/"config.json").read_text())["env"].get("profile","pilot")
    torch.backends.cudnn.allow_tf32 = profile == "pilot"
    env = Pick(1,a.tips,profile=profile,offset=a.offset)
    try:
        for path in a.checkpoints:
            assert path.parent == parent
            run(env,path,a.out/("recorded" if a.replay else path.stem),a.replay,not a.no_video,a.blank)
    finally:
        env.close()


if __name__ == "__main__":
    main()
