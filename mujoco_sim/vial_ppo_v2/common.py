"""Open A/F5 Pick check from the common RGB survey and a physical approach."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from vial_pick_v2.bridge import Order
from vial_ppo_v1.common import SurveyApproach, near_cap
from vial_ppo_v1.vision import Wrist
from vial_task.replay import camera
from vial_task.slim import DEPTH_M
from . import starts
from .environment import Pick
from .learn import PPO
from .replay import repeat
from .train import evaluate


class Survey(SurveyApproach, starts.Handover):
    """Use the RGB survey plan and stop its descent at the V2 handover."""


class Registered(Survey):
    def follow(self, phase, path):
        assert phase == "descent"
        self.near_pose = self.above
        eye = Wrist(1, self.s.tips)
        try:
            self.near = eye.render(self.above)
        finally:
            eye.close()
        arm = self.motion.arm
        cap = near_cap(self.near, arm.fk(self.above[:6]))
        self.measurements["local_cap_mm"] = (cap*1000).tolist()
        # Physically visit the corrected pregrasp. The actor's Z reference then
        # comes from FK of this command minus 24 mm, exactly as during training.
        pose = arm.fk(path[0])
        grasp = cap - [0, 0, DEPTH_M] - pose[:3, :3] @ self.s.info["pinch_in_flange_m"]
        seed = path[0]
        refined = []
        for height in np.linspace(.024, 0., 13):
            pose[:3, 3] = grasp + [0, 0, height]
            seed = arm.solve(pose, seed)
            refined.append(seed)
        self.plan["descent"] = refined
        Order.move_joints(self, "registration", refined[0])
        self.above = self.s.data.qpos.copy()
        super().follow(phase, refined)


def create(cfg, tips, survey_only, align):
    # Scope the preparation override to the single CLI evaluation. Keep all
    # reset, inventory, no-contact, actuator and terminal checks in the V2 path.
    with patch.object(starts, "Handover", Survey if survey_only else Registered):
        return Pick(1, tips, [starts.Case("AF5", height=2.)], objective=cfg["objective"],
                    horizon=cfg["horizon"], align=align)


def run(args):
    agent, update = PPO.load(args.source)
    cfg = json.loads((args.source.parent/"config.json").read_text())["env"]
    out = args.out
    out.mkdir()
    env = create(cfg, args.tips, args.survey_only, agent.cfg.align)
    try:
        p = env.prep
        assert cfg["dynamics"] == env.spec["dynamics"] and cfg["render"] == env.eye.key
        Image.fromarray(p.image).save(out/"survey.png")
        if not args.survey_only:
            Image.fromarray(p.near).save(out/"near.png")
        Image.fromarray(env.eye.render(p.above)).save(out/"pregrasp.png")
        obs = env.reset()
        Image.fromarray(env.eye.frames[0]).save(out/"handover.png")
        Image.fromarray(obs["crop"][0]).save(out/"crop.png")
        np.savez_compressed(out/"approach.npz", cmds=p.actions, qpos=p.frames,
                            pregrasp_cmd=p.plan["descent"][0], handover_cmd=env.start.data.ctrl[:8])
        env.spec.update(task="open_common_survey_scripted_approach_then_local_pick",
                        near_registration=not args.survey_only, measurements=p.measurements,
                        scripted_ticks=env.start.ticks, initial_supported=p.result["initial_supported"],
                        z_reference_m=float(env.z_reference[0]), handover_command=obs["command"][0].tolist(),
                        handover_uv=env.eye.uv[0].tolist())
        record = dict(checkpoint=str(args.source), update=update, env=env.spec)
        (out/"config.json").write_text(json.dumps(record, indent=2))
        print(p.measurements, obs["command"][0], flush=True)
        evaluate(env, agent, out/"policy")
    finally:
        env.close()


def script_views(env, source, registered):
    """Check the original physical preparation and insert the actual camera exposures."""
    p, eye = env.prep, env.eye
    with np.load(source/"approach.npz") as saved:
        for key, actual in (("cmds", p.actions), ("qpos", p.frames),
                            ("pregrasp_cmd", p.plan["descent"][0]),
                            ("handover_cmd", env.start.data.ctrl[:8])):
            np.testing.assert_array_equal(actual, saved[key], err_msg=key)
    wide = camera([.22, -.05, .972], .61, 116, -33)
    events = p.result["events"]
    # The logged 30 Hz physical samples precede integration by one tick.
    # The survey, near exposure and tracker seed use the integrated pose.
    poses = [(s["step"]-1, q, s["phase"]) for s, q in zip(p.trace, p.frames, strict=True)]
    poses.append((events["survey"]["step"], p.common, "survey.png"))
    if registered:
        poses.append((events["settle"]["step"], p.near_pose, "near.png"))
    seed = "registration" if registered else "settle"
    poses += [(events[seed]["step"], p.above, "pregrasp.png"),
              (env.start.ticks, env.start.data.qpos, "handover.png")]
    views = []
    for tick, pose, label in sorted(poses, key=lambda frame: frame[0]):
        rgb = eye.render(pose)
        if label.endswith(".png"):
            np.testing.assert_array_equal(rgb, Image.open(source/label), err_msg=label)
        eye.renderer.update_scene(eye.data, camera=wide)
        views.append((tick, label, np.hstack((eye.renderer.render(), rgb))))
    return views


def encode(stem, record, scripted, policy, log, row):
    cfg = record["env"]
    near = cfg["near_registration"]
    name = "Survey + near registration" if near else "Survey-only approach"
    labels = {"survey.png": "Survey RGB    /    A/F5 occupied, B/F6 empty",
              "near.png": "Near RGB    /    Refine cap position",
              "pregrasp.png": "Tracker seed    /    +24 mm pregrasp",
              "handover.png": "Open jaws    /    +2 mm handover"}
    ticks = cfg["scripted_ticks"] + np.cumsum(log["ticks"])
    clips = scripted + list(zip(ticks, ["policy"]*len(policy), policy, strict=True))
    title, body = (ImageFont.load_default(size=k) for k in (25, 21))
    mint, blue, amber = "#80EBD1", "#ACCCFF", "#FFCE82"
    stills = []
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x652", "-r", "15", "-i", "-", "-an", "-c:v", "libx264",
               "-threads", "2", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags",
               "+faststart", str(stem.with_suffix(".mp4"))]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as ff:
        for k, (tick, phase, rgb) in enumerate(clips):
            i = k-len(scripted)
            frame = Image.new("RGB", (1280, 652), "#102237")
            frame.paste(Image.fromarray(rgb), (0, 62))
            draw = ImageDraw.Draw(frame)
            draw.text((20, 15), f"A/F5    /    {name}", "white", title)
            draw.text((660, 15), "Wrist RGB", mint, title)
            draw.text((1258, 19), "MuJoCo    /    0.5x + stills", blue, body, anchor="rt")
            if i < 0:
                mode, color = "01    /    Scripted motion", blue
                detail = labels.get(phase, phase.capitalize())
                info = "Common start    /    199 free vials    /    Slim tips"
            else:
                mode, color = "02    /    RGB Pick PPO", mint
                detail = f"Rise  {log['lift_mm'][i]:.2f} mm     /     Hold  {int(log['judge'][i, 2])} of 360 ticks"
                info = f"Step  {i+1}    /    Z command  {1000*log['command_pose'][i, 2]:+.2f} mm    /    Z action  {log['action'][i, 2]:+.3f}"
                if i == len(policy)-1:
                    detail = ("Strict pass" if row["strict"] else row["reason"].upper())+"     /     "+detail
            draw.text((20, 556), mode, color, title)
            draw.text((1258, 559), detail, "white", body, anchor="rt")
            draw.text((20, 600), f"Sim  {tick/720:.3f} s    /    Update  {record['update']}", blue, body)
            draw.text((1258, 600), info, amber, body, anchor="rt")
            draw.rectangle((0, 645, 1280*tick/ticks[-1], 652), fill=color)
            if phase in ("survey.png", "near.png", "handover.png") or i in (len(policy)//2, len(policy)-1):
                stills.append(np.asarray(frame.resize((800, 408))))
            count = 20 if k==len(clips)-1 else 11 if phase in labels else 1
            ff.stdin.write(frame.tobytes()*count)
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Movie encoder failed")
    Image.fromarray(np.vstack(stills)).save(stem.with_suffix(".jpg"), quality=93)


def render(args):
    begin = perf_counter()
    source, out = args.source, args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".json", ".jpg", ".mp4"):
        if out.with_suffix(ext).exists():
            raise FileExistsError(out.with_suffix(ext))
    record = json.loads((source/"config.json").read_text())
    cfg = record["env"]
    row = json.loads((source/"policy/episodes.jsonl").read_text())
    with np.load(source/"policy/lane_0.npz") as saved:
        data = dict(saved)
    assert cfg["tips"] == args.tips
    env = create(cfg, args.tips, not cfg["near_registration"], cfg["align"])
    try:
        assert cfg["dynamics"] == env.spec["dynamics"] and cfg["render"] == env.eye.key
        assert env.start.ticks == cfg["scripted_ticks"]
        scripted = script_views(env, source, cfg["near_registration"])
        policy = repeat(env, data, row)
    finally:
        env.close()
    encode(out, record, scripted, policy, data, row)
    report = dict(source=str(source), tips=args.tips, reason=row["reason"],
                  scripted_ticks=cfg["scripted_ticks"], policy_ticks=int(sum(data["ticks"])),
                  exact_preparation=True, exact_exposures=True, exact_solves=True,
                  exact_judge=True, wall_s=perf_counter()-begin)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Checkpoint, or a recorded run directory for --movie")
    parser.add_argument("--tips", required=True, choices=["slim"])
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--survey-only", action="store_true",
                       help="Skip near registration for the approach. Keep local PPO wrist tracking.")
    group.add_argument("--movie", action="store_true", help="Replay a run and use --out as movie stem")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    args = parser.parse_args()
    render(args) if args.movie else run(args)
