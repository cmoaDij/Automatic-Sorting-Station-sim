"""Short scalar and parallel controls. These scripted actions are never training data."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from vial_rgb_eval_v2.grid import survey

from .environment import Pick
from .learn import Config, PPO
from .physics import SCALE


def verify(env, out):
    n = env.n
    obs = env.reset()
    eye = env.eye
    common = eye.render(env.prep.common)
    seen = survey(common[:, :, ::-1])
    print("Common survey", seen["AF5"], seen["BF6"], flush=True)
    for name, frame in [("common", common), ("pregrasp", eye.render(env.prep.above)),
                        ("wrist", eye.frames[0]), ("global", obs["rgb"][0]), ("crop", obs["crop"][0])]:
        Image.fromarray(frame).save(out/f"{name}.png")
    torch.manual_seed(42)
    agent = PPO(obs["state"].shape[1], Config())
    agent.reset(n)
    a = agent.predict(obs)
    agent.reset(n)
    np.testing.assert_array_equal(a, agent.predict(dict(obs, state=np.full_like(obs["state"], np.nan))))
    agent.reset(n)
    np.testing.assert_array_equal(a, agent.predict({k: obs[k] for k in ("rgb","crop","addr")}))
    assert obs["addr"][0].tolist() == [0,5,4,1,5,5]
    # Check FK of the applied seven-channel command in each signed axis.
    for k in range(5):
        move = np.zeros((n,6))
        move[:, k] = 0.25
        move[:, 5] = 1
        _, _, term, _, step = env.step(move)
        assert not term.any()
        expected = np.zeros(6)
        expected[k] = SCALE[k]*.25
        np.testing.assert_allclose(env.arm.fk(env.batch.data[0].ctrl[:6]), env.target(expected), atol=1e-7)
        env.reset()
    frames, trace, episode = [], [], None
    for t in range(65):
        move = np.tile([0.,0.,float(t>=22),0.,0.,-1.], (n,1))
        move[1:, 5] = 1.
        obs, _, term, _, step = env.step(move, auto_reset=False)
        d = env.batch.data[0]
        assert d.time == eye.timestamps[0]
        if t in (0, 34, 56):
            np.testing.assert_array_equal(eye.frames[0], eye.render(d.qpos))
        np.testing.assert_allclose(d.ctrl[6:8], np.array([.5,-.5])*env.u[0,5])
        if t == 8 and n > 1:
            saved = d.qpos.copy()
            env.restart([1])
            np.testing.assert_array_equal(d.qpos, saved)
        trace.append(np.r_[d.qpos[:8], d.xpos[env.start.target], eye.uv[0], step["history"]["pieces"][0].sum()])
        if t in (0, 20, 35, 55):
            frames.append(eye.frames[0])
        if term[0]:
            episode = step["episodes"][0]
            break
    print("Control", episode, flush=True)
    assert episode["strict"] and episode["hold_ticks"] == 360 and episode["lost_frames"] == 0
    if n > 1:
        assert not env.j[1:, 1].any() and not env.j[1:, 6].any()
        np.testing.assert_array_equal(trace, np.load(out.parent/"single/control.npy"))
    np.save(out/"control.npy", trace)
    Image.fromarray(np.vstack([np.hstack(frames[:2]), np.hstack(frames[2:])])).save(out/"control.jpg")
    report = dict(worlds=n, scripted_control=episode, critic_poison_equal=True,
                  time_sync=True, axis_check=True, width_check=True, spec=env.spec,
                  source=seen["AF5"]["state"], vacancy=seen["BF6"]["state"])
    (out/"checks.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tips", choices=["slim"], required=True)
    p.add_argument("--envs", choices=[1,8], type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir()
    t = perf_counter()
    env = Pick(args.envs, args.tips)
    try:
        verify(env, args.out)
    finally:
        env.close()
    print("Pass", perf_counter()-t)
