"""Small direct Pick PPO runs. All training statistics refer to curriculum episodes."""
import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter, process_time

import mujoco
import numpy as np
import pynvml
import torch

from .environment import Pick
from .learn import Config, PPO


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips", choices=["slim"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--updates", type=int, default=10, help="Additional PPO updates")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--profile", choices=["pilot","filtered"])
    p.add_argument("--resume", type=Path)
    p.add_argument("--seed", type=int, default=42)
    for key in ("lr", "std", "ent_coef"):
        p.add_argument("--" + key.replace("_", "-"), type=float)
    for key in ("rollout", "minibatch", "seq", "epochs"):
        p.add_argument("--" + key, type=int)
    args = p.parse_args()
    if args.resume:
        saved = json.loads((args.resume.parent/"config.json").read_text())["env"].get("profile","pilot")
        if args.profile and args.profile != saved:
            p.error("Resume with the original executor and critic schema")
        args.profile = saved
    elif args.profile is None:
        args.profile = "pilot"
    if args.resume and args.std is not None:
        p.error("A resumed run retains the learned policy standard deviations")
    return args


def cpu_capacity():
    quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
    return len(os.sched_getaffinity(0)) if quota == "max" else int(quota) / int(period)


def sample_gpu(stop, start):
    # On the single-device leaf worker both EGL and CUDA use NVML device zero.
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    samples = []
    while True:
        util = pynvml.nvmlDeviceGetUtilizationRates(gpu).gpu
        mib = pynvml.nvmlDeviceGetMemoryInfo(gpu).used / 2**20
        samples.append((perf_counter() - start, util, mib))
        if stop.wait(0.25):
            return np.array(samples)


def log(path, obj):
    with path.open("a") as f:
        print(json.dumps(obj, allow_nan=False), file=f)


def episode_metrics(episodes):
    names = dict(episode_reward="reward", length="length", strict_rate="strict",
                 collision_rate="collision", side_rate="side", grasp_rate="grasp",
                 lift_rate="lift", peak_lift_mm="peak_lift_mm")
    metrics = {k: float(np.mean([e[v] for e in episodes])) if episodes else None
               for k, v in names.items()}
    for key in sorted({k for e in episodes for k in e["components"]}):
        metrics["reward_" + key] = float(np.mean([e["components"].get(key, 0.) for e in episodes]))
    return metrics


def iteration(args, env, agent, obs, update, pool, cores):
    episodes, history, actions = [], [], []
    rgb, crop, addr = [], [], []
    ticks = frames = 0
    physics = render = inference = 0.
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    stop = threading.Event()
    cpu, start = process_time(), perf_counter()
    monitor = pool.submit(sample_gpu, stop, start)
    try:
        for step in range(agent.cfg.rollout):
            # Preserve one lane for offline actor replay, including occluded crops.
            rgb.append(obs["rgb"][0].copy())
            crop.append(obs["crop"][0].copy())
            addr.append(obs["addr"][0].copy())
            t = perf_counter()
            action = agent.act(obs)
            inference += perf_counter() - t
            obs, reward, term, trunc, info = env.step(action)
            agent.record(reward, term, trunc, info["final_state"])
            for episode in info["episodes"]:
                episodes.append(dict(episode, update=update, rollout_step=step))
            ticks += info["ticks"]
            frames += info["frames"]
            physics += info["physics_s"]
            render += info["render_s"]
            actions.append(action)
            history.append({k: np.copy(v) for k, v in dict(info["history"], reward=reward,
                                                          terminated=term, truncated=trunc).items()})
        torch.cuda.synchronize()
        sampled = perf_counter()
        metrics = agent.update(obs)
        torch.cuda.synchronize()
        end = perf_counter()
        cpu_used = process_time() - cpu
    finally:
        stop.set()
    gpu = monitor.result()
    total, rollout_s = end - start, sampled - start
    batch = len(actions) * args.envs
    a = np.stack(actions)
    data = {k: np.stack([h[k] for h in history]) for k in history[0]}
    data.update(actions=a, gpu_samples=gpu, rgb0=rgb, crop0=crop, addr0=addr)
    np.savez_compressed(args.out / f"rollout_{update:03d}.npz", **data)
    for episode in episodes:
        log(args.out / "episodes.jsonl", episode)
    metrics.update(episode_metrics(episodes))
    metrics.update(
        update=update, episodes=len(episodes), decisions=batch, ticks=int(ticks), frames=int(frames),
        mean_action=a.mean((0, 1)).tolist(), std_action=a.std((0, 1)).tolist(),
        saturation=(np.abs(a) >= 0.95).mean((0, 1)).tolist(),
        rollout_s=rollout_s, update_s=end - sampled, physics_s=float(physics), render_s=float(render),
        inference_ms=1000 * inference / len(actions), sps=batch / rollout_s, train_sps=batch / total,
        physics_fps=ticks / physics, rgb_fps=frames / render, ticks_per_s=ticks / rollout_s,
        frames_per_s=frames / rollout_s, cpu_cores=cpu_used / total,
        cpu_pct=100 * cpu_used / (cores * total), gpu_pct=float(gpu[:, 1].mean()),
        gpu_peak_mib=float(gpu[:, 2].max()), torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    return obs, metrics


def run(args, env, start):
    obs = env.reset()
    fields = ("rollout", "seq", "minibatch", "epochs", "ent_coef", "lr", "std")
    changes = {k: getattr(args, k) for k in fields if getattr(args, k) is not None}
    if args.resume:
        agent, first = PPO.load(args.resume, lr=args.lr)
        for key, value in changes.items():
            setattr(agent.cfg, key, value)
    else:
        agent, first = PPO(obs["state"].shape[-1], Config(**changes)), 0
        if args.profile == "filtered":
            # Shift only the initial exploratory jaw distribution into the loaded regime.
            with torch.no_grad():
                agent.actor.mu.bias[5] = np.arctanh(-.55).item()
    agent.reset(args.envs)
    cores = cpu_capacity()
    record = dict(args=vars(args), ppo=asdict(agent.cfg), env=env.spec, first_update=first,
                  cpu_capacity=cores, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  cuda=torch.version.cuda, mujoco=mujoco.__version__)
    (args.out / "config.json").write_text(json.dumps(record, default=str, indent=2))
    agent.save(args.out / f"step_{first:03d}.pt", first)
    print(json.dumps(record, default=str), flush=True)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for j in range(1, args.updates + 1):
            u = first + j
            before = perf_counter()
            obs, metrics = iteration(args, env, agent, obs, u, pool, cores)
            if j % 5 == 0 or j == args.updates:
                agent.save(args.out / f"step_{u:03d}.pt", u)
            metrics.update(wall_s=perf_counter() - before, elapsed_s=perf_counter() - start)
            log(args.out / "metrics.jsonl", metrics)
            print(json.dumps(metrics), flush=True)
    err = agent.export(args.out / "actor.pt", obs)
    result = dict(export_max_abs_error=err, elapsed_s=perf_counter() - start)
    (args.out / "export.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


def main():
    start = perf_counter()
    args = arguments()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    pynvml.nvmlInit()
    torch.backends.cudnn.allow_tf32 = args.profile == "pilot"
    env = Pick(n=args.envs, tips=args.tips, profile=args.profile)
    try:
        run(args, env, start)
    finally:
        env.close()
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
