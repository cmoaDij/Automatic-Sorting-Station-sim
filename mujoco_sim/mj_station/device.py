"""Compare an identical full-stock, gravity-only hold on CPU and MuJoCo Warp."""

import argparse
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from .run import save


def probe(directory, worlds, ticks):
    import mujoco_warp as mw
    import warp as wp

    m = mj.MjModel.from_binary_path(str(directory/"station.mjb"))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    frames = round(1 / (m.opt.timestep*30))*ticks
    start_q = d.qpos.copy()
    ids = np.array([m.joint("free_"+str(k)).qposadr[0] for k in range(200)])
    indices = ids[:,None] + np.arange(3)
    def displacement(q):
        return np.linalg.norm(q[...,indices]-start_q[indices],axis=-1).max()*1000
    start = perf_counter()
    mj.mj_step(m, d, nstep=frames)
    cpu = perf_counter()-start
    reference = dict(steps_s=frames/cpu, max_shift_mm=displacement(d.qpos),
                     warnings=d.warning.number.tolist(), contacts=d.ncon)
    print("CPU", reference)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    stats = []
    with wp.ScopedDevice("cuda:0"):
        model = mw.put_model(m)
        for n in worlds:
            # Size the static allocations from the measured reset, check overflow below.
            def fresh():
                return mw.put_data(m, d, nworld=n, nconmax=2*d.ncon, njmax=2*d.nefc)
            data = fresh()
            begin = perf_counter()
            mw.step(model,data)
            wp.synchronize()
            compile_time = perf_counter()-begin
            print("Warmup", n, compile_time, data.overflow.numpy(), data.nacon.numpy())
            del data
            data = fresh()
            with wp.ScopedCapture() as capture:
                mw.step(model,data)
            wp.synchronize()
            begin = perf_counter()
            for _ in range(frames):
                wp.capture_launch(capture.graph)
            wp.synchronize()
            duration = perf_counter()-begin
            q = data.qpos.numpy()
            sample = dict(worlds=n, steps_s=n*frames/duration, seconds=duration,
                          first_step_s=compile_time, max_shift_mm=displacement(q),
                          contacts=int(data.nacon.numpy()[0]), overflow=data.overflow.numpy().tolist(),
                          gpu_time_s=data.time.numpy().tolist(), finite=bool(np.isfinite(q).all()))
            print("GPU", sample)
            stats.append(sample)
    return dict(model=str(directory), nv=m.nv, geoms=m.ngeom, steps_per_world=frames,
                cpu=reference, gpu=stats, device=wp.get_device("cuda:0").name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--worlds", nargs="+", type=int, default=[1,8])
    p.add_argument("--ticks", type=int, default=1)
    args = p.parse_args()
    save(args.output, probe(args.model,args.worlds,args.ticks))
