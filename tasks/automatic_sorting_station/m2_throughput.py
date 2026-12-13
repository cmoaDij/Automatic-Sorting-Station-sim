"""Measure batched stepping and reset on the same M2 GPU PGS profile."""

import statistics
import time

from m2_native import ParallelStation
from m2_physics import GpuCapacityMonitor
from m2_run import execute


def run(args):
    import torch

    from simulation.results import write_json

    free_before, _ = torch.cuda.mem_get_info()
    start = time.perf_counter()
    station = ParallelStation(args.scene, args.envs, gpu_pgs=True)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - start
    free_after, _ = torch.cuda.mem_get_info()

    tubes, _, initial, _ = station.props[0]
    if tubes.count != 115 * args.envs or not initial.is_cuda:
        raise RuntimeError("The throughput check requires all 115 dynamic vials in every CUDA replica.")
    capacity = GpuCapacityMonitor(station.world.stage)
    capacity.sample()
    arm_name = "primary"
    joints = station.arms[arm_name].get_joint_positions(joint_indices=station.axes[arm_name])
    lanes = torch.arange(args.envs, device=joints.device)
    target = joints.clone()
    target[:, 0] += torch.where(lanes % 2 == 0, .01, -.01)
    steps = station.control_hz // 4
    durations = []
    resets = []
    for _ in range(3):
        started = time.perf_counter()
        station.reset(lanes)
        torch.cuda.synchronize()
        resets.append(time.perf_counter() - started)
        started = time.perf_counter()
        for _ in range(steps):
            actual = station.step(arm_name, target)
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - started)
        capacity.sample()
    end, _ = tubes.get_world_poses()
    control_rate = args.envs * steps / statistics.median(durations)
    result = {
        "scene": station.scene, "backend": "PhysX GPU PGS", "gpu": torch.cuda.get_device_name(),
        "replicas": args.envs, "vials_per_replica": tubes.count // args.envs,
        "physics_hz": station.hz, "control_hz": station.control_hz,
        "simulated_s_per_replica": steps / station.control_hz,
        "control_env_steps_per_wall_s": control_rate,
        "physics_env_steps_per_wall_s": control_rate * station.hz / station.control_hz,
        "step_wall_s": durations, "reset_wall_s": resets, "load_wall_s": load_s,
        "scene_gpu_memory_delta_mib": (free_before - free_after) / 2**20,
        "max_vial_shift_mm": float(torch.linalg.vector_norm(end - initial, dim=1).max() * 1000),
        "joint_1_response_rad": (actual[:, 0] - joints[:, 0]).tolist(),
        "gpu_buffers": capacity.buffers,
    }
    write_json(args.output / "throughput.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    execute(run)
