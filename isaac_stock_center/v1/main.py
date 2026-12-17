"""Run the stock V4 station from the authored one-vacancy scene."""

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist()))


def passive(args, world, api, colliders, capacity):
    """Reproduce the original M2 warm-up on the authored scene."""
    import station
    import torch
    from m2_startup import observe
    from pxr import UsdPhysics

    paths = {key: path for key, _, path in station.addresses() if key != args.destination}
    with (args.output / "startup.jsonl").open("x", buffering=1) as stream:
        history = observe(world, paths, capacity, stream)
    gaps = np.array([x["foot_um"] for x in history])
    loads = history[-1]["floor_N"]
    scene = UsdPhysics.Scene(world.stage.GetPrimAtPath("/World/Physics"))
    report = {
        "scene": str(args.scene),
        "order": [args.source, args.destination],
        "inventory": paths,
        "physics_dt": world.get_physics_dt(),
        "rendering_dt": world.get_rendering_dt(),
        "device": world.device,
        "gpu": torch.cuda.get_device_name(),
        "gravity_m_s2": scene.GetGravityMagnitudeAttr().Get(),
        "solver": api.GetSolverTypeAttr().Get(),
        "gpu_dynamics": api.GetEnableGPUDynamicsAttr().Get(),
        "broadphase": api.GetBroadphaseTypeAttr().Get(),
        "partitions": api.GetGpuMaxNumPartitionsAttr().Get(),
        "minimum_iterations": api.GetMinPositionIterationCountAttr().Get(),
        "physics_hz": api.GetTimeStepsPerSecondAttr().Get(),
        "buffers": capacity.buffers,
        "colliders": colliders,
        "last_step": len(history),
        "minimum_gap_um": gaps.min(),
        "crossing": [key for key, val in zip(paths, gaps.min(0)) if val < 0],
        "final_supported": sum(f > 0 for f in loads),
        "wall_s": time.monotonic() - BEGIN,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("I0", len(history), gaps.min(), report["final_supported"], capacity.buffers)
    if gaps.min() < 0 or report["final_supported"] != len(paths):
        raise RuntimeError("Failed passive floor check")
    if args.rgb:
        from cameras import capture

        return capture(world, args.output)


def jaw_check(args, rig):
    """Close only even lanes. All lanes must be open at the end."""
    from m2_jaw import smooth_fraction
    from rig import SUBSTEPS
    from trajectory import OPEN

    frames = [rig.snapshot()]
    for start, end in [(OPEN, rig.plan.close), (rig.plan.close, OPEN)]:
        for i in range(1, 31):
            f = smooth_fraction(min(i / 15, 1))
            width = np.full(rig.n, start + (end - start) * f)
            width[1::2] = OPEN
            rig.drive(rig.plan.survey, width)
            for _ in range(SUBSTEPS):
                rig.advance()
                frames.append(rig.snapshot())
        print("JAW", end, rig.q[:, 0, 7:], rig.clock)
        if end == rig.plan.close:
            actual = rig.q[:, 0, 7] - rig.q[:, 0, 8]
            if (actual[::2] >= OPEN).any() or (actual[1::2] <= actual[0]).any():
                raise RuntimeError("Opposed jaw motion or lane isolation failed")
            closed = rig.q[::2, 0, 7:].copy()
            initial = frames[0]["q"][::2, 0, 7:]
            if not ((initial - closed) * [1, -1] > 0).all():
                raise RuntimeError("Incorrect slider direction during closure")
        elif not ((rig.q[::2, 0, 7:] - closed) * [1, -1] > 0).all():
            raise RuntimeError("Incorrect slider direction during opening")
    write(args.output / "jaw.json", frames)


def motion(args, rig, reference):
    from transfer import Transfer

    recorder = None
    if args.video:
        from cameras_live import Recorder

        recorder = Recorder(rig, args.output)
    try:
        Transfer(rig, args, reference, recorder).run()
    finally:
        if recorder:
            recorder.finish()
    return recorder


def run(args):
    import station
    import torch
    from m2_physics import PHYSICS_HZ
    from m2_sort import prepare_sort_world
    from pxr import Usd

    station.order(args.source, args.destination)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print("VERSION", sys.version, torch.__version__, torch.version.cuda, flush=True)
    opts = SimpleNamespace(backend="gpu-pgs", cases=None)
    args.max_velocity_iterations = None
    if args.envs > 1:
        from replicas import prepare_parallel

        world, api, colliders, capacity, lanes = prepare_parallel(args)
    else:
        world, api, colliders, capacity, lanes = prepare_sort_world(args, opts)
    stage = world.stage
    world.set_simulation_dt(1 / PHYSICS_HZ, 1 / 30)
    import carb.settings

    carb.settings.get_settings().set_int("/app/runLoops/main/rateLimitFrequency", 30)
    if args.survey or args.until != "passive":
        from trajectory import Plan

        reference = Usd.Stage.Open(str(args.scene.resolve()))
        plan = Plan(
            reference,
            args.source,
            args.destination,
            args.start,
        )
        plan.initialize(stage, lanes[0][0])
        write(args.output / "ik.json", plan.report())
        print("SURVEY", plan.survey, "GRASP", plan.grasp)
    if args.dense:
        api.CreateGpuMaxNumPartitionsAttr().Set(32)
        api.CreateMinPositionIterationCountAttr().Set(args.iterations)
    if args.until == "passive":
        return passive(args, world, api, colliders, capacity)

    from rig import Rig
    from transfer import memory

    rig = Rig(world, lanes, plan, reference, capacity)
    rig.reset()

    rig.config.update(
        backend="PhysX GPU",
        solver=api.GetSolverTypeAttr().Get(),
        gpu_dynamics=api.GetEnableGPUDynamicsAttr().Get(),
        broadphase=api.GetBroadphaseTypeAttr().Get(),
        partitions=api.GetGpuMaxNumPartitionsAttr().Get(),
        min_position_iterations=api.GetMinPositionIterationCountAttr().Get(),
        colliders=colliders,
        physics_hz=api.GetTimeStepsPerSecondAttr().Get(),
        device=world.device,
        gpu=torch.cuda.get_device_name(),
        memory_after_reset=memory(),
        scene=str(args.scene),
        seed=args.seed,
    )
    write(args.output / "runtime.json", rig.config)
    try:
        rig.settle(hold_initial=args.start == "grasp")
    finally:
        with (args.output / "startup.jsonl").open("x") as log:
            for row in rig.startup:
                print(
                    json.dumps(row, allow_nan=False, default=lambda x: x.tolist()),
                    file=log,
                )
    write(args.output / "runtime.json", rig.config)
    if args.until not in {"jaw", "startup"}:
        return motion(args, rig, reference)
    if args.until == "jaw":
        jaw_check(args, rig)
    write(
        args.output / "clock.json",
        {"clock": rig.clock, "buffers": capacity.buffers, "memory_end": memory()},
    )
    if args.rgb:
        from cameras import capture

        return capture(world, args.output)
    return


if __name__ == "__main__":
    BEGIN = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=Path("isaac_stock_center/station.usdc"))
    parser.add_argument("--tips", choices=["stock"], required=True)
    parser.add_argument("--source", default="A/F5")
    parser.add_argument("--destination", default="B/F6")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dense",
        action="store_true",
        help="Use the full-density GPU solver calibration (32 partitions)",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=255,
        help="Dense solver position minimum for convergence studies",
    )
    parser.add_argument("--survey", action="store_true")
    parser.add_argument(
        "--until",
        choices=[
            "passive",
            "startup",
            "jaw",
            "survey",
            "approach",
            "descent",
            "contact",
            "clamp",
            "close",
            "liftoff",
            "pickup",
            "carry",
            "seat",
            "place",
        ],
        default="passive",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--start", choices=["survey", "pregrasp", "grasp"], default="survey")
    parser.add_argument(
        "--slider-n",
        type=float,
        default=0.125,
        help="Per-slider effort ceiling during squeeze and carry in N",
    )
    parser.add_argument(
        "--control",
        choices=["normal", "centered", "no-close"],
        default="centered",
        help="Fixed slider ceilings, encoder-based centering, or open-jaw control",
    )
    parser.add_argument("--rgb", action="store_true")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--experience", required=True)
    args = parser.parse_args()
    if args.envs < 1 or (args.envs > 1 and (args.rgb or args.video or args.until == "passive")):
        parser.error("Use a positive lane count. RTX review and original passive replay require one station.")
    if not 1 <= args.iterations <= 255 or (args.iterations != 255 and not args.dense):
        parser.error("Position iterations must be in [1, 255] and require --dense.")
    if args.rgb and args.until not in {"passive", "jaw", "startup"}:
        parser.error("Use --rgb for startup stills and --video for motion.")
    if args.video and args.until in {"passive", "jaw", "startup"}:
        parser.error("Use --until survey or later with --video.")
    if args.start != "survey" and args.until not in {
        "descent",
        "contact",
        "clamp",
        "close",
        "liftoff",
    }:
        parser.error("Short starts are reserved for descent and grip diagnostics.")
    if args.start == "grasp" and args.until == "descent":
        parser.error("A descent test requires a survey or pregrasp start.")
    if args.start == "grasp" and args.control == "no-close":
        parser.error("The negative control requires fully open fingers at startup.")
    args.output.mkdir(parents=True)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "active_gpu": 0,
            "physics_gpu": 0,
            "limit_cpu_threads": 8,
            "disable_viewport_updates": True,
            "extra_args": [
                "--/renderer/multiGpu/enabled=false",
                "--/UJITSO/geometry=false",
                "--/app/file/ignoreUnsavedOnExit=true",
                "--/app/extensions/registryEnabled=false",
                "--/rtx/post/aa/op=1",
                "--/rtx/translucency/enabled=true",
                "--/rtx/reflections/enabled=true",
                *(
                    [
                        "--/app/hydraEngine/waitIdle=true",
                        "--/app/updateOrder/checkForHydraRenderComplete=1000",
                    ]
                    if (args.rgb or args.video)
                    else [
                        "--/rtx/materialDb/syncLoads=false",
                        "--/rtx/hydra/materialSyncLoads=false",
                    ]
                ),
            ],
        },
        experience=args.experience,
    )
    from simulation import close_app

    try:
        products = run(args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        close_app(app, int(sys.exc_info()[0] is not None))
