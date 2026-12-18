"""I3 stock-gripper transfers in individually stocked GPU stations."""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda x: x.tolist()))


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
    if args.pick_actor:
        from policy_transfer import PolicyTransfer as Transfer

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
    import orders
    import torch
    import m2_physics
    # Only the two observed boxes and their lids are present.
    m2_physics.BOXES = ('Box_A','Box_ALid','Box_B','Box_BLid')
    from m2_physics import PHYSICS_HZ
    from m2_sort import prepare_sort_world
    from pxr import Usd

    if args.orders:
        pairs = orders.load(args.orders)
    else:
        orders.validate(args.source, args.destination)
        pairs = [(args.source, args.destination)]
    args.envs = len(pairs)
    if args.envs > 1 and (args.video or args.start != "survey"):
        raise ValueError("Use one station for RTX recording or a diagnostic short start")
    orders.save(args.output / "orders.csv", pairs)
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
    from trajectory import Plan

    reference = Usd.Stage.Open(str(args.scene.resolve()))
    plan = Plan(reference, pairs, args.start)
    plan.initialize(stage, lanes[0][0])
    write(args.output / "ik.json", plan.report())
    print("SURVEY", plan.survey, "FIRST GRASP", plan.grasp[0])
    api.CreateGpuMaxNumPartitionsAttr().Set(32)
    api.CreateMinPositionIterationCountAttr().Set(192)

    from rig import Rig
    from transfer import memory

    rig = Rig(world, lanes, plan, reference, capacity)
    try:
        rig.reset()
        rig.settle(hold_initial=args.start == "grasp")
    finally:
        with (args.output / "startup.jsonl").open("x") as log:
            for row in rig.startup:
                print(json.dumps(row, allow_nan=False, default=lambda x: x.tolist()), file=log)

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
        gpu_index=int(os.environ["CUDA_VISIBLE_DEVICES"]),
        env_id_bits=(
            stage.GetPrimAtPath("/World/Physics").GetAttribute("physxScene:envIdInBoundsBitCount").Get()
            if args.envs > 1
            else None
        ),
        gpu_uuid=str(torch.cuda.get_device_properties(0).uuid),
        memory_after_reset=memory(),
        scene=str(args.scene),
        seed=args.seed,
    )
    if not (
        rig.config["physics_hz"] == 480
        and rig.config["gpu_dynamics"]
        and rig.config["solver"] == "PGS"
        and rig.config["broadphase"] == "GPU"
        and rig.config["partitions"] == 32
        and rig.config["min_position_iterations"] == 192
    ):
        raise RuntimeError("Live physics settings differ from the I2 profile")
    write(args.output / "runtime.json", rig.config)
    if args.until not in {"jaw", "startup"}:
        return motion(args, rig, reference)
    if args.until == "jaw":
        jaw_check(args, rig)
    write(
        args.output / "clock.json",
        {"clock": rig.clock, "buffers": capacity.buffers, "memory_end": memory()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--tips", choices=["stock"], required=True)
    parser.add_argument("--source")
    parser.add_argument("--destination")
    parser.add_argument("--orders", type=Path, help="CSV of distinct source,destination pairs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--until",
        choices=[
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
        required=True,
    )
    parser.add_argument("--seed", type=int, default=0)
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
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--experience", required=True)
    parser.add_argument("--pick-actor",type=Path)
    parser.add_argument("--place-actor",type=Path)
    parser.add_argument("--clicks",nargs=4,type=float)
    parser.add_argument("--seat-bias-mm",type=float,default=0.)
    args = parser.parse_args()
    if bool(args.pick_actor)!=bool(args.place_actor):
        parser.error("Both trained actors are required")
    if args.pick_actor and (not args.video or args.until not in {"survey","pickup","carry","seat","place"}):
        parser.error("PPO requires RTX and a supported stop stage")
    if args.orders:
        if args.source or args.destination:
            parser.error("Use only --orders for a batch.")
    elif not args.source or not args.destination:
        parser.error("Give both --source and --destination or an --orders CSV.")
    if args.video and args.until in {"jaw", "startup"}:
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
            "active_gpu": int(os.environ["CUDA_VISIBLE_DEVICES"]),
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
                    if args.video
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
