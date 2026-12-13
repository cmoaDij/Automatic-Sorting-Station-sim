"""Start a native M2 physics or camera review inside the station's Isaac Sim installation."""

import argparse
import math
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]


def execute(operation, *, tiled=False, contact=False, pgs_trials=False):
    import sys
    import traceback

    from isaacsim import SimulationApp

    p = argparse.ArgumentParser(description=operation.__doc__)
    p.add_argument("--scene", type=Path)
    p.add_argument(
        "--envs", type=int, choices=range(1, 257), default=64, metavar="1..256"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--render-scale", type=int, choices=(1, 2), default=2)
    if tiled:
        p.add_argument(
            "--fixed-optical-stock",
            action="store_true",
            help="Retain the full rendered inventory at authored poses for tiled wrist snapshots",
        )
        p.add_argument(
            "--both-slot-modes",
            action="store_true",
            help="Render each address filled for pickup and vacated for placement with dense neighbors",
        )
    if contact:
        from m2_layout import LIGHTS

        factors = p.add_mutually_exclusive_group()
        factors.add_argument("--pd-scale", type=float, default=1.0)
        factors.add_argument("--pad-friction-scale", type=float, default=1.0)
        p.add_argument(
            "--light",
            choices=tuple(LIGHTS),
            default="reference",
            help="Select the simulated side-lamp gain for this contact trial",
        )
        p.add_argument(
            "--recover-grasp",
            action="store_true",
            help="Refit the addressed cap and replan a failed grip from live wrist RGB-D",
        )
        p.add_argument(
            "--settling-extension-seconds",
            type=float,
            default=0.0,
            help="Add stationary settling time before checking the final 0.6 s",
        )
    p.add_argument("--experience", required=True)
    p.add_argument(
        "--survey-joints",
        type=Path,
        help="Nominal recovery survey JSON with measured wrist angles",
    )
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument(
        "--local-stock",
        action="store_true",
        help="Check parallel reset and arm response with the nine-vial contact-screen inventory",
    )
    p.add_argument(
        "--occluded-start",
        action="store_true",
        help="Exercise a naturally occluded close view",
    )
    p.add_argument(
        "--overview-catalog", type=Path, help="Measured wide views for this layout"
    )
    p.add_argument("--recovery-only", action="store_true")
    p.add_argument(
        "--lift-only",
        action="store_true",
        help="Stop a local CCD pickup at its measured lift apex",
    )
    p.add_argument(
        "--arm-gravity-control",
        action="store_true",
        help="Diagnostic control that also compensates gravity on the six calibrated arm axes",
    )
    p.add_argument(
        "--bias-xy-mm",
        nargs=2,
        type=float,
        default=(0.0, 0.0),
        help="Requested rack-plane perturbation for close-view replay",
    )
    p.add_argument("--grip-routes", type=Path)
    p.add_argument("--grip-candidates", type=Path, help="Evaluate additional per-address routes in the GPU sweep")
    p.add_argument("--gpu-pgs", action="store_true", help="Use the registered M2 GPU PGS profile in the batched sweep")
    if pgs_trials:
        p.add_argument("--max-velocity-iterations", type=int, choices=range(1, 256), metavar="1..255",
                       help="Override the PhysX GPU PGS scene's velocity iteration cap for this run")
    p.add_argument("--empty-grip", action="store_true", help="Park the test vial away from the jaw for the unloaded GPU control")
    p.add_argument("--slot-list", type=Path, help="Limit the batched sweep to a list of rack/slot addresses")
    p.add_argument("--authored-neighbors", action="store_true",
                   help="Only populate neighbors occupied in the registered fixture")
    p.add_argument(
        "--adaptive-insertion",
        action="store_true",
        help="Plan the return from a live wrist image and encoders",
    )
    p.add_argument(
        "--warm-start-only",
        action="store_true",
        help="Only re-solve the archived pickup candidates and local variants",
    )
    p.add_argument("--paired-factor", choices=("baseline", "varied"))
    p.add_argument(
        "--development", type=Path, default=PROJECT / "real2sim/sessions/m2_development"
    )
    p.add_argument(
        "--jaw-diagnostic",
        action="store_true",
        help="Compare open-space and engagement contacts",
    )
    p.add_argument(
        "--isolated-target",
        action="store_true",
        help="Lift diagnostic with the surrounding tubes removed from the rack",
    )
    p.add_argument(
        "--hold-seconds",
        type=float,
        default=0.5,
        help="Time to hold the lifted tube before returning",
    )
    p.add_argument(
        "--stop-on-missed-pickup",
        action="store_true",
        help="Record the unsuccessful pickup and skip the empty-handed return",
    )
    p.add_argument("--contact-rack", choices=("A", "B"))
    p.add_argument(
        "--release-x-um",
        type=int,
        default=0,
        help="Station X offset of the released tube in micrometres",
    )
    p.add_argument(
        "--contact-slot",
        choices=[r + str(c) for r in "ABCDEFGHJK" for c in range(1, 11)],
    )
    args = p.parse_args()
    if args.hold_seconds <= 0 or not math.isfinite(args.hold_seconds):
        p.error("--hold-seconds must be finite and positive")
    if contact:
        extension = args.settling_extension_seconds
        if extension < 0 or not math.isfinite(extension):
            p.error("--settling-extension-seconds must be finite and non-negative")
        for factor in (args.pd_scale, args.pad_friction_scale):
            if factor <= 0 or not math.isfinite(factor):
                p.error("RAPP multipliers must be finite and positive")
        if (args.pd_scale != 1.0 or args.pad_friction_scale != 1.0) and not args.grip_routes:
            p.error("Controller and pad perturbations require a grip route")
    if args.scene is None:
        from m2_layout import CURRENT_SCENE

        args.scene = CURRENT_SCENE
    args.output.mkdir(parents=True, exist_ok=False)
    render = "rendering" in Path(args.experience).stem
    asynchronous_materials = [
        "--/rtx/materialDb/syncLoads=false",
        "--/rtx/hydra/materialSyncLoads=false",
    ]
    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "limit_cpu_threads": 8,
            "disable_viewport_updates": True,
            "extra_args": [
                "--/renderer/multiGpu/enabled=false",
                "--/UJITSO/geometry=false",
                "--/rtx/translucency/enabled=true",
                "--/rtx/reflections/enabled=true",
                "--/rtx/post/aa/op=1",
                "--/app/file/ignoreUnsavedOnExit=true",
                *([] if render else asynchronous_materials),
            ],
        },
        experience=args.experience,
    )
    from simulation import close_app

    try:
        operation(args)
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        close_app(app, int(sys.exc_info()[0] is not None))
