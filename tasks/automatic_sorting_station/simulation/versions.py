"""Named scene layouts and experiment namespaces for the sorting station."""

import hashlib
import math
from pathlib import Path

from .config import PROJECT, SCENE

BUNDLE = PROJECT / "RealScene/20261205完善/TubesSortingSim-scenes-2026-12-05"
DERIVATIVE = PROJECT / "real2sim/configs/automatic_sorting_station/versions/v2"
LEGACY_LEARNING_SCENE = (PROJECT / "outputs/automatic_sorting_station/bench_v2_development"
                         / "white_table_vial_station/automatic_sorting_station.usda")
OUTPUTS = PROJECT / "outputs/automatic_sorting_station/versions"
SCANNED = DERIVATIVE / "scan12_1_body12"
PREVIOUS_SCAN = DERIVATIVE / "scan12_1"
SIDE_LAMP = DERIVATIVE / "side_lamp"
CAP_LIGHTING = DERIVATIVE / "cap_lighting"
EIGHT_LOBE_SOCKET = DERIVATIVE / "eight_lobe_socket"
ARCHIVED_SCANS = (PREVIOUS_SCAN, SCANNED)
ARCHIVED_V2 = (*ARCHIVED_SCANS, SIDE_LAMP, CAP_LIGHTING)
BASELINE = BUNDLE / "assets/baseline/dual_piper_revision_04/automatic_sorting_station.usda"
SCENES = {
    "v1": {"baseline": SCENE if SCENE.is_file() else BASELINE},
    "v2": {name: EIGHT_LOBE_SOCKET / name / "automatic_sorting_station.usda"
           for name in ("open", "placement", "transport", "transport-fill")},
}


def scene_options(parser):
    parser.add_argument("--station-version", choices=tuple(SCENES))
    parser.add_argument("--light-scale", type=float, default=1., metavar="GAIN",
                        help="Overall V2 lighting gain relative to the selected scene (1.0).")
    parser.add_argument("--side-light-scale", type=float, default=1., metavar="GAIN",
                        help="Independent gain for the articulated V2 side lamp. Set to zero to switch it off.")
    parser.add_argument("--layout", help="Named layout within the station version.")
    parser.add_argument("--scene", type=Path, help="Explicit USD for historical or custom runs.")


def resolve_scene(args, legacy_default):
    """Keep historical defaults, and bind known V2 paths even when passed directly."""
    if args.layout and not args.station_version:
        raise ValueError("--layout requires --station-version")
    if args.station_version:
        layouts = SCENES[args.station_version]
        args.layout = args.layout or next(iter(layouts))
        if args.layout not in layouts:
            raise ValueError(f"{args.station_version} layouts: {', '.join(layouts)}")
        selected = layouts[args.layout]
        requested = (args.scene or selected).expanduser().resolve()
        allowed = [selected.resolve()]
        if args.station_version == "v2":
            allowed.extend(root / args.layout / selected.name for root in ARCHIVED_V2)
        if requested not in allowed:
            raise ValueError("--scene disagrees with the selected station version and layout")
        args.scene = requested
    args.scene = (args.scene or legacy_default).expanduser().resolve(strict=True)
    if not args.station_version:
        for layout, path in SCENES["v2"].items():
            if args.scene == path or any(args.scene == root/layout/path.name for root in ARCHIVED_V2):
                args.station_version, args.layout = "v2", layout
                break
    gain = getattr(args, "light_scale", 1.)
    if not math.isfinite(gain) or gain < 0 or (gain != 1. and args.station_version != "v2"):
        raise ValueError("--light-scale requires V2 and a finite nonnegative gain.")
    side = getattr(args, "side_light_scale", 1.)
    side_lamp_revisions = (SIDE_LAMP, CAP_LIGHTING, EIGHT_LOBE_SOCKET)
    if not math.isfinite(side) or side < 0 or (side != 1. and args.scene.parent.parent not in side_lamp_revisions):
        raise ValueError("--side-light-scale requires the V2 side lamp and a finite nonnegative gain.")
    if args.layout in ("transport", "transport-fill"):
        raise ValueError("Red-box transport has an empty source rack. Select open or placement for a vial workflow.")


def environment_id(args):
    return f"{args.station_version}/{args.layout}" if args.station_version else "legacy-v1"


def artifact_path(path, environment, *, allow_name=False):
    """Reject paths that would cross an environment boundary, including symlinks."""
    if environment == "legacy-v1":
        resolved = path.expanduser().resolve()
        if resolved.is_relative_to(OUTPUTS.resolve()):
            raise ValueError(f"A versioned artifact requires its station version and layout: {resolved}")
        return resolved
    root = OUTPUTS.resolve() / environment
    if allow_name and len(path.parts) == 1:
        path = root / "campaigns" / path
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(root) or root == resolved:
        raise ValueError(f"Use a path under {root} for {environment}: {resolved}")
    return resolved


def check_receipt(record, environment, binding=None):
    previous = record.get("station_environment", "legacy-v1")
    if previous != environment:
        raise ValueError(f"Station environment mismatch: {previous} vs {environment}")
    if binding and record.get("scene_binding") != binding:
        raise ValueError(f"Recorded scene assets differ from the selected environment: {environment}")


def version_flags(args):
    if not args.station_version:
        return []
    flags = ["--station-version", args.station_version, "--layout", args.layout]
    if args.scene.parent.parent in ARCHIVED_V2:
        flags.extend(["--scene", str(args.scene)])
    if getattr(args, "light_scale", 1.) != 1.:
        flags.extend(["--light-scale", str(args.light_scale)])
    if getattr(args, "side_light_scale", 1.) != 1.:
        flags.extend(["--side-light-scale", str(args.side_light_scale)])
    return flags


def scene_binding(args):
    """Pin the complete local USD composition of a named vial layout, including its calibration."""
    if not args.station_version:
        return {}
    base = args.scene.parent.parent if args.station_version == "v1" else BUNDLE / "assets/baseline"
    layers = [base / "cad_revision_06/automatic_sorting_station.usdz",
              base / "dual_piper_revision_03/automatic_sorting_station.usda",
              base / "dual_piper_revision_04/automatic_sorting_station.usda"]
    if args.station_version == "v2":
        for name in ("rack_height_revision", "rack_height_revision_cad"):
            layers.append(BUNDLE / "assets" / name / "automatic_sorting_station.usda")
        layers.append(BUNDLE / "assets/rack_height_revision_cad/divider_10x10.usdc")
        scan = args.scene.parent.parent
        if scan == EIGHT_LOBE_SOCKET:
            layers.extend([scan / "socket.usdc", CAP_LIGHTING / args.layout / args.scene.name])
            scan = CAP_LIGHTING
        if scan == CAP_LIGHTING:
            layers.extend([scan / "lighting.usda", scan / "vial_appearance.usda",
                           SIDE_LAMP / args.layout / args.scene.name])
            scan = SIDE_LAMP
        if scan == SIDE_LAMP:
            layers.extend([SIDE_LAMP/"bench_lighting.usda", SIDE_LAMP/"side_table.usda",
                           SCANNED/args.layout/args.scene.name])
            scan = SCANNED
        layers.extend([scan / "vial.usdc", scan / "episode2_lighting.usda", scan / "insert_diffusion.png"])
        if args.layout == "placement":
            layers.append(BUNDLE / "01-vial-placement/automatic_sorting_station.usda")
        if args.layout == "open":
            layers.append(DERIVATIVE / "open/automatic_sorting_station.usda")
            layers.extend([DERIVATIVE / "fixture.usdc", BUNDLE / "02-v31-open/automatic_sorting_station_open.usda",
                           BUNDLE / "assets/v31/divider_10x10.usdc"])
    layers.extend([args.scene, args.scene.with_name("v4_scene_evidence.json")])
    return {str(p.relative_to(PROJECT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in dict.fromkeys(layers)}
