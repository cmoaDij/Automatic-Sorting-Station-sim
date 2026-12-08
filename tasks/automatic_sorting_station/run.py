"""Transfer one vial from the red rack to the yellow rack in Isaac Sim 5.1."""

import hashlib
import sys
import traceback
from pathlib import Path

# The station's standalone scripts import one another from this directory.
if __package__ and str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from simulation import close_app
from simulation.config import (
    ARM_RAMP_TIME_S,
    ARM_SPEED_SCALE,
    BASE_SCENE,
    DUAL_SCENE_REVISIONS,
    JOINT_SPEED_LIMIT_RAD_S,
    PAD_EFFORT_N,
    PICK_GAP_M,
    PLACE_GAP_M,
    PROJECT,
    QR_DECODER,
    RACK_LID_OPENING_DEG,
    SCAN_BAND_Z_M,
    SCAN_STEP_DEG,
    SCENE,
    STATION_SESSIONS,
    TRAVEL_SPEED_SCALE,
    WRIST_MOUNT_AXIAL_OFFSET_M,
    State,
    ramped_path_times,
    scene_evidence_path,
)
from simulation.options import arguments, prepare_args, workflow_name
from simulation.versions import environment_id, scene_binding
from simulation.results import create_run_directory, write_run_results

# Existing station scripts and saved workflows also import these names from run.
__all__ = [
    "ARM_RAMP_TIME_S", "ARM_SPEED_SCALE", "BASE_SCENE", "DUAL_SCENE_REVISIONS", "JOINT_SPEED_LIMIT_RAD_S",
    "PAD_EFFORT_N", "PICK_GAP_M", "PLACE_GAP_M", "PROJECT", "QR_DECODER", "RACK_LID_OPENING_DEG", "SCAN_BAND_Z_M",
    "SCAN_STEP_DEG", "SCENE", "STATION_SESSIONS", "TRAVEL_SPEED_SCALE", "WRIST_MOUNT_AXIAL_OFFSET_M",
    "State", "arguments", "main", "ramped_path_times", "run_simulation", "scene_evidence_path",
]


def run_simulation(args, output, report):
    # SimulationApp must start Kit before importing PhysX, USD or Replicator.
    from simulation.session import run_simulation as simulate

    simulate(args, output, report)


def main():
    args = prepare_args(arguments())
    workflow = workflow_name(args)
    output = create_run_directory(args, workflow)
    print(f"Run directory: {output}", flush=True)
    report = {"station_environment": environment_id(args), "scene": str(args.scene), "backend": "Isaac Sim 5.1, PhysX CPU and RTX",
              "source_slot": f"Rack_A/{args.source}", "destination_slot": f"Rack_B/{args.destination}", "ok": False}
    app = None
    status = 1
    try:
        if args.station_version:
            report["scene_binding"] = scene_binding(args)
        report["source_sha256"] = hashlib.sha256(args.scene.read_bytes()).hexdigest()
        if args.scene in DUAL_SCENE_REVISIONS:
            report["base_scene"] = {"path": str(BASE_SCENE), "sha256": hashlib.sha256(BASE_SCENE.read_bytes()).hexdigest()}
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": not args.gui, "multi_gpu": False, "active_gpu": args.gpu,
                             "physics_gpu": args.gpu, "renderer": "RaytracedLighting",
                             "disable_viewport_updates": args.video and not args.gui})
        run_simulation(args, output, report)
        status = 0
    except Exception as error:
        report["error"] = str(error)
        traceback.print_exc()
    finally:
        try:
            title = workflow.replace("-", " ").capitalize()
            if args.phyagentos:
                title += " (PhyAgentOS)"
            write_run_results(output, report, title, vial_route=not args.green_box_transfer)
        except BaseException:
            status = 1
            raise
        finally:
            close_app(app, status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
