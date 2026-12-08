"""Command-line options and workflow selection for a station run."""

import argparse
import math
import os
from pathlib import Path

from .config import BOX_REPLACEMENT_PLAN, PROJECT, SCENE
from .versions import OUTPUTS, artifact_path, environment_id, resolve_scene, scene_options


def arguments(argv=None):
    parser = argparse.ArgumentParser(description="Transfer one vial from the red rack to the yellow rack in Isaac Sim 5.1.")
    scene_options(parser)
    parser.add_argument("--source", help="Occupied slot of the left red rack (J6, or F1 in the V4 sequence).")
    parser.add_argument("--destination", help="Empty slot of the right yellow rack (F6, or H2 in the V4 sequence).")
    parser.add_argument("--output", type=Path, help="New directory for the run report, trace, and camera evidence.")
    parser.add_argument("--gpu", type=int, default=0, help="RTX render device index.")
    parser.add_argument("--gui", action="store_true", help="Show the live Isaac Sim viewport.")
    parser.add_argument("--scan", action="store_true",
                        help="Inspect the slots, scan the held vial, and write the updated simulation inventory.")
    parser.add_argument("--video", action="store_true", help="Record the complete run, wrist view and scanner image.")
    parser.add_argument("--real-sequence", action="store_true",
                        help="Use the measured V4 two-observation order, flange heights and image references.")
    parser.add_argument("--v4-skills", action="store_true",
                        help="Run V4 vial pickup and independent placement through the station skill controller.")
    parser.add_argument("--phyagentos", action="store_true",
                        help="Run V4 skills with PhyAgentOS task verification, replanning and scoped experience.")
    parser.add_argument("--agent-memory", type=Path,
                        default=None,
                        help="Development experience workspace for --phyagentos.")
    parser.add_argument("--agent-model", help="Model served by the Responses endpoint for --phyagentos.")
    parser.add_argument("--agent-reflection-model", help="Optional text model for post-task PhyAgentOS review.")
    parser.add_argument("--lid-commissioning", action="store_true",
                        help="Continue the V4 skill run through D435-verified closure on a tagged replacement scene.")
    parser.add_argument("--box-replacement", type=Path, nargs="?",
                        const=BOX_REPLACEMENT_PLAN,
                        help="Run the six station skills with a calibrated native two-arm box plan.")
    parser.add_argument("--green-box-transfer", action="store_true",
                        help="Verify a green-box transfer from the tabletop with the dock already vacant.")
    parser.add_argument("--open-after-green-transfer", action="store_true",
                        help="Open the green lid after the released box passes the seating press and RGB-D checks.")
    parser.add_argument("--green-placement", choices=("staged", "direct"),
                        help="Use the scanner-side supported rail route or the original direct carry.")
    parser.add_argument("--green-placement-plan", type=Path,
                        help="Calibrated underside contacts, rail approach, supported handoff and slot guide.")
    parser.add_argument("--grip-residual", type=Path,
                        help="Apply a validated grip-force residual during loaded-box carry.")
    parser.add_argument("--side-d455", action="store_true", help="Render a fixed station-side D455 RGB-D view.")
    parser.add_argument("--vision-torque-residual", type=Path,
                        help="Apply a small vision-and-joint-torque squeeze residual during box transport.")
    parser.add_argument("--record-vision-torque", action="store_true",
                        help="Record synchronized three-camera observations and both arms' joint torques.")
    parser.add_argument("--vision-torque-explore-seed", type=int,
                        help="Collect reproducible bounded residual actions during the green-box transfer.")
    parser.add_argument("--vision-torque-ppo-seed", type=int,
                        help="Sample actions from the supplied PPO residual checkpoint and record their log probabilities.")
    parser.add_argument("--vision-torque-dqn-seed", type=int, help="Seed native epsilon-greedy Double DQN collection.")
    parser.add_argument("--vision-torque-dqn-epsilon", type=float, help="DQN exploration probability during simulation.")
    parser.add_argument("--instruction",
                        help="Operator instruction for the Responses API skill selector.")
    parser.add_argument("--offline-selector", action="store_true",
                        help="Exercise the local skill controller without making Responses API requests.")
    parser.add_argument("--chatgpt-plan", type=Path, nargs="?",
                        const=Path.home() / ".config/automatic-sorting-station",
                        help="Use a Sign in with ChatGPT registration in the supplied credential directory.")
    parser.add_argument("--insertion-obstruction", action="store_true",
                        help="Add a removable physical stop below the slot for a V4 simulation recovery trial.")
    parser.add_argument("--empty-fixture-slot", action="store_true",
                        help="Prepare a vacant destination in the simulation session before visual inspection.")
    parser.add_argument("--placement-parallax-px", type=float, nargs=2, default=(0.0, 0.0),
                        metavar=("DU", "DV"), help="Register the simulated placement frame to the V4 teaching pixels.")
    parser.add_argument("--initial-xy-error-mm", type=float, nargs=2, default=(0., 0.),
                        metavar=("DX", "DY"), help="Inject a coarse world XY error to validate RGB correction.")
    parser.add_argument("--initial-vial-yaw-deg", type=float, default=0., metavar="DEGREES",
                        help="Rotate the selected vial at simulation reset to test an initially hidden QR code.")
    parser.add_argument("--qr-label-yaw-deg", type=float, default=0., metavar="DEGREES",
                        help="Set the azimuth of the selected vial's printed label for a scanner test.")
    parser.add_argument("--scanner-down-tilt-deg", type=float, default=0., metavar="DEGREES",
                        help="Pitch the scanner pose toward base vertical during V4 calibration.")
    return parser.parse_args(argv)


def prepare_args(args):
    if args.agent_model and (not args.phyagentos or args.offline_selector or args.chatgpt_plan):
        raise ValueError("--agent-model requires --phyagentos and an API-key Responses endpoint.")
    if args.agent_reflection_model and (not args.phyagentos or args.offline_selector or args.chatgpt_plan):
        raise ValueError("--agent-reflection-model requires --phyagentos and an API-key Responses endpoint.")
    if args.phyagentos:
        from station_agent.client import interpreter
        interpreter()
        args.v4_skills = True
    if args.open_after_green_transfer and not args.green_box_transfer:
        raise ValueError("--open-after-green-transfer requires --green-box-transfer.")
    if args.green_box_transfer:
        args.v4_skills = True
        args.box_replacement = args.box_replacement or BOX_REPLACEMENT_PLAN
    if args.green_placement and not args.box_replacement:
        raise ValueError("--green-placement requires a box replacement or green-box transfer.")
    if args.green_placement_plan:
        if not args.box_replacement or args.green_placement == "direct":
            raise ValueError("A rail placement plan requires staged green-box replacement.")
        args.green_placement = "staged"
        args.green_placement_plan = args.green_placement_plan.expanduser().resolve(strict=True)
    if args.green_placement == "staged" and args.grip_residual:
        raise ValueError("The staged green placement uses the RGB-D and joint-effort path.")
    if args.v4_skills and args.scan:
        raise ValueError("Select either independent V4 skills or the scanner transaction.")
    if (args.offline_selector or args.chatgpt_plan) and not args.v4_skills:
        raise ValueError("Responses selector options require --v4-skills.")
    if args.offline_selector and args.chatgpt_plan:
        raise ValueError("Select one authorization or test mode.")
    if args.insertion_obstruction and not args.v4_skills:
        raise ValueError("The insertion test fixture requires V4 skills (--v4-skills or --phyagentos).")
    if (args.lid_commissioning or args.box_replacement) and not args.v4_skills:
        raise ValueError("Box skills require --v4-skills.")
    if args.lid_commissioning and args.box_replacement:
        raise ValueError("Select either lid commissioning or the full box replacement.")
    if args.grip_residual:
        if not args.box_replacement:
            raise ValueError("A grip residual requires the full box replacement.")
        if args.green_box_transfer:
            raise ValueError("The isolated green-box transfer uses camera, encoder and joint effort feedback.")
        args.grip_residual = args.grip_residual.expanduser().resolve(strict=True)
    if args.vision_torque_explore_seed is not None and (args.vision_torque_residual or args.grip_residual
                                                        or not args.box_replacement):
        raise ValueError("Residual exploration requires a replacement run without a checkpoint or force residual.")
    if args.vision_torque_ppo_seed is not None and (args.vision_torque_ppo_seed < 0 or not args.vision_torque_residual):
        raise ValueError("Supply a PPO residual checkpoint and a nonnegative rollout seed.")
    dqn_sampling = args.vision_torque_dqn_seed is not None or args.vision_torque_dqn_epsilon is not None
    if dqn_sampling and (not args.green_box_transfer or not args.vision_torque_residual or args.vision_torque_ppo_seed is not None
                         or args.vision_torque_dqn_seed is None or args.vision_torque_dqn_seed < 0
                         or args.vision_torque_dqn_epsilon is None or not 0. <= args.vision_torque_dqn_epsilon <= 1.):
        raise ValueError("DQN collection needs a green-box transfer, Q checkpoint, nonnegative seed and epsilon in [0, 1].")
    if args.vision_torque_residual or args.record_vision_torque:
        if not args.box_replacement or args.grip_residual:
            raise ValueError("The vision-and-torque residual requires box replacement with no force residual.")
        args.side_d455 = True
        if args.vision_torque_residual is not None:
            args.vision_torque_residual = args.vision_torque_residual.expanduser().resolve(strict=True)
    if args.box_replacement and not args.grip_residual:
        args.side_d455 = True
    if args.v4_skills and not (args.offline_selector or args.chatgpt_plan or os.environ.get("OPENAI_API_KEY")):
        raise RuntimeError("Set OPENAI_API_KEY or use an authorized --chatgpt-plan registration.")
    args.real_sequence = args.real_sequence or args.v4_skills
    if args.instruction is None:
        args.instruction = "Transfer the requested vial into the empty destination slot."
        if args.green_box_transfer:
            args.instruction = "Transfer the full green box from the white table into the vacant dock."
        elif args.box_replacement:
            args.instruction += " Close the old box, move it to the white table, and dock and open the full new box."
        elif args.lid_commissioning:
            args.instruction += " Close the old box."
    if not math.isfinite(args.initial_vial_yaw_deg) or abs(args.initial_vial_yaw_deg) > 180.:
        raise ValueError("The initial vial yaw perturbation must be within ±180 degrees.")
    resolve_scene(args, SCENE)
    environment = environment_id(args)
    if args.output:
        args.output = artifact_path(args.output, environment)
    memory_root = OUTPUTS / environment if args.station_version else PROJECT / "outputs/automatic_sorting_station"
    args.agent_memory = artifact_path(args.agent_memory or memory_root / "phyagentos/memory", environment)
    if args.station_version and (args.box_replacement or args.lid_commissioning):
        raise ValueError("This vial layout does not supply a calibrated box replacement or lid task.")
    args.source = (args.source or ("F1" if args.real_sequence else "J6")).upper()
    args.destination = (args.destination or ("H2" if args.real_sequence else "F6")).upper()
    args.scan = args.scan or (args.real_sequence and not args.v4_skills)
    return args


def workflow_name(args):
    if args.green_box_transfer:
        return "green-box-transfer"
    if args.box_replacement:
        return "box-replacement"
    if args.lid_commissioning:
        return "lid-commissioning"
    if args.v4_skills:
        return "v4-skills"
    if args.real_sequence:
        return "v4-sequence"
    if args.scan:
        return "vial-scan"
    return "vial-transfer"
