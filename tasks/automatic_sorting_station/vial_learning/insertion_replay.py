"""Replay paired hardware insertion offsets in the native V4 simulation."""

import argparse
import csv
import hashlib
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulation import close_app
from simulation.config import SCENE
from simulation.options import arguments, prepare_args
from simulation.results import write_json

from vial_learning.insertion_pairs import load_pairs


STAGED_BOTTOM_IN_FLANGE_M = (-0.00559, 0.00050, 0.152485)


def replay(task, pair, *, clear_only=False):
    import cv2
    import numpy as np
    from motion import MotionError, PredictedContact, apply, pose
    from place_vial import (
        GripCalibration,
        InsertionCalibration,
        InsertionTrip,
        guarded_descent,
    )
    from simulation.config import State
    from simulation.session import make_v4_sequence
    from station_skills import Obstructed, StationError
    from v4_sequence import GRASP_CAD_GAP_OFFSET_M, GRASP_COMMAND_GAP_M, GRASP_EFFORT_N

    sequence = make_v4_sequence(task)
    out, scene = task.output, task.scene
    axes = sequence.world_from_base[:3, :2]
    vertical = sequence.vertical
    grip = GripCalibration(0.12, 0.004, 0.009)
    release_z = 0.188 if pair.target_slot == "H2" else 0.193
    calibration = InsertionCalibration(
        0.07,
        0.015,
        0.65,
        0.04,
        0.005,
        coincidence_window_s=0.20,
        release_height_m=release_z,
    )
    cell = pose(scene.stage, scene.dest_owner) @ scene.target_cell_in_box
    task.report.update(
        pair_id=pair.pair_id,
        group_id=pair.group_id,
        hardware_offset_m=pair.blocked_minus_clear_xyz_m,
        hardware_retry_to_clear_xy_m=pair.delta_xy_m,
        calibration=asdict(calibration),
        grip_calibration=asdict(grip),
        workflow="Staged vial with physical grasp, then finite V4 descent, retreat and release",
    )
    task.state = State.ALIGN_PLACE
    print(
        f"{pair.name}: initializing a bilateral physical grip at clearance", flush=True
    )
    # The archive's successful V4 grasps put the vial bottom at these flange
    # coordinates. Use them only to initialize a dynamic vial at clearance.
    staged_bottom = np.array(STAGED_BOTTOM_IN_FLANGE_M)

    def centered_high(bottom_in_flange):
        # Register at the native release plane. The arm base Z is slightly
        # tilted, so projecting in world Z at clearance would shift target XY.
        xy = (cell[:3, 3] - vertical @ bottom_in_flange)[:2]
        base_z = sequence.base_from_world[2]
        world_z = (release_z - base_z[3] - base_z[:2] @ xy) / base_z[2]
        return sequence.height(np.r_[xy, world_z], 0.250)

    task.set_gap(0.013)
    start_q = task.model.solve(centered_high(staged_bottom), vertical, task.q())
    task.planner.collision.require_clear(start_q, task.jaws())
    task.robot.set_joint_positions(start_q[None], joint_indices=task.arm)
    task.robot.set_joint_position_targets(start_q[None], joint_indices=task.arm)
    task.robot.set_joint_velocities(np.zeros((1, 6)), joint_indices=task.arm)
    task.robot.set_joint_velocity_targets(np.zeros((1, 6)), joint_indices=task.arm)
    task.hold(0.25, start_q)
    index = np.array([task.source_index], dtype=np.int32)
    staged_world = apply(sequence.flange(), staged_bottom)
    task.vials.disable_gravities(index)
    try:
        task.vials.set_world_poses(
            positions=staged_world[None],
            orientations=np.array([[1.0, 0.0, 0.0, 0.0]]),
            indices=index,
        )
        task.vials.set_velocities(np.zeros((1, 6)), indices=index)
        task.observe_tubes()
        sequence.insertion_mode("grasp")
        task.set_gap(GRASP_COMMAND_GAP_M - GRASP_CAD_GAP_OFFSET_M, touch=True)
        task.set_pad_effort(GRASP_EFFORT_N / 2)
    finally:
        task.vials.enable_gravities(index)
    sequence.settle(0.51)
    baseline = sequence.insertion_feedback()
    task.report["staged_grasp"] = {
        "initial_vial_bottom_in_flange_m": staged_bottom.tolist(),
        "feedback_after_restoring_gravity": asdict(baseline),
        "contacting_jaws": sorted(task.contacts.touched_jaws),
    }
    if grip.held(baseline) is not True or len(task.contacts.touched_jaws) != 2:
        raise MotionError(
            "The staged vial failed the native bilateral grip check under gravity."
        )
    sequence.insertion_mode("hold")
    task.observe_tubes()
    task.held = task.current_payload()
    ideal = centered_high(task.held[:3, 3])
    divider = scene.dest_owner + "/Dividers/"
    offset = axes @ np.asarray(pair.blocked_minus_clear_xyz_m[:2])
    task.report["centered_flange_world_m"] = ideal.tolist()
    task.report["held_flange_from_vial"] = task.held.tolist()

    def save_frame(label):
        image, flange, at = sequence.sample(6)
        if not cv2.imwrite(str(out / (label + ".png")), image):
            raise OSError(f"Could not save the wrist image {label}.")
        return {
            "simulation_s": at,
            "base_from_flange": (sequence.base_from_world @ flange).tolist(),
            "slot_center_uv": task.vision.project(cell[None, :3, 3], flange)[
                0
            ].tolist(),
        }

    class InsertionDrive:
        """Capture the live native descent and permit physical divider contact for the biased trial."""

        def __init__(self, trial, writer, allow_divider):
            self.trial = trial
            self.writer = writer
            self.allow_divider = allow_divider
            self.started = sequence.simulation_time()
            self.stop_frame = None
            self.planning_limit = None

        def __getattr__(self, name):
            return getattr(sequence, name)

        def write_feedback(self):
            q = task.q()
            flange = sequence.base_from_world @ task.model.flange(q)
            vial = task.tube_poses()[scene.source_path]
            efforts = task.robot.get_measured_joint_efforts(joint_indices=task.arm)[0]
            feedback = task.insertion_feedback()
            relative = cell[:3, :3].T @ (vial[:3, 3] - cell[:3, 3])
            self.writer.writerow(
                [
                    sequence.simulation_time() - self.started,
                    *flange[:3, 3],
                    *q,
                    *efforts,
                    feedback.jaw_force_n,
                    feedback.jaw_gap_m,
                    task.contacts.divider_contact_n,
                    *relative,
                ]
            )

        def move_l(self, point, attitude, *, speed_m_s=None, during=None):
            # Scope the planning exception to this vial against these dividers.
            # Normal robot/neighbor checks and all PhysX contacts still run.
            q, opening = task.q(), task.jaws()
            planning_error = None
            if self.allow_divider and during is not None:
                # A predicted collision deeper in the path can lie beyond
                # the divider jam. Run only the verified prefix in that case.
                start = task.model.flange(q)[:3, 3]
                count = max(1, int(np.ceil(np.linalg.norm(point - start) / 0.0007)))
                nodes = [q]
                for xyz in np.linspace(start, point, count + 1)[1:]:
                    solved = task.model.solve(xyz, attitude, nodes[-1])
                    try:
                        segment = task.planner.joint(
                            nodes[-1],
                            solved,
                            opening,
                            holding=task.held,
                            payload_fixture_prefix=divider,
                        )
                    except PredictedContact as error:
                        self.planning_limit = str(error)
                        planning_error = error
                        break
                    nodes.extend(segment[1:])
                if planning_error is not None and len(nodes) == 1:
                    raise planning_error
                route = np.array(nodes)
            else:
                route = task.planner.cartesian(
                    q,
                    point,
                    attitude,
                    opening,
                    fine=True,
                    holding=task.held,
                    payload_fixture_prefix=divider if self.allow_divider else None,
                )

            def observe():
                self.write_feedback()
                during()

            task.drive(
                route,
                percent=10,
                cartesian_limit=speed_m_s,
                servo_feedback=observe if during is not None else None,
            )
            if planning_error is not None:
                raise planning_error
            if (
                np.degrees(
                    np.arccos(
                        np.clip(
                            sequence.flange()[:3, 2] @ -sequence.world_from_base[:3, 2],
                            -1.0,
                            1.0,
                        )
                    )
                )
                > 0.45
            ):
                raise MotionError(
                    "The measured insertion attitude exceeded the V4 MoveL tilt limit."
                )

        def stop_descent(self):
            sequence.stop_descent()
            self.stop_frame = save_frame(self.trial + "_stop")

    def attempt(name, xy_offset, sample, *, biased):
        pre_z = sample["input"]["precontact"]["flange_pose_m_rad"][2]
        retry_z = (
            sample["input"]["retry_plane"]["flange_pose_m_rad"][2] if biased else pre_z
        )
        goal = ideal + xy_offset
        result = {
            "trial": name,
            "nominal_start_z_m": pre_z,
            "nominal_retry_z_m": retry_z,
            "goal_base_xyz_m": (
                sequence.base_from_world @ np.r_[sequence.height(goal, release_z), 1.0]
            )[:3].tolist(),
            "status": "error",
        }
        try:
            sequence.insertion_mode("hold")
            sequence.move_l(sequence.height(sequence.flange()[:3, 3], 0.250), vertical)
            sequence.move_l(goal, vertical)
            sequence.move_l(sequence.height(goal, pre_z), vertical)
            result["precontact"] = save_frame(name + "_precontact")
            task.state = State.INSERT
            sequence.insertion_mode("insert")
            with (out / (name + ".csv")).open("x", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(
                    [
                        "simulation_s",
                        "flange_x_m",
                        "flange_y_m",
                        "flange_z_m",
                        *(f"joint{i}_rad" for i in range(1, 7)),
                        *(f"joint{i}_effort_nm" for i in range(1, 7)),
                        "jaw_force_n",
                        "jaw_gap_m",
                        "contact_n",
                        "vial_cell_x_m",
                        "vial_cell_y_m",
                        "vial_cell_z_m",
                    ]
                )
                drive = InsertionDrive(name, writer, biased)
                drive.write_feedback()
                try:
                    result["guard"] = guarded_descent(
                        drive,
                        sequence.height(goal, release_z),
                        vertical,
                        retry_z,
                        calibration,
                        grip,
                    )
                except Obstructed as error:
                    result.update(
                        status="obstructed",
                        stop_reason=error.evidence["cause"],
                        stop=error.evidence,
                        stop_frame=drive.stop_frame,
                        retry=save_frame(name + "_retry"),
                    )
                    return result
                finally:
                    if drive.stop_frame is not None:
                        result.setdefault("stop_frame", drive.stop_frame)
                    result["first_predicted_other_collision"] = drive.planning_limit
            result["at_goal"] = save_frame(name + "_at_goal")
            if biased:
                result["status"] = "biased_descent_completed"
                sequence.insertion_mode("recover")
                drive.move_l(sequence.height(goal, pre_z), vertical)
                result["retry"] = save_frame(name + "_retry")
                return result
            sequence.insertion_mode("release")
            sequence.release_vial()
            sequence.move_l(sequence.height(goal, release_z + 0.030), vertical)
            sequence.insertion_mode("free")
            sequence.settle(0.40)
            native_placed = task.check_vial_placement()
            placed = (
                native_placed
                and task.report["outcome"]["other_vials_max_displacement_mm"] <= 0.6
            )
            result.update(
                status="seated" if placed else "seating_failed",
                seating=task.report["outcome"],
            )
            result["released"] = save_frame(name + "_released")
            return result
        except (StationError, MotionError) as error:
            result.update(
                status="planner_rejected"
                if isinstance(error, PredictedContact)
                else "error",
                stop_reason=str(error),
            )
            original = error.__context__
            while original is not None:
                if isinstance(original, InsertionTrip):
                    result["initial_guard_stop"] = original.evidence
                    break
                original = original.__context__
            return result
        finally:
            write_json(out / (name + ".json"), result)

    blocked = None
    if not clear_only:
        print(f"{pair.name}: paired biased descent", flush=True)
        blocked = attempt("blocked", offset, pair.noise, biased=True)
        print(f"{pair.name}: biased result {blocked['status']}", flush=True)
        if grip.held(sequence.insertion_feedback()) is not True:
            raise MotionError(
                "Cannot attempt the aligned descent after losing the physical grasp."
            )
    print(f"{pair.name}: paired aligned descent", flush=True)
    clear = attempt("clear", np.zeros(3), pair.clear, biased=False)
    print(f"{pair.name}: aligned result {clear['status']}", flush=True)
    task.report["ok"] = (
        blocked is None or blocked["status"] == "obstructed"
    ) and clear["status"] == "seated"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Study directory that receives the new episode directory.",
    )
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--scene", type=Path, default=SCENE)
    parser.add_argument(
        "--clear-only",
        action="store_true",
        help="Run a centered control with a fresh grasp and no preceding contact.",
    )
    parser.add_argument(
        "--vacant-neighbor",
        action="append",
        default=[],
        metavar="SLOT",
        help="Clear a documented vacant destination-rack neighbor in the run-local fixture.",
    )
    args = parser.parse_args()
    pairs = {pair.name: pair for pair in load_pairs(args.data)}
    name = f"episode{args.episode}"
    if name not in pairs:
        parser.error(f"No recorded pair for {name}.")
    pair = pairs[name]
    out = (args.run / name).resolve()
    out.mkdir(parents=True)
    native = prepare_args(
        arguments(
            [
                "--scene",
                str(args.scene),
                "--source",
                pair.source_slot,
                "--destination",
                pair.target_slot,
                "--v4-skills",
                "--offline-selector",
                "--empty-fixture-slot",
                "--gpu",
                str(args.gpu),
                "--output",
                str(out),
            ]
        )
    )
    report = {
        "scene": str(native.scene),
        "source_sha256": hashlib.sha256(native.scene.read_bytes()).hexdigest(),
        "episode": name,
        "source_slot": pair.source_slot,
        "destination_slot": pair.target_slot,
        "gpu": args.gpu,
        "backend": "Isaac Sim 5.1 PhysX CPU and RTX",
        "clear_only": args.clear_only,
        "ok": False,
    }

    def scene_setup(scene):
        from vision import slot_indices

        target_row, target_col = slot_indices(pair.target_slot)
        neighbors = []
        for slot in dict.fromkeys(args.vacant_neighbor):
            row, col = slot_indices(slot)
            if max(abs(row - target_row), abs(col - target_col)) != 1:
                raise ValueError(f"{slot} is not a neighbor of {pair.target_slot}.")
            path = f"/World/Tubes/Rack_B_R{row + 1:02d}_C{col + 1:02d}"
            prim = scene.stage.GetPrimAtPath(path)
            if not prim or not prim.IsActive():
                raise ValueError(f"There is no active fixture vial at {slot}.")
            prim.SetActive(False)
            neighbors.append({"slot": slot, "removed_fixture_vial": path})
        report["run_local_vacancies"] = neighbors

    def run_pair(task, opposite, lid_model, lid_params):
        replay(task, pair, clear_only=args.clear_only)

    app = None
    status = 1
    try:
        from isaacsim import SimulationApp

        app = SimulationApp(
            {
                "headless": True,
                "multi_gpu": False,
                "active_gpu": args.gpu,
                "physics_gpu": args.gpu,
                "renderer": "RaytracedLighting",
            }
        )
        from simulation.session import run_simulation

        run_simulation(native, out, report, workflow=run_pair, scene_setup=scene_setup)
        status = 0 if report["ok"] else 1
    except Exception as error:  # noqa: BLE001 - retain a report on Isaac runtime failure.
        report["error"] = str(error)
        traceback.print_exc()
    finally:
        try:
            write_json(out / "report.json", report)
        finally:
            close_app(app, status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
