"""Native V4 skill episodes. RGB-D is used by the expert and independent checks."""

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from motion import MotionError, apply
from place_vial import GripCalibration, InsertionCalibration, align_vial_bottom, guarded_descent
from real_visual import SOURCE_TEACH_PX
from simulation.config import State
from station_skills import StationError
from station_vision import StationVision, held_vial_bottom, inspect_held_opening
from v4_sequence import GRASP_EFFORT_N, grasp_width
from vial_learning.goal_image import GoalImage, VIAL_BOTTOM_TCP_M, opening_frame_xy_mm, policy_rgb
from vision import slot_center, slot_indices

GRIP = GripCalibration(.12, .004, .009)
PHASES = {"pick": ("align", "descend", "close", "lift"), "place": ("align", "insert", "release", "retreat")}


def survey(seq, *, map_neighbors=False, skill="both"):
    seq.move_j(seq.observe1)
    frame = seq.keyframe()
    plane_z = float(seq.task.scene.evidence["world_from_rack"][2][3])
    sensor = StationVision({"d435": {"image_wh": seq.vision.resolution, "intrinsics_px": seq.vision.K,
                                    "sdk_flange_from_color_optical": seq.vision.flange_from_camera},
                            "rack": seq.vision.rack}, plane_z, vial_length_m=seq.task.vial_length_m)
    rack, slots = sensor.inspect([frame], seq.source_slot, seq.dest_slot, measure_top=False)
    if map_neighbors:
        surveyed, _ = seq.vision.acquire_rack(frame.bgr, frame.world_from_flange, (4, 3))
        seq.slot_occupancy = seq.vision.inspect_both(frame.bgr, frame.world_from_flange, surveyed)
    seq.report["survey"] = {k: v.state for k, v in slots.items()}
    seq.destination_rack = rack
    seq.destination = np.asarray(slots[seq.dest_slot].center_m)
    if map_neighbors:
        seq.destination_rack, registration = seq.vision.locate_markers_on_plane(
            frame.bgr, frame.world_from_flange, plane_z, (4, 3))
        seq.destination = apply(seq.destination_rack, slot_center(seq.vision.rack, "Rack_B", seq.args.destination))
        offsets = .001 * seq.destination_rack[:3, :2].T
        pixels = seq.vision.project(np.vstack((seq.destination, seq.destination + offsets)), frame.world_from_flange)
        metric_scale = .001 / np.linalg.svd(pixels[1:] - pixels[0], compute_uv=False).min()
        seq.report["destination_registration"] = {**registration, "center_m": seq.destination.tolist(),
                "translation_noise_m": float(registration["rms_px"] * metric_scale)}
    checks = [(seq.source_slot, "occupied")]
    if not map_neighbors or skill != "pick":
        checks.append((seq.dest_slot, "empty"))
    for name, expected in checks:
        if slots[name].state != expected:
            if map_neighbors:
                from vial_learning.atomic_servo import inspect_close_slot
                if inspect_close_slot(seq, name, expected):
                    seq.report["survey"][name] = expected
                    continue
            raise MotionError(f"The wrist survey could not verify this job: {seq.report['survey']}")
    seq.move_j(seq.observe2)
    image = seq.cameras[0].capture(8)
    seq.source_rack, _ = seq.vision.locate_id4_on_plane(image, seq.task.flange(), plane_z)
    rim = slot_center(seq.vision.rack, "Rack_A", seq.args.source)
    rim[2] = seq.vision.rack["tube_top_m"]
    seq.source = apply(seq.source_rack, rim)


def vertical_move(seq, point, *, touch=False):
    seq.move_l(np.asarray(point), seq.vertical, touch=touch)


def move_empty_to_start(seq, point):
    goal = seq.model.solve(point, seq.vertical, seq.task.q())
    seq.move_j(goal)


def stage_grasp(seq):
    """Initialize independent placement as a freely moving, physically gripped vial."""
    task = seq.task
    task.state = State.ALIGN_PLACE
    task.set_gap(.013)
    archived_bottom = VIAL_BOTTOM_TCP_M
    xy = (seq.destination - seq.vertical @ archived_bottom)[:2]
    z_axis = seq.base_from_world[2]
    release = seq.taught_height(.188 if seq.args.destination == "H2" else .193)
    z = (release - z_axis[3] - z_axis[:2] @ xy) / z_axis[2]
    start_q = task.model.solve(seq.height(np.r_[xy, z], seq.taught_height(.250)), seq.vertical, task.q())
    task.planner.collision.require_clear(start_q, task.jaws())
    task.robot.set_joint_positions(start_q[None], joint_indices=task.arm)
    task.robot.set_joint_position_targets(start_q[None], joint_indices=task.arm)
    for setter in (task.robot.set_joint_velocities, task.robot.set_joint_velocity_targets):
        setter(np.zeros((1, 6)), joint_indices=task.arm)
    task.hold(.25, start_q)
    index = np.array([task.source_index], dtype=np.int32)
    task.vials.disable_gravities(index)
    try:
        task.vials.set_world_poses(positions=apply(seq.flange(), archived_bottom)[None],
                                   orientations=np.array([[1., 0., 0., 0.]]), indices=index)
        task.vials.set_velocities(np.zeros((1, 6)), indices=index)
        task.observe_tubes()
        seq.insertion_mode("grasp")
        task.set_gap(grasp_width(seq.model), touch=True)
        task.set_pad_effort(GRASP_EFFORT_N / 2)
    finally:
        task.vials.enable_gravities(index)
    seq.settle(.51)
    register_grasp(seq)
    seq.report["initialization"] = "independent physical bilateral grasp with restored gravity"


def clamp(seq, width):
    seq.insertion_mode("grasp")
    seq.task.set_gap(width, touch=True)
    seq.task.set_pad_effort(GRASP_EFFORT_N / 2)
    seq.settle(.35)


def register_grasp(seq):
    first = seq.task.jaws().copy()
    seq.settle(.16)
    feedback = seq.insertion_feedback()
    if (GRIP.held(feedback) is not True or len(seq.contacts.touched_jaws) != 2
            or np.max(abs(first - seq.task.jaws())) > .0004):
        raise MotionError("No stable bilateral grip on the nominated vial.")
    seq.insertion_mode("hold")
    seq.task.observe_tubes()
    # The existing station uses this only for collision admission and a physical
    # slip check. It is never passed to the observation, action frame, or actor.
    seq.task.held = seq.task.current_payload()
    return asdict(feedback)


class Skill:
    phases = (0, 1, 2, 3)
    direct_expert = False

    def __init__(self, seq, kind, out, seed):
        self.seq, self.task, self.kind, self.out = seq, seq.task, kind, out
        self.rng = np.random.default_rng(seed + (0 if kind == "pick" else 87))
        self.pick = kind == "pick"
        self.clearance_height = seq.taught_height(.250)
        self.slot = seq.args.source if self.pick else seq.args.destination
        self.goal = seq.source if self.pick else seq.destination
        self.rack = seq.source_rack if self.pick else seq.destination_rack
        self.overlay = GoalImage(kind, self.goal, self.rack[:3, :2], seq.vision)
        self.axes = seq.world_from_base[:3, :2]
        release = seq.taught_height(.188 if seq.args.destination == "H2" else .193)
        self.cal = InsertionCalibration(.07, .015, .65, .04, .005, coincidence_window_s=.20, release_height_m=release)
        self.out.mkdir()
        self.record = {"phases": [], "success": False, "slot": self.slot, "contact_interlock": asdict(self.cal)}
        self.rows = []
        self.alignment_views = []

    def prepare(self, expert):
        s = self.seq
        self.task.state = State.APPROACH_PICK if self.pick else State.ALIGN_PLACE
        high = s.taught_height(.193) if self.pick else self.clearance_height
        anchor = s.coarse_flange(self.goal, high)
        if self.pick:
            self.task.set_gap(.030)
            move_empty_to_start(s, s.coarse_flange(self.goal, s.taught_height(.223)))
            vertical_move(s, anchor)
        else:
            # Carry with constant upright attitude. Survey poses were acquired
            # with an empty gripper before either skill.
            p = self.task.flange()[:3, 3]
            vertical_move(s, s.height(p, self.clearance_height))
            vertical_move(s, anchor)
        self.overlay.render(s.cameras[0].capture(5), self.task.flange())
        offset = self.rng.uniform(-.00125, .00125, 2)
        if expert:
            for extra in self.rng.uniform(-.00125, .00125, (3, 2)):
                vertical_move(s, anchor + self.axes @ extra)
                image, state, track = self.observe(0, save=False)
                self.alignment_views.append((image, state, self.task.flange()[:3, 3].copy(), track.get("goal_origin_mm", [0., 0.])))
        vertical_move(s, anchor + self.axes @ offset)
        self.record["start_xy_jitter_mm"] = (1000 * offset).tolist()

    def observe(self, phase, *, save=True):
        s = self.seq
        raw = s.cameras[0].capture(4)
        flange = self.task.flange()  # calculated from measured joint encoders
        marked, uv, track = self.overlay.render(raw, flange)
        if not self.pick and phase == 0:
            plane = self.task.scene.evidence["world_from_rack"][2][3]
            track["goal_origin_mm"] = opening_frame_xy_mm(uv, s.vision.K, s.vision.flange_from_camera,
                    flange, s.world_from_base, plane, self.cal.release_height_m).tolist()
        if save:
            sample_id = self.decision if self.direct_expert else phase
            for tag, image in (("wrist", raw), ("lk", marked)):
                if not cv2.imwrite(str(self.out / f"{sample_id}_{tag}.png"), image):
                    raise OSError("Failed to save a wrist image.")
        f = s.insertion_feedback()
        phase_onehot = np.eye(4)[phase]
        row, col = slot_indices(self.slot)
        base = apply(s.base_from_world, flange[:3, 3])
        coarse = s.coarse_flange(self.goal, base[2])
        local = (coarse - flange[:3, 3]) @ self.axes
        ref = SOURCE_TEACH_PX if self.pick else s.vision.project(self.goal[None], flange)[0]
        features = np.r_[phase_onehot, (uv - ref) / 36., local * 250., (base[2] - .210) / .045,
                         f.jaw_gap_m / .030, f.jaw_force_n, f.j2_current_a / 4.,
                         row / 9., col / 9., float(track["binding"] != "projection")].astype(np.float32)
        return policy_rgb(marked), features, track

    def expert_align(self):
        s = self.seq
        if self.pick:
            s.align_source()
            s.check_grasp_path()
        else:
            start = self.task.flange()[:3, 3].copy()
            center, bottom, _ = inspect_held_opening(s.vision, s.keyframe, self.goal, self.rack[:3, :2],
                    s.model.grasp_in_flange, s.vial_radius_m,
                    revisit=lambda off: vertical_move(s, s.height(start + off, self.clearance_height)))
            align_vial_bottom(s, center, bottom, s.vertical, self.cal.release_height_m, high_height=self.clearance_height)
            self.record["expert_measured_bottom_in_flange_m"] = bottom.tolist()

    def action(self, phase, start, *, measured=None):
        s = self.seq
        z = float(apply(s.base_from_world, start)[2]) * 1000.
        if phase == 0:
            delta = (measured - start) @ self.axes if measured is not None else np.zeros(2)
            return np.r_[delta * 1000., z, 13. if self.pick else grasp_width(s.model) * 1000.]
        if self.pick:
            z = 1000. * s.taught_height(.227 if phase == 3 else .177)
            width = (13., grasp_width(s.model) * 1000., grasp_width(s.model) * 1000.)[phase - 1]
        else:
            z = (self.cal.release_height_m + (.030 if phase == 3 else 0.)) * 1000.
            width = (grasp_width(s.model) * 1000., 30., 30.)[phase - 1]
        return np.array([0., 0., z, width])

    def execute(self, phase, action):
        s = self.seq
        dx, dy, z, width = np.asarray(action) / 1000.
        start = self.task.flange()[:3, 3]
        if not np.isfinite(action).all() or not 0 <= width <= s.model.closed_gap + s.model.limit_opening:
            raise MotionError(f"Invalid waypoint or physical jaw travel: {action}")
        # Limit vertical travel to the commissioned grasp/clearance range. The
        # logged policy path and its PPO probability precede this SDK guard.
        z = np.clip(z, s.taught_height(.177) if self.pick else self.cal.release_height_m, self.clearance_height)
        point = s.height(start + self.axes @ [dx, dy], z)
        if phase == 2:
            if self.pick:
                self.task.state = State.CLAMP
                clamp(s, width)
                self.record["grasp_feedback"] = register_grasp(s)
            else:
                self.task.state = State.RELEASE
                s.insertion_mode("release")
                s.release_vial(width)
            return
        if not self.pick and phase == 1:
            self.task.state = State.INSERT
            s.insertion_mode("insert")
            self.record["descent"] = guarded_descent(s, point, s.vertical, self.clearance_height, self.cal, GRIP)
        else:
            self.task.state = ((State.ALIGN_PICK, State.DESCEND, State.CLAMP, State.LIFT) if self.pick
                               else (State.ALIGN_PLACE, State.INSERT, State.RELEASE, State.RETREAT))[phase]
            if self.pick and phase == 1:
                s.insertion_mode("grasp")
            vertical_move(s, point, touch=self.pick and phase == 1)
            if self.pick and phase == 0:
                self.task.set_gap(width)

    def judge(self):
        s, task = self.seq, self.task
        def save_wrist():
            frame = s.keyframe()
            if not cv2.imwrite(str(self.out / "outcome_wrist.png"), frame.bgr):
                raise OSError("Failed to save the independent outcome view.")
            return frame
        if self.pick:
            held_vial_bottom(s.vision, save_wrist(), getattr(s, "vial_tip_hint", s.model.grasp_in_flange), s.vial_radius_m)
            poses = task.tube_poses()
            lift = float(poses[s.source_path][2, 3] - task.initial_tubes[s.source_path][2, 3])
            drift = max(np.linalg.norm(poses[k][:3, 3] - v[:3, 3]) for k, v in task.initial_tubes.items() if k != s.source_path)
            held = GRIP.held(s.insertion_feedback()) is True
            self.record.update(physical_lift_m=lift, confirmed_grip=held, other_vials_max_displacement_mm=float(drift*1000))
            return bool(held and lift >= .047 and drift <= .0006)
        s.insertion_mode("free")
        s.settle(.35)
        save_wrist()
        ok = task.check_vial_placement()
        self.record["outcome"] = task.report["outcome"]
        return bool(ok and task.report["outcome"]["other_vials_max_displacement_mm"] <= .6)

    def finalize_rewards(self, mode):
        self.rows[-1]["terminal"] = True
        self.rows[-1]["reward"] = 1. if self.record["success"] else -1.

    def run(self, mode, runner, *, alignment_views=True, collect=True):
        try:
            self.prepare(mode == "expert" and alignment_views and not self.direct_expert)
            if self.direct_expert:
                self.record["local_start_s"] = self.seq.simulation_time()
            for decision, phase in enumerate(self.phases):
                label = PHASES[self.kind][phase]
                self.decision = decision
                image, state, track = self.observe(phase)
                start = self.task.flange()[:3, 3].copy()
                details = {"name": label, **track}
                if self.direct_expert:
                    details["observed_s"] = self.seq.simulation_time()
                self.record["phases"].append(details)
                if mode == "expert" and self.direct_expert:
                    act = self.expert_waypoint(phase, start)
                    sample = {}
                elif mode == "expert":
                    if phase == 0:
                        self.expert_align()
                        if self.alignment_views:
                            end = self.task.flange()[:3, 3]
                            images, states, starts, origins = zip(*self.alignment_views)
                            np.savez_compressed(self.out / "alignment_views.npz", image=np.stack(images),
                                    state=np.stack(states), phase=np.zeros(len(starts), dtype=int),
                                    goal_origin_mm=np.stack(origins),
                                    action=np.stack([self.action(0, view, measured=end) for view in starts]).astype(np.float32))
                    act = self.action(phase, start, measured=self.task.flange()[:3, 3])
                    sample = {}
                else:
                    if self.direct_expert:
                        from vial_learning.goal_image import atomic_setup_features
                        state = np.concatenate((state, atomic_setup_features(self.seq.report, self.kind)))
                    act, sample = runner.act(image, state, phase,
                                             0. if self.pick else self.cal.release_height_m * 1000.,
                                             track.get("goal_origin_mm"))
                row = dict(image=image, state=state, action=act.astype(np.float32), phase=phase,
                           reward=0., terminal=False, **sample)
                self.rows.append(row)
                details["requested_mm"] = act.tolist()
                if mode != "expert" or phase != 0 or self.direct_expert:
                    self.execute(phase, act)
                actual = self.task.flange()[:3, 3]
                details["reached_base_xyz_mm"] = (apply(self.seq.base_from_world, actual) * 1000.).tolist()
                flange_axis = self.task.flange()[:3, 2]
                details["measured_tilt_from_base_down_deg"] = float(np.degrees(
                    np.arccos(np.clip(-flange_axis @ self.seq.world_from_base[:3, 2], -1., 1.))))
                details["measured_tilt_from_gravity_deg"] = float(np.degrees(np.arccos(np.clip(-flange_axis[2], -1., 1.))))
                details["feedback"] = asdict(self.seq.insertion_feedback())
                row["reward"] = .05
            self.record["success"] = self.judge()
        except (MotionError, StationError) as error:
            self.record["error"] = f"{type(error).__name__}: {error}"
            self.task.stop_arm()
        finally:
            if self.direct_expert and "local_start_s" in self.record:
                self.record["local_end_s"] = self.seq.simulation_time()
            if self.rows and collect:
                self.finalize_rewards(mode)
                np.savez_compressed(self.out / "transitions.npz", **{k:np.stack([row[k] for row in self.rows]) for k in self.rows[0]})
        return self.record["success"]


def run_trial(seq, args, report):
    report["skills"] = {}
    survey(seq, map_neighbors=getattr(args, "atomic_servo", False), skill=args.skill)
    skill_type = Skill
    if getattr(args, "atomic_servo", False):
        from vial_learning.atomic_servo import AtomicSkill
        skill_type = AtomicSkill
    if args.skill == "place":
        if getattr(args, "place_start", "staged") == "expert-grasp":
            reset = skill_type(seq, "pick", seq.task.output / "setup_pick", args.seed)
            report["setup_pick"] = reset.record
            if not reset.run("expert", None, alignment_views=False, collect=False):
                raise MotionError("The native V4 expert failed to establish the placement start.")
            report["initialization"] = "Verified real-dynamics V4 expert grasp at the source cell"
        else:
            stage_grasp(seq)
    names = ("pick", "place") if args.skill == "both" else (args.skill,)
    for kind in names:
        skill = skill_type(seq, kind, seq.task.output / kind, args.seed)
        report["skills"][kind] = skill.record
        runner = None
        if args.mode != "expert":
            from vial_learning.reinflow import PolicyRunner
            runner = PolicyRunner(getattr(args, kind + "_checkpoint"), kind, args.mode, args.seed,
                                  report["station_environment"], report.get("scene_binding"))
        if not skill.run(args.mode, runner):
            break
    report["task_success"] = all(report["skills"].get(name, {}).get("success", False) for name in names)
