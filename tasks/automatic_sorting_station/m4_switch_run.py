"""Run occupied pickup switches with a shared start and live contacts."""

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path

from m2_run import execute
from m4_campaign import read_schedule, select_case
from m4_curriculum import (
    DEFAULT_WEIGHTS,
    PICKUP_SCENE,
    PROJECT,
    digest,
    evidence,
    load_pickup_route,
)
from m4_evaluate import evaluation_cases, summarize

PAIR = ("A/F5", "A/F6")
PLAN_PATH = PROJECT / "MyResults/M4/pick_midpoint_slot_axis.json"


def case_input(options, plan):
    pair = tuple(plan["pair"])
    if not options.case_id:
        if pair != PAIR:
            raise ValueError("An alternate midpoint requires a scheduled development case")
        return None, options.target or PAIR[0]
    case = select_case(options.case_file, options.case_id)
    if (
        case["panel"] != "switch"
        or case["skill"] != "pick"
        or tuple(case["midpoint"]) != pair
        or case["target"] not in pair
        or (pair != PAIR and case["split"] != "development")
    ):
        raise ValueError("The scheduled pickup case does not qualify this pair")
    if case["qualification"]["plan_sha256"] != digest(plan):
        raise ValueError(
            "The midpoint plan differs from the one qualified in the schedule"
        )
    return case, case["target"]


def matched_cases(options, plan, records, actor_hash):
    """Select complete left/right pickup pairs for one deterministic evaluation run."""
    plan_hash = digest(plan)
    if options.case_file:
        manifest = read_schedule(options.case_file)
        if manifest["kind"] != "evaluation":
            raise ValueError("Paired pickup requires an evaluation schedule")
        candidates = manifest["cases"]
    else:
        candidates = evaluation_cases(
            {"verified_sort": records["verified_sort"], "conditions": []},
            seed=options.seed,
            repeats=options.matched_pairs,
            split="development",
            checked_setups={
                "switch/pick": {"plan_sha256": plan_hash, "pair": list(PAIR)}
            },
        )
    pairs = {}
    for row in candidates:
        if row["panel"] != "switch" or row["skill"] != "pick":
            continue
        variants = pairs.setdefault(row["pair_id"], {})
        variant = row["variant"]
        if (
            not row["eligible"]
            or variant in variants
            or tuple(row["midpoint"]) != PAIR
            or row["qualification"]["plan_sha256"] != plan_hash
        ):
            raise ValueError(
                f"Candidate pair is blocked or differs from the checked midpoint at {row['case_id']}"
            )
        if row.get("actor_sha256", actor_hash) != actor_hash or (
            row["split"] == "sealed" and not row.get("actor_sha256")
        ):
            raise ValueError(
                f"The actor does not match the paired evaluation plan at {row['case_id']}"
            )
        variants[variant] = {**row, "actor_sha256": actor_hash}

    if len(pairs) != options.matched_pairs:
        raise ValueError(
            "The schedule must contain the requested number of complete pickup pairs"
        )
    ordered = []
    for variants in pairs.values():
        if set(variants) != {"left", "right"}:
            raise ValueError("Each matched pair must contain both left and right cases")
        left, right = variants["left"], variants["right"]
        if (left["target"], right["target"]) != PAIR or left["seed"] != right["seed"]:
            raise ValueError(
                "Matched cases must use the same start seed and the checked two targets"
            )
        ordered.extend((left, right))
    return ordered


def update_switch_policy(training, outcomes, output):
    """Use one independent terminal transition per switch episode."""
    import torch
    from m4_ppo import PolicyInput, PPOBatch, Rollout

    records = training.records["pick"]
    if len(records) != len(outcomes):
        raise ValueError(
            "Each physical training verdict requires one sampled switch action"
        )
    observations = PolicyInput(
        *(
            torch.stack(items)
            for items in zip(*(row.batch.observation for row in records), strict=True)
        )
    )
    privileged = torch.stack([row.batch.privileged for row in records])
    values = torch.stack([row.value for row in records])
    rewards = values.new_tensor([[1.0 if row["success"] else -1.0] for row in outcomes])
    terminal = torch.ones_like(values, dtype=torch.bool)
    rollout = Rollout(
        PPOBatch(observations, privileged),
        torch.stack([row.latent for row in records]),
        torch.stack([row.log_prob for row in records]),
        rewards,
        values,
        torch.zeros_like(values),
        terminal,
        torch.zeros_like(terminal),
    )
    trainer = training.trainers["pick"]
    trainer.transitions += len(records)
    metrics = trainer.update(rollout)
    checkpoint = "m4_pick_checkpoint.pt"
    candidate = "m4_pick_candidate.pt"
    trainer.save(output / checkpoint)
    trainer.export_actor(output / candidate)
    return {
        "decisions": len(records),
        "checkpoint": checkpoint,
        "candidate_actor": candidate,
        "optimization": metrics,
    }


def run(args, options):
    import cv2
    import numpy as np
    import torch
    from m2_jaw import set_width_target, smooth_fraction
    from m2_layout import SLOTS, overview_catalog, positions
    from m2_native import ParallelStation
    from m2_observation import flange_fk
    from m2_physics import GpuCapacityMonitor
    from m2_retention import MIN_FINGER_NORMAL_N
    from m2_sort import commands, tube_path, world_matrix
    from m4_chain_train import ChainTraining
    from m4_live import CONTROL_TICKS_PER_ACTION, LivePickup
    from m4_observation import M4Wrist, PolicyInput
    from m4_switch import MidpointSwitch, tensor_sha256
    from motion import CollisionScene, MotionError, Planner
    from perception.vision import slot_center
    from pxr import Usd
    from simulation.results import write_json

    if args.envs != 1:
        raise ValueError("The pickup switch uses one live workspace per case")
    plan = json.loads(options.midpoint_plan.read_bytes())
    pair = tuple(plan["pair"])
    indexed = {f"{rack}/{slot}": (i, (rack, row, col, slot))
               for i, (rack, row, col, slot) in enumerate(SLOTS)}
    if len(pair) != 2 or any(address not in indexed for address in pair):
        raise ValueError("A midpoint needs two registered pickup addresses")
    (_, left), (_, right) = (indexed[address] for address in pair)
    if left[:2] != right[:2] or right[2] != left[2] + 1:
        raise ValueError("A pickup switch needs adjacent left and right addresses in the same rack row")
    rack = left[0]
    case, target = case_input(options, plan)
    shared = None
    if options.shared_start_inputs:
        raw = options.shared_start_inputs.read_bytes()
        shared_hash = hashlib.sha256(raw).hexdigest()
        shared = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        left = next(row for row in read_schedule(options.case_file)["cases"]
                    if row.get("pair_id") == case["pair_id"] and row["variant"] == "left")
        if (case["variant"] != "right" or shared["case_id"] != left["case_id"]
                or shared["pair_id"] != case["pair_id"] or shared["split"] != case["split"]
                or shared["plan_sha256"] != digest(plan) or tuple(shared["slots"]) != pair
                or "common_inputs_sha256" in shared):
            raise ValueError("The common frame must come from the left case of this exact scheduled pair")
    actor_data = options.actor.read_bytes() if options.actor else None
    actor_hash = (
        hashlib.sha256(actor_data).hexdigest() if actor_data is not None else None
    )
    if case and case.get("actor_sha256", actor_hash) != actor_hash:
        raise ValueError("The actor does not match the scheduled switch candidate")
    records = evidence()
    batch_cases = (
        matched_cases(options, plan, records, actor_hash)
        if options.matched_pairs
        else []
    )
    qualifications = records["pickup_routes"]
    routes = {address: load_pickup_route(qualifications[address]) for address in pair}
    for address, bridge in plan["branches"].items():
        route = routes[address]
        if (
            bridge["route_sha256"] != digest(route)
            or bridge["entry_gap_m"] != route["entry_gap_m"]
            or bridge["joints_rad"][-1] != route["pregrasp_joints"]
            or not np.isclose(np.linalg.norm(bridge["direction_world_xy"]), 1.0)
        ):
            raise ValueError(f"Checked bridge endpoint or route changed for {address}")

    station = ParallelStation(args.scene, 1, gpu_pgs=True)
    training = (
        ChainTraining(("pick",), {"pick": options.resume}, station.device, options.seed)
        if options.train_switch
        else None
    )
    if options.adapt_heatmap_readout:
        training.trainers["pick"].enable_heatmap_readout_only()
    capacity = GpuCapacityMonitor(station.world.stage)
    arm, axes = station.arms["primary"], station.axes["primary"]
    jaws = [
        arm.dof_names.index(name)
        for name in ("gripper", "gripper_joint1", "gripper_joint2")
    ]
    driven = axes + jaws
    sensor = M4Wrist(station, args.render_scale)
    try:
        switch = MidpointSwitch(sensor, plan)
        model = sensor.model
        authored = Usd.Stage.Open(station.scene)
        prims = {address: tube_path(indexed[address][1]) for address in pair}
        collision = CollisionScene(authored, model, prims[pair[0]], "")
        planner = Planner(model, collision)
        inventory = station.props[0][0]
        leaf_paths = [
            "/World/" + path.split("/", 4)[4]
            for path in inventory._physics_view.prim_paths
        ]
        boxes = {view.name[-1]: (view, spawn[0]) for view, _, spawn, _ in station.props[1:3]}
        box, box_spawn = boxes[rack]
        other_box, other_box_spawn = boxes["B" if rack == "A" else "A"]
        centers = positions(authored)
        rate = station.control_hz
        ids = torch.arange(1, device=station.device)
        shot_rows = {address: leaf_paths.index(prim) for address, prim in prims.items()}
        same_rack = torch.tensor(
            [path.split("_")[1] == rack for path in leaf_paths], device=station.device
        )
        pickup_envs = (
            {
                address: LivePickup(
                    station,
                    sensor,
                    route,
                    hold_seconds=qualifications[address]["hold_seconds"],
                    reward_weights=DEFAULT_WEIGHTS,
                )
                for address, route in routes.items()
            }
            if not options.stop_after_selection
            else {}
        )
        contacts = {address: env.contacts[0] for address, env in pickup_envs.items()}

        def tensor(value):
            return torch.as_tensor(value, device=station.device, dtype=torch.float32)

        def feedback():
            return (
                arm.get_joint_positions(joint_indices=axes),
                arm.get_joint_velocities(joint_indices=axes),
            )

        def tick(q, opening):
            arm.set_joint_position_targets(tensor(q)[None], joint_indices=axes)
            set_width_target(arm, jaws, tensor([[opening]]), model.padded_jaw)
            gravity = arm.get_generalized_gravity_forces(joint_indices=driven)
            arm.set_joint_efforts(
                gravity.clamp(-effort_limits, effort_limits), joint_indices=driven
            )
            for _ in range(station.hz // rate):
                station.world.step(render=False)

        def follow(path, opening):
            path = np.asarray(path)
            for q in path:
                jacobian = np.vstack(model.point_jacobians(q, model.flange(q)[:3, 3]))
                if not np.linalg.cond(jacobian) <= 30.0:
                    raise MotionError(
                        "The midpoint path exceeded the existing Jacobian bound"
                    )
            sent = commands(model, path, 0.072, 0.54, rate)
            for q in sent:
                tick(q, opening)
            return sent.tolist()

        def update_obstacles():
            xyz, quat = inventory.get_world_poses()
            collision.update_tubes(
                {
                    path: world_matrix(p, r)
                    for path, p, r in zip(
                        leaf_paths,
                        (xyz - station.origins[0]).cpu().numpy(),
                        quat.cpu().numpy(),
                        strict=True,
                    )
                }
            )

        def state_record(receipt=None):
            arms = {
                name: (view.get_joint_positions(), view.get_joint_velocities())
                for name, view in station.arms.items()
            }
            props = {}
            for view, lanes, _, _ in station.props:
                xyz, quat = view.get_world_poses()
                props[view.name] = (
                    xyz - station.origins[lanes], quat, view.get_velocities()
                )
            groups = {"arms": arms, "rigid_bodies": props}
            if receipt is not None:
                receipt["physical_start"] = {
                    kind: {name: tuple(value.detach().cpu() for value in values)
                           for name, values in group.items()}
                    for kind, group in groups.items()
                }
            return {kind: {name: tensor_sha256(*values) for name, values in group.items()}
                    for kind, group in groups.items()}

        def selected_vial(contacts):
            xyz = inventory.get_world_poses()[0] - station.origins[0]
            fixture_shift = box.get_world_poses()[0][0] - box_spawn
            joints = arm.get_joint_positions()
            held, measurements = [], {}
            for address, contact in contacts.items():
                contact._measure(joints)
                height = xyz[shot_rows[address], 2] - fixture_shift[2]
                clears_rim = bool(height > centers[indexed[address][0], 2])
                opposed = bool((contact.result[:2] >= MIN_FINGER_NORMAL_N).all())
                if clears_rim and opposed:
                    held.append(address)
                measurements[address] = {
                    "above_rim": clears_rim,
                    "pad_normal_load_N": contact.result[:2].tolist(),
                }
            return held[0] if len(held) == 1 else None, measurements

        midpoint = np.asarray(plan["midpoint"]["joints_rad"])
        common_gap = plan["midpoint"]["gripper_gap_m"]
        opening = model.opening(common_gap)
        overviews = overview_catalog(Path(station.scene), args.overview_catalog)
        survey = np.asarray(
            next(
                row["q"]
                for row in overviews
                if row["light"] == "reference"
                and row["passed"]
                and row["visible_slots"] == 200
            )
        )
        effort_limits = arm.get_max_efforts(joint_indices=driven)
        open_effort = arm.get_max_efforts(joint_indices=jaws[1:]).clone()

        def reset_start(q):
            station.reset(ids)
            arm.set_max_efforts(open_effort, joint_indices=jaws[1:])
            arm.set_joint_positions(
                tensor([q.tolist() + [opening, opening / 2, -opening / 2]]),
                joint_indices=driven,
            )
            arm.set_joint_velocities(
                tensor([[0.0] * len(driven)]), joint_indices=driven
            )

        reset_start(survey)
        for _ in range(round(0.6 * rate)):
            tick(survey, opening)
        registration = sensor.register()
        print("M4 midpoint registration", registration, flush=True)
        if not registration[0]["passed"]:
            raise MotionError(
                "The shared start requires a valid live center marker registration"
            )
        q_target = tensor(midpoint)[None]

        def settle_midpoint():
            for _ in range(rate // 8):
                tick(midpoint, opening)

        def capture_midpoint(approach, receipt_path=None, evaluation_case=None):
            q, dq = feedback()
            flange = flange_fk(model, q)
            lag = (flange_fk(model, q_target) - flange)[:, :2, 3]
            sliders = arm.get_joint_positions(joint_indices=jaws[1:])
            aperture = sliders[:, 0] - sliders[:, 1] + model.closed_gap
            receipt = {} if receipt_path is not None else None
            sample = switch.capture(
                q,
                dq,
                q_target,
                lag,
                aperture,
                physical_start=state_record(receipt),
                approach_joints_rad=approach,
            )
            if receipt is not None:
                receipt.update(
                    slots=list(pair),
                    case_id=evaluation_case["case_id"],
                    pair_id=evaluation_case["pair_id"],
                    split=evaluation_case["split"],
                    plan_sha256=digest(plan),
                    inputs=tuple(value.detach().cpu() for value in sample.inputs),
                    feedback=tuple(value.detach().cpu() for value in (q, dq, q_target, aperture)),
                    approach_joints_rad=approach,
                    flange=sample.flange.detach().cpu(),
                    physics_step=station.world.current_time_step_index,
                )
                if shared is not None:
                    physical = {kind: {name: tensor_sha256(*values) for name, values in group.items()}
                                for kind, group in shared["physical_start"].items()}
                    if (digest([physical, tensor_sha256(*shared["feedback"])]) != sample.initial_state_sha256
                            or digest(shared["approach_joints_rad"]) != sample.approach_sha256
                            or shared["physics_step"] != receipt["physics_step"]
                            or not torch.equal(shared["flange"], receipt["flange"])):
                        raise MotionError("The two orders did not reach the same settled physical start and approach")
                    sample = switch.use_common_observation(sample, shared["inputs"])
                    receipt.update(measured_inputs=receipt["inputs"], inputs=shared["inputs"],
                                   common_inputs_sha256=shared_hash)
                torch.save(receipt, receipt_path)
            return sample

        def save_wrist_frames(sample):
            for lane, address in enumerate(pair):
                images = sample.inputs.images[lane, 4:].mul(255).byte().cpu().numpy()
                suffix = address.replace("/", "_")
                cv2.imwrite(
                    str(args.output / f"wrist_{suffix}.png"),
                    images[:3][::-1].transpose(1, 2, 0),
                )
                cv2.imwrite(str(args.output / f"heatmap_{suffix}.png"), images[3])

        def check_fresh_stock():
            update_obstacles()
            actual = feedback()[0][0].cpu().numpy()
            sliders = arm.get_joint_positions(joint_indices=jaws[1:])
            collision.require_clear(actual, float(sliders[0, 0] - sliders[0, 1]))
            xyz = inventory.get_world_poses()[0] - station.origins[0]
            shift = box.get_world_poses()[0][0] - box_spawn
            joints = arm.get_joint_positions()
            for address in pair:
                location = xyz[shot_rows[address]] - shift
                rim = tensor(centers[indexed[address][0]])
                in_cell = bool(
                    (location[:2] - rim[:2]).abs().max() < plan["slot_pitch_m"] / 2
                    and location[2] < rim[2]
                )
                if not in_cell:
                    raise MotionError(
                        f"The settled midpoint did not retain {address} in its cell"
                    )
            for address, contact in contacts.items():
                contact._measure(joints)
                if bool((contact.result[:2] > 0).any()):
                    raise MotionError(f"The hand contacts {address} at the settled midpoint")

        def fresh_midpoint(receipt_path=None, evaluation_case=None):
            reset_start(midpoint)
            settle_midpoint()
            check_fresh_stock()
            return capture_midpoint([midpoint.tolist()], receipt_path, evaluation_case)

        def training_features(target, flange):
            xyz = inventory.get_world_poses()[0]
            shift = box.get_world_poses()[0][0] - box_spawn
            target_row = shot_rows[target]
            bottom = xyz[target_row] - station.origins[0] - shift
            rim = tensor(centers[indexed[target][0]])
            branch_end = model.flange(np.asarray(routes[target]["pregrasp_joints"]))[
                :2, 3
            ]
            # Use the pickup critic layout at the contact-free start. Pad loads
            # and program progress are zero while the hand awaits its first choice.
            drift = xyz - station.props[0][2]
            other_shift = other_box.get_world_poses()[0][0] - other_box_spawn
            drift -= torch.where(same_rack[:, None], shift, other_shift)
            drift[target_row] = 0.0
            neighbor = torch.linalg.vector_norm(drift, dim=1).amax().reshape(1) / 0.01
            return torch.cat(
                (
                    (bottom - rim) / 0.05,
                    (bottom - flange[:3, 3]) / 0.10,
                    tensor([0.0, 0.0]),
                    neighbor,
                    tensor([0.0]),
                    (tensor(branch_end) - flange[:2, 3]) / 0.01,
                )
            )[None]

        def bridge_pickup(address, bridge):
            print("M4 selected bridge", address, flush=True)
            if options.stop_after_selection or options.training_preflight:
                return {
                    "selected_address": None,
                    "success": False,
                    "reason": "Stopped after selection",
                }
            update_obstacles()
            actual = feedback()[0][0].cpu().numpy()
            nodes = bridge["joints_rad"]
            connected = planner.joint(actual, nodes[0], opening)
            for node in nodes:
                collision.require_clear(node, opening)
            follow(np.vstack((connected, nodes[1:])), opening)
            finish = nodes[-1]
            entry = model.opening(bridge["entry_gap_m"])
            for gap in np.linspace(opening, entry, 9):
                collision.require_clear(finish, gap)
            for k in range(1, rate // 8 + 1):
                tick(
                    finish,
                    opening + (entry - opening) * smooth_fraction(k / (rate // 8)),
                )
            for _ in range(rate // 8):
                tick(finish, entry)
            print("M4 bridge reached pregrasp", address, flush=True)

            env = pickup_envs[address]
            point = slot_center(sensor.vision.rack, f"Rack_{rack}", address.split("/")[1])
            point[2] += sensor.vision.rack["tube_top_m"]
            sensor.set_orders(
                ids, tensor(point)[None], tensor([[339.0, 336.0]]), tensor([[0.0, 0.0]])
            )
            env.adopt_ready_state()
            budget = (
                len(env.program) + CONTROL_TICKS_PER_ACTION - 1
            ) // CONTROL_TICKS_PER_ACTION
            for _ in range(budget):
                if env.scripted_step().all():
                    break
            actual_address, loads = selected_vial(contacts)
            success = bool(env.last_measure["success"][0]) and actual_address == address
            return {
                "selected_address": actual_address,
                "success": success,
                "reason": None
                if success
                else "No sustained opposed grip on the selected vial above its rim",
                "vial_measurements": loads,
                "pickup": {
                    name: value[0].tolist() for name, value in env.last_measure.items()
                },
            }

        if batch_cases:
            actor = torch.jit.load(
                BytesIO(actor_data), map_location=station.device
            ).eval()
            write_json(args.output / "switch_cases.json", batch_cases)
            trace = args.output / "case_results.jsonl"
            outcomes = []
            with trace.open("x") as stream:
                for pair in zip(batch_cases[::2], batch_cases[1::2], strict=True):
                    for batch_case in pair:
                        receipt_name = f"{batch_case['case_id']}_pickup_inputs.pt"
                        sample = fresh_midpoint(args.output / receipt_name, batch_case)
                        if not outcomes:
                            save_wrist_frames(sample)
                        print(
                            "M4 paired midpoint ready",
                            batch_case["pair_id"],
                            batch_case["variant"],
                            sample.initial_state_sha256,
                            flush=True,
                        )
                        outcome = {
                            **switch.run(
                                actor, batch_case["target"], sample, bridge_pickup
                            ),
                            "case_id": batch_case["case_id"],
                            "split": batch_case["split"],
                            "actor_sha256": actor_hash,
                            "start_mode": "settled_midpoint_after_reset",
                            "backend": "PhysX Direct GPU PGS",
                            "physics_hz": station.hz,
                            "control_hz": rate,
                            "reset_count": 1,
                            "settled_state_sha256": sample.initial_state_sha256,
                            "policy_inputs": receipt_name,
                        }
                        stream.write(json.dumps(outcome, allow_nan=False) + "\n")
                        stream.flush()
                        outcomes.append(outcome)
            paired = summarize(batch_cases, outcomes)
            write_json(args.output / "paired_evaluation.json", paired)
        elif training is not None:
            outcomes = []
            updates = []
            trace = args.output / "training_episodes.jsonl"
            with trace.open("x") as stream:
                for episode in range(options.episodes * options.updates):
                    requested = options.target or PAIR[episode % len(PAIR)]
                    pair_lane = episode % len(PAIR)
                    exploration = None
                    sample = fresh_midpoint()
                    if options.paired_training:
                        if pair_lane == 0:
                            monitoring_sample = sample
                            trainer = training.trainers["pick"]
                            noise = torch.randn((1, 5), device=trainer.device, generator=trainer.generator)
                        # Both requests retain their own on-policy Gaussian marginal.
                        exploration = noise if pair_lane == 0 else -noise
                    if episode == 0:
                        save_wrist_frames(sample)
                    print(
                        "M4 training midpoint ready",
                        episode + 1,
                        sample.initial_state_sha256,
                        flush=True,
                    )
                    features = training_features(requested, sample.flange)

                    def actor(*observation):
                        return training.decide(
                            "pick", PolicyInput(*observation), features, tensor([0.0]), exploration=exploration,
                        )

                    outcome = switch.run(actor, requested, sample, bridge_pickup)
                    outcome["sampled_policy_log_prob"] = float(training.records["pick"][-1].log_prob[0])
                    if options.training_preflight:
                        write_json(args.output / "report.json", {
                            **outcome, "status": "training_selection_cutoff",
                            "start_mode": "settled_midpoint_after_reset", "decisions": 1,
                            "registration": registration,
                        })
                        return
                    if options.paired_training:
                        outcome.update(exploration_sha256=tensor_sha256(exploration),
                                       pair_noise_sha256=tensor_sha256(noise))
                    stream.write(
                        json.dumps({"episode": episode + 1, **outcome}, allow_nan=False)
                        + "\n"
                    )
                    stream.flush()
                    outcomes.append(outcome)
                    if (episode + 1) % options.episodes == 0:
                        update_index = len(updates) + 1
                        folder = args.output if update_index == options.updates else args.output / f"update_{update_index:03d}"
                        if folder != args.output:
                            folder.mkdir()
                        recent = outcomes[-options.episodes:]
                        training_result = update_switch_policy(training, recent, folder)
                        updates.append({**training_result, "directory": str(folder.relative_to(args.output)),
                                        "verified_pickups": sum(row["success"] for row in recent)})
                        if options.paired_training:
                            right = tensor(plan["branches"][PAIR[1]]["direction_world_xy"])
                            with torch.no_grad():
                                actions = trainer.actor(*monitoring_sample.inputs)
                                scores = actions[:, :3] @ monitoring_sample.flange[:2, :3].T @ right
                            updates[-1]["deterministic_right_scores"] = dict(zip(PAIR, scores.tolist(), strict=True))
                        write_json(args.output / "training_updates.json", updates)
                        training.records["pick"].clear()
        else:
            receipt_name = "pickup_switch_inputs.pt"
            receipt_path = args.output / receipt_name if case else None
            if options.midpoint_preflight:
                sample = fresh_midpoint(receipt_path, case)
            else:
                update_obstacles()
                approach = [
                    survey.tolist(),
                    *follow(planner.joint(survey, midpoint, opening), opening),
                    midpoint.tolist(),
                ]
                settle_midpoint()
                check_fresh_stock()
                sample = capture_midpoint(approach, receipt_path, case)
            print("M4 midpoint ready", sample.initial_state_sha256, flush=True)
            save_wrist_frames(sample)
            if options.actor:
                actor = torch.jit.load(
                    BytesIO(actor_data), map_location=station.device
                ).eval()
            else:
                direction = plan["branches"][options.diagnostic_branch][
                    "direction_world_xy"
                ]
                diagnostic = tensor([[0.0] * 5])
                diagnostic[0, :3] = (
                    sample.flange[:3, :3].T @ tensor([*direction, 0.0])
                ).clamp(-1, 1)

                def actor(*_):
                    return diagnostic

            outcome = switch.run(actor, target, sample, bridge_pickup)
        capacity.sample()
        report = {
            **outcome,
            "status": (
                "selection_cutoff"
                if options.stop_after_selection
                else "lift_verified"
                if outcome["success"]
                else "lift_failed"
            ),
            "mode": "policy" if options.actor else "diagnostic",
            "backend": "PhysX Direct GPU PGS",
            "physics_hz": station.hz,
            "control_hz": rate,
            "midpoint_plan_sha256": digest(plan),
            "actor_sha256": actor_hash,
            "registration": registration,
            "reset_count": 1,
            "gpu_buffers": capacity.buffers,
        }
        if training is not None:
            report.update(
                status="development_update",
                mode="training",
                start_mode="settled_midpoint_after_reset",
                reset_count=1 + len(outcomes),
                training={
                    **training_result,
                    "episodes": len(outcomes),
                    "verified_pickups": sum(row["success"] for row in outcomes),
                    "trace": trace.name,
                    "updates": "training_updates.json",
                    "heatmap_readout_only": options.adapt_heatmap_readout,
                },
                input_checkpoint_sha256=(
                    hashlib.sha256(options.resume.read_bytes()).hexdigest()
                    if options.resume
                    else None
                ),
            )
        elif batch_cases:
            results = paired["switch"]["pick"]
            status = "incomplete_paired_evaluation"
            if results["complete"]:
                status = (
                    "paired_pickup_verified"
                    if results["both_sides_at_least_95_percent"]
                    else "paired_pickup_failed"
                )
            report = {
                "status": status,
                "mode": "policy",
                "start_mode": "settled_midpoint_after_reset",
                "actor_sha256": actor_hash,
                "midpoint_plan_sha256": digest(plan),
                "reset_count": 1 + len(outcomes),
                "registration": registration,
                "backend": "PhysX Direct GPU PGS",
                "physics_hz": station.hz,
                "control_hz": rate,
                "gpu_buffers": capacity.buffers,
                "paired_pickup": results,
                "trace": trace.name,
            }
        else:
            report.update(
                start_mode="settled_midpoint_after_reset" if options.midpoint_preflight else "fresh_settled_midpoint",
                settled_state_sha256=sample.initial_state_sha256,
            )
            if case:
                report["policy_inputs"] = receipt_name
            if shared is not None:
                report["common_inputs_sha256"] = shared_hash
        write_json(args.output / "report.json", report)
        if case and not options.stop_after_selection:
            write_json(
                args.output / "case_result.json",
                {
                    **report,
                    "case_id": case["case_id"],
                    "split": case["split"],
                },
            )
        print("M4 switch outcome", report, flush=True)
    finally:
        sensor.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--midpoint-plan", type=Path, default=PLAN_PATH)
    parser.add_argument(
        "--target", choices=PAIR, help="Train on one order or alternate both by default"
    )
    parser.add_argument("--case-file", type=Path)
    parser.add_argument("--case-id")
    controller = parser.add_mutually_exclusive_group(required=True)
    controller.add_argument("--actor", type=Path)
    controller.add_argument("--diagnostic-branch", choices=PAIR)
    controller.add_argument(
        "--train-switch",
        action="store_true",
        help="Fit PPO to the terminal live pickup outcomes",
    )
    parser.add_argument(
        "--resume", type=Path, help="Resume an M4 pickup PPO checkpoint"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for a new PPO training run"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Fresh physical training episodes per update",
    )
    parser.add_argument("--updates", type=int, default=1, help="Number of on-policy switch updates")
    parser.add_argument("--paired-training", action="store_true",
                        help="Use antithetic exploration for alternating requests scored on their settled live inputs")
    parser.add_argument("--adapt-heatmap-readout", action="store_true",
                        help="Update the spatial heatmap readout of a resumed actor")
    parser.add_argument(
        "--matched-pairs",
        type=int,
        help="Compare both targets per fresh-reset pair using a frozen actor",
    )
    parser.add_argument("--stop-after-selection", action="store_true")
    parser.add_argument(
        "--training-preflight", action="store_true",
        help="Sample one live settled PPO decision and exit before movement or optimization",
    )
    parser.add_argument(
        "--shared-start-inputs", type=Path,
        help="Use the left native case's scored RGB in the right case after verifying both real starts",
    )
    parser.add_argument(
        "--midpoint-preflight", action="store_true",
        help="Check a scheduled actor at a settled midpoint reset and stop after selection",
    )
    options, sys.argv[1:] = parser.parse_known_args()
    if options.training_preflight and (
        not options.train_switch or options.episodes != 1 or options.updates != 1
    ):
        parser.error("A training preflight samples one PPO decision")
    if options.midpoint_preflight:
        if not options.case_id:
            parser.error("A midpoint preflight requires a scheduled pickup switch order")
        options.stop_after_selection = True
    if options.shared_start_inputs and (not options.case_id or options.midpoint_preflight):
        parser.error("A shared frame requires a scheduled case with the full common approach")
    if options.matched_pairs is not None and (
        options.matched_pairs < 1
        or not options.actor
        or options.case_id
        or options.target
        or options.stop_after_selection
    ):
        parser.error(
            "Matched pairs require a frozen --actor and complete runs on both targets"
        )
    if (
        not options.matched_pairs and bool(options.case_id) != bool(options.case_file)
    ) or (options.case_id and not options.actor):
        parser.error(
            "A scheduled switch case requires --case-file, --case-id and --actor"
        )
    if (options.train_switch and options.stop_after_selection) or (
        options.resume and not options.train_switch
    ):
        parser.error(
            "Use --resume with --train-switch and run through the live pickup verdict"
        )
    if min(options.episodes, options.updates) < 1 or (
        (options.episodes > 1 or options.updates > 1) and not options.train_switch
    ):
        parser.error("Multiple physical episodes or updates require --train-switch")
    if options.paired_training and (not options.train_switch or options.target or options.episodes % 2):
        parser.error("Paired training alternates both requests and needs an even number of episodes per update")
    if options.adapt_heatmap_readout and not (options.train_switch and options.resume):
        parser.error("Heatmap readout adaptation requires --train-switch and --resume")
    if "--scene" not in sys.argv[1:] and not any(
        arg.startswith("--scene=") for arg in sys.argv[1:]
    ):
        sys.argv.extend(("--scene", str(PROJECT / PICKUP_SCENE)))
    if "--envs" not in sys.argv[1:] and not any(
        arg.startswith("--envs=") for arg in sys.argv[1:]
    ):
        sys.argv.extend(("--envs", "1"))
    execute(lambda args: run(args, options))
