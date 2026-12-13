"""Run M4 pickup PPO and native probes on live Isaac Sim replicas."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from m2_layout import LIGHTS, PROJECT, REGISTERED_FIXTURE
from m2_run import execute
from m4_curriculum import DEFAULT_WEIGHTS, SORT_ROUTES, digest, load_pickup_route
from m4_hand_eye import PROFILES as HAND_EYE_PROFILES, pickup_estimator
from m4_physics_profile import PROFILES


SCENE = PROJECT / "MyResults/M2/inner_grip/shaft_11p8/station.usda"


def pickup_case(args, case, translated_route=None):
    if case and (
        not case["eligible"] or case["kind"] != "pick" or case["light"] not in LIGHTS
        or case.get("panel") == "switch" or (translated_route is None and case["layout"] != "observed")
    ):
        raise ValueError("The live pickup runner requires an eligible single-slot fixture case")
    if case and translated_route is None and args.scene.resolve() != SCENE:
        raise ValueError("The scheduled pickup fixture is the registered 11.8 mm station")
    dense = case if case and case["load"] in ("dense", "sparse") else None
    address = case["source"] if case else f"{args.contact_rack or 'A'}/{args.contact_slot or 'F5'}"
    if dense:
        qualification = dense["pickup_qualification"]
        if translated_route is None:
            if args.scene.resolve() != (PROJECT / qualification["scene"]).resolve():
                raise ValueError("The dense pickup qualification names a different USD stage")
            route = load_pickup_route(qualification)
        else:
            route = translated_route
        hold = qualification["hold_seconds"]
    else:
        route_file = args.grip_routes or PROJECT / SORT_ROUTES
        routes = json.loads(route_file.read_text())
        route = next((row for row in routes if f"{row['rack']}/{row['slot']}" == address), None)
        hold = args.hold_seconds
    if route is None or not (route["pick_lift_path"] and route["fine_replay"]["passed"]):
        raise ValueError(f"Live pickup requires a checked grip route for {address}")
    if cousin := route.get("m4_cousin"):
        if cousin["qualification"] == "isolated_geometry_only" and (
            translated_route is None or case["load"] != "sparse"
        ):
            raise ValueError("An isolated grip requires its scheduled single-vial pickup reset")
        if (args.scene.resolve() != PROJECT / cousin["scene"]
                or hashlib.sha256(args.scene.read_bytes()).hexdigest() != cousin["scene_sha256"]):
            raise ValueError(f"The translated pickup was checked on a different USD stage for {address}")
    return case, dense, route, hold


def _translated_pickup_batch(args, options, manifest, cases):
    """Load and recheck the single translated geometry bound to every scheduled replica."""
    from m4_campaign import file_sha256, translated_grid_geometry, translated_grid_route
    from m4_curriculum import RAPP, evidence

    if (manifest["kind"] != "evaluation" or manifest["split"] != "development"
            or not options.probe_actions or options.empirical_camera_age or len(cases) != args.envs):
        raise ValueError("Translated grid geometry supports unperturbed development probes with one case per replica")
    planned = manifest["translated_pickup_geometry"]
    survey = Path(planned["overview_catalog"])
    if args.scene.resolve() != Path(planned["scene"]).resolve() or (
        args.overview_catalog is not None and args.overview_catalog.resolve() != survey
    ):
        raise ValueError("A translated pickup batch must use its planned scene and overview")
    records = evidence()
    optical_digest = file_sha256(PROJECT / RAPP / "slots.csv")
    geometry, census, routes = translated_grid_geometry(Path(planned["geometry_report"]).parent, records, survey, optical_digest)
    if geometry != planned:
        raise ValueError("A pinned translated pickup input changed")
    geometry_sha256 = digest(geometry)
    args.overview_catalog = survey
    batch = []
    for case in cases:
        address = case["source"]
        if not case["eligible"] or case["panel"] != "grid" or case["skill"] != "pick" or case["load"] not in ("dense", "sparse"):
            raise ValueError(f"Case {case['case_id']} is outside the translated pickup grid")
        route = translated_grid_route(routes, census, address, case["load"])
        if (
            (case["layout"], case["xy_mm"]) != (geometry["installation"], geometry["xy_mm"])
            or case["pickup_qualification"] != records["pickup_routes"][address]
            or case["translated_pickup"] != {
                "geometry_sha256": geometry_sha256, "scene_sha256": geometry["scene_sha256"], "route_sha256": digest(route),
            }
        ):
            raise ValueError(f"Case {case['case_id']} does not match its translated geometry and nominal route")
        batch.append(pickup_case(args, case, route))
    return batch


def pickup_batch(args, options):
    from m4_campaign import read_schedule

    if options.case_id:
        manifest = read_schedule(options.case_file)
        translated = "translated_pickup_geometry" in manifest
        lookup = {row["case_id"]: row for row in manifest["cases"]}
        if len(lookup) != len(manifest["cases"]) or set(options.case_id) - lookup.keys():
            raise ValueError("Each probe ID must refer to exactly one case in the schedule")
        selected = [lookup[case_id] for case_id in options.case_id]
        if len(options.case_id) == 1 and not translated:
            [case] = selected
            return [pickup_case(args, case)]
        if len(options.case_id) != args.envs or len(set(options.case_id)) != args.envs or not options.probe_actions:
            raise ValueError("Multi-case probes require one distinct case ID per replica")
        batch = (_translated_pickup_batch(args, options, manifest, selected)
                 if translated else [pickup_case(args, row) for row in selected])
        if len({row[1] is not None for row in batch}) != 1 or len({
            row[0].get("constrain_heatmap_bias", False) for row in batch
        }) != 1:
            raise ValueError("Probe replicas share the stock profile and projection clamp")
        return batch
    if not options.case_file:
        return [pickup_case(args, None)]
    record = json.loads(options.case_file.read_text())
    if "cases" not in record:
        return [pickup_case(args, record)]
    manifest = read_schedule(options.case_file)
    expected_split = "development" if options.probe_actions else "train"
    if (manifest["kind"] != "training" or manifest["split"] != expected_split
            or len(manifest["cases"]) != args.envs):
        raise ValueError(f"A batched run requires one {expected_split} case per replica")
    batch = [pickup_case(args, row) for row in manifest["cases"]]
    if len({row[1] is not None for row in batch}) != 1 or len({
        row[0].get("constrain_heatmap_bias", False) for row in batch
    }) != 1:
        raise ValueError("A training batch shares its stock profile and projection clamp")
    return batch


def cousin_qualification(path, route, *, scene, light):
    """Bind a translated training start to a passing zero-residual native probe."""
    data = path.read_bytes()
    report = json.loads(data)
    if (report["status"] != "lift_verified" or report["actor_sha256"] is not None
            or report["route_sha256"] != digest(route) or Path(report["scene"]).resolve() != scene.resolve()
            or report["translated_installation"] != route["m4_cousin"]
            or report.get("physics_profile") or report["camera_timing"]
            or report["side_light_by_replica"] != [light] or report["loads_by_replica"] != ["authored"]
            or report["effective_heatmap_bias_mm"] != [[0.0, 0.0]]
            or report["backend"] != "PhysX Direct GPU PGS"
            or (report["physics_hz"], report["control_hz"]) != (480, 120)
            or not report["terminal_measures"][0]["success"]):
        raise ValueError("The translated pickup qualification must name the same scene, route, light and stock")
    return hashlib.sha256(data).hexdigest()


def physics_qualification(path, route, scene, *, profile, light):
    data = path.read_bytes()
    report = json.loads(data)
    if (
        report["status"] != "lift_verified" or report["actor_sha256"] is not None or report["envs"] != 1
        or report["scene_sha256"] != hashlib.sha256(scene.read_bytes()).hexdigest()
        or report["route_sha256"] != digest(route) or report["side_light_by_replica"] != [light]
        or report["loads_by_replica"] != ["authored"] or report["effective_heatmap_bias_mm"] != [[0.0, 0.0]]
        or report["camera_timing"]
        or report["physics_profile"]["name"] != profile
        or report["backend"] != "PhysX Direct GPU PGS" or (report["physics_hz"], report["control_hz"]) != (480, 120)
        or not report["initial_state_sha256_by_arm_row"][0] or not report["terminal_measures"][0]["success"]
    ):
        raise ValueError("The physics qualification must pass the same scene, route, light, stock and profile")
    return hashlib.sha256(data).hexdigest()


def hand_eye_qualification(path, route, scene, *, profile, light):
    """Admit training after an exact, unbiased one-lane native scripted pickup."""
    data = path.read_bytes()
    report = json.loads(data)
    if (
        report["status"] != "lift_verified" or report["actor_sha256"] is not None or report["envs"] != 1
        or Path(report["scene"]).resolve() != scene.resolve()
        or report["scene_sha256"] != hashlib.sha256(scene.read_bytes()).hexdigest()
        or report["route_sha256"] != digest(route) or report.get("hand_eye_profile") != profile
        or report["side_light_by_replica"] != [light] or report["loads_by_replica"] != ["authored"]
        or report["effective_heatmap_bias_mm"] != [[0.0, 0.0]] or report["camera_timing"]
        or report.get("physics_profile") or report.get("translated_installation")
        or report["backend"] != "PhysX Direct GPU PGS" or (report["physics_hz"], report["control_hz"]) != (480, 120)
        or not report["initial_state_sha256_by_arm_row"][0] or not report["terminal_measures"][0]["success"]
    ):
        raise ValueError("The hand-eye qualification must pass the exact estimator profile in a live scripted pickup")
    return hashlib.sha256(data).hexdigest()


def run(args, options):
    import torch

    from m2_native import ParallelStation
    from m2_physics import GpuCapacityMonitor
    from m4_live import LivePickup, PICK_OBSERVATION_DIM
    from m4_observation import M4Wrist
    from m4_physics_profile import apply_profile
    from m4_ppo import PPOConfig, PPOTrainer
    from simulation.lighting import apply_light_scale
    from simulation.results import write_json

    started = time.perf_counter()
    schedule_file_sha256 = (
        hashlib.sha256(options.case_file.read_bytes()).hexdigest() if options.case_id else None
    )
    rows = pickup_batch(args, options)
    first_case, first_dense, first_route, first_hold = rows[0]
    cousin = first_route.get("m4_cousin")
    if options.physics_profile and (cousin or args.scene.resolve() != SCENE):
        raise ValueError("The pickup physics profiles use the registered nominal fixture")
    qualification_sha256 = None
    if cousin and options.probe_actions is None:
        if options.cousin_qualification is None:
            raise ValueError("Supply the passing native probe for this translated pickup before training")
        qualification_sha256 = cousin_qualification(options.cousin_qualification, first_route,
                                                     scene=args.scene, light=options.side_light)
    elif options.cousin_qualification is not None:
        raise ValueError("A translated pickup qualification applies to translated training starts")
    physics_qualification_sha256 = None
    if options.physics_profile not in (None, "nominal") and options.probe_actions is None:
        physics_qualification_sha256 = physics_qualification(
            options.physics_qualification, first_route, args.scene, profile=options.physics_profile,
            light=options.side_light,
        )
    hand_eye = hand_eye_qualification_sha256 = None
    if options.hand_eye_profile is not None:
        if cousin or args.scene.resolve() != SCENE:
            raise ValueError("The hand-eye profile uses the registered nominal pickup fixture")
        hand_eye = pickup_estimator(options.hand_eye_profile)
        overview = args.overview_catalog or REGISTERED_FIXTURE / "overviews/station.json"
        hand_eye.update(overview_catalog_sha256=hashlib.sha256(overview.read_bytes()).hexdigest(),
                        render_scale=args.render_scale, hold_seconds=first_hold)
        if options.probe_actions is None:
            hand_eye_qualification_sha256 = hand_eye_qualification(
                options.hand_eye_qualification, first_route, args.scene, profile=hand_eye, light=options.side_light,
            )
    case = first_case if len(rows) == 1 else None
    seed = case.get("seed", options.seed) if case else options.seed
    if len(rows) == 1:
        dense, route, hold = first_dense, first_route, first_hold
        bias = case["heatmap_bias_mm"] if case else options.bias_mm
        lights = [case["light"] if case else options.side_light] * args.envs
    else:
        dense = [row[1] for row in rows] if first_dense else None
        route = [row[2] for row in rows]
        hold = [row[3] for row in rows]
        bias = [row[0]["heatmap_bias_mm"] for row in rows]
        lights = [row[0]["light"] for row in rows]
    actor_hash = hashlib.sha256(options.actor.read_bytes()).hexdigest() if options.actor else None
    for row, *_ in rows:
        if row is None:
            continue
        if row.get("actor_sha256") and row["actor_sha256"] != actor_hash:
            raise ValueError("The actor differs from the evaluation schedule")
        if row.get("controller") == "policy" and actor_hash is None:
            raise ValueError("Policy evaluation requires an actor")
        if row.get("controller") == "scripted" and actor_hash is not None:
            raise ValueError("The matched scripted case uses zero residual")
        if row.get("panel") and options.probe_actions is None:
            raise ValueError("The evaluation schedule cannot supply PPO training starts")
    weights = json.loads(options.revision.read_text())["reward_weights"] if options.revision else DEFAULT_WEIGHTS
    station = ParallelStation(
        args.scene, args.envs, gpu_pgs=True, local_stock=dense is not None, replica_spacing=10.0,
    )
    profile = apply_profile(station, options.physics_profile) if options.physics_profile else None
    if any(light != "reference" for light in lights):
        for lane, light in enumerate(lights):
            apply_light_scale(station.world.stage, 1.0, LIGHTS[light], root=f"/World/envs/env_{lane}")
    capacity = GpuCapacityMonitor(station.world.stage)
    sensor = M4Wrist(station, scale=args.render_scale,
                     estimator_flange_from_optical=hand_eye["estimator_flange_from_color_optical"] if hand_eye else None)
    try:
        env = LivePickup(station, sensor, route, hold_seconds=hold, reward_weights=weights, dense_case=dense)
        camera_timing = None
        if options.empirical_camera_age:
            from m4_sensor_timing import SUMMARY_PATH, sample_timing

            observed_timing = json.loads(SUMMARY_PATH.read_text())
            timing_cases = [row[0] for row in rows] if len(rows) > 1 else [case] * args.envs
            samples = [
                sample_timing(
                    observed_timing, seed=seed,
                    case_id=digest([row.get("pair_id", row["case_id"]) if row else "manual", lane]),
                )
                for lane, row in enumerate(timing_cases)
            ]
            effective = env.configure_camera_age([row["frame_age_ms"] for row in samples])
            camera_timing = {"samples_by_replica": samples, "effective_age_ms_by_replica": effective}
        registration = env.register(
            bias, constrain=bool(first_case and first_case.get("constrain_heatmap_bias")), light=lights,
            survey_catalog=args.overview_catalog,
        )
        address = env.orders[0]
        print("M4 wrist registration", registration, flush=True)
        batch = env.reset()
        if options.capture:
            import cv2

            channels = batch.observation.images[0, 4:].mul(255).byte().cpu().numpy()
            cv2.imwrite(str(args.output / "initial_wrist.png"), channels[:3][::-1].transpose(1, 2, 0))
            cv2.imwrite(str(args.output / "initial_heatmap.png"), channels[3])
        print("M4 pickup ready", {"address": address, "image_shape": list(batch.observation.images.shape),
                                  "device": str(batch.observation.images.device)}, flush=True)
        if options.probe_actions is not None:
            initial_states = env.initial_state_digests()
            records = [None] * args.envs
            action = torch.zeros(args.envs, 5, device=station.device)
            actor = torch.jit.load(str(options.actor), map_location=station.device).eval() if options.actor else None
            with torch.inference_mode():
                for step in range(options.probe_actions):
                    if actor is not None:
                        action = actor(*batch.observation)
                    transition = env.step(action)
                    batch = transition.batch
                    for index in transition.terminated.nonzero().flatten().tolist():
                        if records[index] is None:
                            records[index] = {
                                key: values[index].tolist() for key, values in env.last_measure.items()
                            }
                    if transition.terminated.all():
                        break
            complete = all(row is not None for row in records)
            verified = complete and all(row["success"] for row in records)
            status = "lift_verified" if verified else ("lift_failed" if complete else "probe_cutoff")
            stats = {"actions": step + 1, "terminal_measures": records,
                     "initial_state_sha256_by_arm_row": initial_states}
        else:
            trainer = (
                PPOTrainer.load(options.resume, station.device)
                if options.resume
                else PPOTrainer(PICK_OBSERVATION_DIM, station.device, PPOConfig(epochs=options.epochs), seed)
            )
            for _ in range(options.updates):
                batch, rollout = trainer.collect(env, batch, options.steps)
                stats = trainer.update(rollout)
                stats.update(completed_rollouts=env.completed_rollouts.tolist(),
                             successful_rollouts=env.successful_rollouts.tolist())
                print("M4 PPO update", stats, flush=True)
                write_json(args.output / f"update_{trainer.updates:06d}.json", stats)
                trainer.save(args.output / f"checkpoint_{trainer.updates:06d}.pt")
            trainer.export_actor(args.output / "candidate_actor.pt")
            status = "development_update"
        capacity.sample()
        report = {
            "status": status, "source": address, "scene": station.scene,
            "scene_sha256": hashlib.sha256(Path(station.scene).read_bytes()).hexdigest(),
            "route_sha256": digest(route), "case_id": case["case_id"] if case else None,
            "sources_by_arm_row": env.orders,
            "loads_by_replica": [
                row.get("load", "authored") if row else "authored" for row, *_ in rows
            ] if len(rows) > 1 else [case["load"] if case else "authored"] * args.envs,
            "backend": "PhysX Direct GPU PGS", "gpu": torch.cuda.get_device_name(),
            "envs": args.envs, "physics_hz": station.hz, "control_hz": station.control_hz,
            "reward_weights": weights, "seed": seed, "bias_mm": bias,
            "effective_heatmap_bias_mm": env.effective_bias_mm,
            "side_light_by_replica": lights,
            "camera_timing": camera_timing,
            "physics_profile": profile, "physics_qualification_sha256": physics_qualification_sha256,
            "elapsed_wall_s": time.perf_counter() - started, "gpu_buffers": capacity.buffers,
            "registration": registration, **stats,
            "actor_sha256": actor_hash,
            "translated_installation": cousin,
            "cousin_qualification_sha256": qualification_sha256,
            "input_checkpoint_sha256": hashlib.sha256(options.resume.read_bytes()).hexdigest() if options.resume else None,
            "last_pickup_measurement": {key: value.tolist() for key, value in env.last_measure.items()},
        }
        arm_lanes = station.arm_lanes["primary"].tolist()
        if schedule_file_sha256 is not None and options.probe_actions and len(rows) == args.envs:
            report["case_schedule_file_sha256"] = schedule_file_sha256
            report["render_scale"] = args.render_scale
            report["scheduled_cases_by_arm_row"] = [
                {"case_id": rows[lane][0]["case_id"], "replica": lane,
                 "route_sha256": digest(rows[lane][2]), "hold_seconds": rows[lane][3]}
                for lane in arm_lanes
            ]
        translated_receipts = None
        if first_case and "translated_pickup" in first_case:
            from m4_campaign import translated_pickup_receipt

            translated_receipts = [
                translated_pickup_receipt(rows[lane][0]) | {
                    "scene_sha256": report["scene_sha256"],
                    "route_sha256": digest(rows[lane][2]),
                    "light": report["side_light_by_replica"][lane],
                    "load": report["loads_by_replica"][lane],
                }
                for lane in arm_lanes
            ]
            report["translated_pickup_by_arm_row"] = translated_receipts
        if hand_eye is not None:
            hand_eye["estimator_flange_from_color_optical"] = sensor.vision.flange_from_camera.tolist()
            report["hand_eye_profile"] = hand_eye
            report["hand_eye_qualification_sha256"] = hand_eye_qualification_sha256
        report_path = args.output / "report.json"
        write_json(report_path, report)
        if options.probe_actions and first_case and len(rows) == args.envs:
            report_sha256 = hashlib.sha256(report_path.read_bytes()).hexdigest()
            outcomes = []
            for index, lane in enumerate(arm_lanes):
                measure = records[index]
                if measure is None:
                    continue
                reason = None if measure["success"] else (
                    "neighbor cleared its cell" if measure["wrong_vial"]
                    else "target did not sustain opposed pad contact above the cell"
                )
                outcome = {
                    "case_id": rows[lane][0]["case_id"], "success": measure["success"],
                    "split": rows[lane][0]["split"],
                    "address": env.orders[index], "phase": "pickup", "reason": reason,
                    "initial_state_sha256": initial_states[index],
                    "effective_heatmap_bias_mm": env.effective_bias_mm[index], "actor_sha256": actor_hash,
                    "backend": report["backend"], "physics_hz": station.hz, "control_hz": station.control_hz,
                    "measurement": measure, "native_report_sha256": report_sha256,
                }
                if translated_receipts is not None:
                    outcome["translated_pickup"] = translated_receipts[index]
                outcomes.append(outcome)
            if args.envs == 1 and outcomes:
                write_json(args.output / "case_result.json", outcomes[0])
            elif outcomes:
                write_json(args.output / "case_results.json", outcomes)
        print("M4 rollout result", report, flush=True)
    finally:
        sensor.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--steps", type=int, default=32, help="Policy decisions per PPO update")
    parser.add_argument("--updates", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bias-mm", nargs=2, type=float, default=[0.0, 0.0])
    parser.add_argument("--side-light", choices=tuple(LIGHTS), default="reference")
    parser.add_argument("--empirical-camera-age", action="store_true",
                        help="Sample recorded image age and capture on the corresponding control tick")
    parser.add_argument("--revision", type=Path)
    parser.add_argument("--cousin-qualification", type=Path,
                        help="Passing zero-residual report for a translated pickup training start")
    parser.add_argument("--physics-profile", choices=PROFILES, help="Test one pickup PD or finger friction factor")
    parser.add_argument("--physics-qualification", type=Path,
                        help="Passing zero-residual pickup report for the selected physics profile")
    parser.add_argument("--hand-eye-profile", choices=HAND_EYE_PROFILES,
                        help="Use one archived synthetic camera-axis residual in the development estimator")
    parser.add_argument("--hand-eye-qualification", type=Path,
                        help="Passing zero-residual live pickup report for the selected hand-eye profile")
    parser.add_argument("--case-file", type=Path, help="A pickup schedule or individual case JSON")
    parser.add_argument("--case-id", action="append", help="Case ID from --case-file, repeat for batched probes")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--actor", type=Path, help="Use an exported actor during a bounded probe")
    parser.add_argument("--capture", action="store_true", help="Save the first policy crop and heatmap")
    parser.add_argument("--probe-actions", type=int, help="Run a bounded zero-residual pickup control")
    options, sys.argv[1:] = parser.parse_known_args()
    if min(options.steps, options.updates, options.epochs) < 1 or (
        options.probe_actions is not None and options.probe_actions < 1
    ):
        parser.error("PPO and probe lengths must be positive")
    if (options.actor and not options.probe_actions) or (options.resume and options.probe_actions):
        parser.error("Use --actor with --probe-actions or --resume for training")
    if options.case_id and not options.case_file:
        parser.error("Select a case from a schedule with --case-id and --case-file")
    if options.physics_profile and (
        options.case_file or options.cousin_qualification or options.empirical_camera_age or any(options.bias_mm)
    ):
        parser.error("Test a physics profile with an authored pickup and zero heatmap offset")
    perturbing = options.physics_profile not in (None, "nominal")
    if bool(options.physics_qualification) != (perturbing and options.probe_actions is None):
        parser.error("Use a passing physics qualification when training a perturbed pickup")
    if options.hand_eye_profile and (options.case_file or options.physics_profile or options.cousin_qualification
                                     or options.empirical_camera_age or any(options.bias_mm)):
        parser.error("Test one estimator residual on an authored pickup with zero heatmap offset.")
    if bool(options.hand_eye_qualification) != (options.hand_eye_profile is not None and options.probe_actions is None):
        parser.error("Use a passing hand-eye qualification when training a perturbed estimator.")
    if "--scene" not in sys.argv[1:] and not any(s.startswith("--scene=") for s in sys.argv[1:]):
        sys.argv.extend(("--scene", str(SCENE)))
    execute(lambda args: run(args, options))
