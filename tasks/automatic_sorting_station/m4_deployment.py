"""Freeze the M4 actor pair for sealed evaluation and verify its evidence."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path

from m2_layout import GEOMETRY, PROJECT
from m4_campaign import read_results, read_schedule
from m4_curriculum import M3, SORT_ROUTES, digest, evidence
from m4_evaluate import (
    _paired,
    acceptance_facts,
    case_actors,
    summarize,
    validate_sealed_coverage,
)
from m4_stock_grid import check_binding, is_stock_case
from m4_stock_grid import verify_results as verify_stock_results
from simulation.config import QR_DECODER

SCHEMA = "m4_deployment_v1"
STATION = Path(__file__).resolve().parent
SCENE = PROJECT / "MyResults/M2/inner_grip/shaft_11p8/station.usda"
LOADED_SPARE = PROJECT / "MyResults/M4/exchange_geometry/six_vials/spare_route.json"
ACTORS = {skill: f"{skill}_actor.pt" for skill in ("pick", "place")}
PREPROCESSOR = (
    "m2_observation.py", "m4_observation.py", "m4_residual.py", "m4_wrist_replay.py",
    "perception/center_marker.py", "perception/vision.py", "station_geometry.py", "station_skills.py",
)
EXCHANGE_SORT_ROUTES = {
    f"exchange_{load}_sort_route.json": PROJECT / "MyResults/M4/exchange_geometry" / load / "sort_route.json"
    for load in ("empty", "six_vials")
}
FILES = {*ACTORS.values(), *PREPROCESSOR, "calibration.json", "control.json", "HANDOVER.md",
         "grip_routes.json", "exchange_route.json", *EXCHANGE_SORT_ROUTES}

HANDOVER = """# M4 operator handover

{status}

The JSON manifest binds the actors, calibration, reference routes and source files. Physical validation remains pending and is operator-run.

## Policy interface

Load `pick_actor.pt` and `place_actor.pt` with `torch.jit.load`. Use `ActorObservation` from `m4_observation.py` with the commissioned D435 intrinsics, flange-to-optical transform and a fresh rack registration. Register the center ID 4 marker from a stationary survey and pair each image with the measured joint sample used to compute the flange transform. Use the measured flange convention and registry expressed in the same world frame.

Use the work order to set the source cell for pickup and the empty destination cell after the EW-3200 returns a fresh matching code. Project the calibrated cap or slot mouth into the live wrist crop. Reset the image and encoder histories at the phase transition. Call the actor with images, feedback history and normalized pixel error returned by `ActorObservation`. Use the `visible` flag to gate the requested correction. The state-matched scripted reference supplies zero residual.

## Offline rehearsal

Run `python m4_wrist_replay.py /path/to/wrist --output replay.json` inside this folder using NumPy, SciPy, OpenCV with ArUco and PyTorch. The input is the wrist folder from a development sort recorded with `--m4-record-observations`. It contains a stationary survey and one RGB frame per local decision, each paired with the encoder sample at the same simulation tick. The replay reconstructs the rack pose from the survey and computes filtered policy residuals.

Frames with `nominal_rad_m` (six nominal joint angles and one jaw command), `jaw_bounds_m` (close and entry commands) and `adjust_jaw` also produce a joint and jaw preview before collision checks. These inputs come from the scripted route. They do not enter the neural network. The preview covers decision ticks at 30 Hz. The live controller reapplies each residual to the current nominal motion at 120 Hz and can reject a candidate that intersects the scene. Keep all three fields absent for observation-only recordings.

Record the last target actually issued by the 120 Hz controller after any collision fallback in `previous_target_rad`. Initialize it to the checked pregrasp on pickup and the measured joints on entry to placement. The decision log alone cannot recover this signal. Keep the phase boundaries, exposure and encoder timestamps and their clock conversion. Simulation tick continuity alone cannot verify physical synchronization. The replay cannot drive a robot, check collisions, confirm a fresh scan or authorize release. Commission the base frame, joint axes, hand-eye transform and common camera and encoder time base independently on the physical station.

## Motion and physical checks

The normalized action is a bounded correction to the registered motion. Apply the limits and filtering in `control.json` using the same local flange axes. The commissioned motion supervisor owns joint and collision checks, grip preservation and the release command. The EW-3200 and inventory transaction follow the existing station controller. Commit inventory only after supported seating persists through withdrawal.

The simulator supplies live vial-to-flange and dock transforms while planning the M3 alignment and final placement. Before operating the physical station, commission corresponding measured vial and fixture poses and establish reliable support and retention feedback. The box-exchange reference also uses measured box pose, contact load and hinge angle. Commission the lifting handle and those observations before attempting a loaded exchange. The simulation reference demonstrated the empty and six-vial configurations on the documented route.

Use the existing station workflow for operator-held stops, barcode mismatch, reobservation and inventory reconciliation. Review the sealed simulation results and verify the real wrist, joint, scanner and command timing on the station before an operator starts a physical validation.
"""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files(inputs):
    for path, expected in inputs.items():
        if _file_sha(path) != expected:
            raise ValueError(f"A pinned M4 input changed: {path}")


def _json(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _actor_contract(actors):
    import torch

    inputs = torch.zeros((2, 8, 160, 160)), torch.zeros((2, 4, 21)), torch.zeros((2, 2))
    with torch.inference_mode():
        for name in ACTORS.values():
            actor = torch.jit.load(io.BytesIO(actors[name]), map_location="cpu").eval()
            sample = actor(*inputs)
            if sample.shape != (2, 5) or not (sample.abs() <= 1.0).all() or list(actor.parameters()):
                raise ValueError(f"Invalid frozen actor interface in {name}")
    return torch.__version__


def _sealed_schedule(path, candidate):
    schedule = read_schedule(path)
    if schedule["kind"] != "evaluation" or schedule["split"] != "sealed" or schedule["candidate"] != candidate:
        raise ValueError("The sealed evaluation schedule must pin the exact exported actor pair")
    records = evidence()
    validate_sealed_coverage(schedule, records)
    checked = set()
    for row in schedule["cases"]:
        if row["controller"] == "policy":
            expected = case_actors(row, candidate)
            if row["actor_sha256"] != expected:
                raise ValueError(f"Candidate hash differs for sealed case {row['case_id']}")
        if row["eligible"] and is_stock_case(row):
            key = (row["layout"], row["light"], row["load"], row["target"], digest(row["qualification"]))
            if key not in checked:
                check_binding(row, records)
                checked.add(key)
    return schedule


def _calibration(scene):
    from m2_layout import overview_catalog, vision_geometry
    from m2_physics import CONTROL_HZ, PHYSICS_HZ
    from m2_retention import MIN_FINGER_NORMAL_N
    from m4_live import CONTROL_TICKS_PER_ACTION
    from m4_residual import FILTER_ALPHA, MAX_JACOBIAN_CONDITION, MAX_JOINT_DELTA_RAD, PickupResidual
    from motion import Piper
    from perception.center_marker import CENTER_IN_RACK, CORNERS_XY
    from perception.vision import WristVision
    from pxr import Ar, Usd

    stage = Usd.Stage.Open(str(scene.resolve()))
    authored = vision_geometry(stage)
    model = Piper(stage)
    vision = WristVision(authored)
    public = {
        "d435": authored["d435"] | {"sdk_flange_from_color_optical": vision.flange_from_camera.tolist()},
        "rack": vision.rack,
        "registration": {
            "marker_id": 4,
            "marker_center_in_rack_m": CENTER_IN_RACK.tolist(),
            "marker_corner_signs_in_detection_order": CORNERS_XY.tolist(),
            "max_reprojection_rms_px": 1.0,
            "reference_survey_joints_rad": [row["q"] for row in overview_catalog(scene, None)
                                           if row["light"] == "reference" and row["passed"]
                                           and row["visible_slots"] == 200],
        },
        "gripper_closed_pad_gap_m": model.closed_gap,
        "joint_order": model.arm_names,
        "joint_limits_rad": model.limits.tolist(),
        "kinematics": {
            "world_from_base": model.world_from_base.tolist(),
            "end_from_flange": model.end_from_flange.tolist(),
            "arm": [{key: getattr(joint, key).tolist() for key in
                     ("parent_from_joint", "joint_from_child", "axis")} for joint in model.arm],
        },
        "application_tcp_offset_m": authored["robot"]["tcp_offset_m"],
    }
    control = {
        "simulation_physics_hz": PHYSICS_HZ,
        "joint_command_hz": CONTROL_HZ,
        "actor_hz": CONTROL_HZ // CONTROL_TICKS_PER_ACTION,
        "inputs": {
            "images": {"shape": [8, 160, 160], "layout": "oldest RGBH followed by current RGBH",
                       "range": [0, 1], "heatmap_sigma_px": 10.0,
                       "teach_pixel_uv": {"pick": [339, 336], "place": [338, 317]}},
            "feedback": {"shape": [4, 21], "oldest_first": True,
                         "fields": ["q_rad:6", "dq_rad_s:6", "q_target_minus_q_rad:6", "lag_xy_m:2", "aperture_m:1"]},
            "pixel_error": {"shape": [2], "units": "fraction of crop side"},
        },
        "action": {"fields": ["flange_x_m", "flange_y_m", "flange_z_m", "flange_yaw_rad", "aperture_m"],
                   "network_range": [-1, 1], "limits": PickupResidual(model, "cpu", 1).scale.tolist(),
                   "filter_alpha": FILTER_ALPHA, "jaw_adjustment_phase": "pickup approach before squeeze",
                   "invisible_target_residual": [0, 0, 0, 0, 0]},
        "guards": {"max_jacobian_condition": MAX_JACOBIAN_CONDITION, "max_residual_joint_delta_rad": MAX_JOINT_DELTA_RAD,
                   "simulation_min_opposed_pad_normal_n": MIN_FINGER_NORMAL_N},
    }
    # USDZ layers refer to archive members. Pin the complete backing archive.
    layers = sorted({
        Path(Ar.SplitPackageRelativePathOuter(layer.realPath)[0] if Ar.IsPackageRelativePath(layer.realPath)
             else layer.realPath)
        for layer in stage.GetUsedLayers() if layer.realPath
    })
    return public, control, {str(path): _file_sha(path) for path in layers}


def _package(args, *, review):
    actors = {ACTORS[skill]: path.read_bytes()
              for skill, path in (("pick", args.pick_actor), ("place", args.place_actor))}
    candidate = {skill: _sha(actors[name]) for skill, name in ACTORS.items()}
    schedule = _sealed_schedule(args.sealed_schedule, candidate)
    blocked = sum(not row["eligible"] for row in schedule["cases"])
    if not review and blocked:
        raise ValueError(f"Resolve blocked cases before freezing the complete sealed evaluation ({blocked} blocked)")
    selection = args.development_report.read_bytes()
    development = json.loads(selection)
    if (development["split"] != "development" or development["candidate"] != candidate
            or not any(panel.get("run", 0) for panel in development["case_counts"].values())):
        raise ValueError("Development selection requires measured cases for the exact actor pair")
    torch_version = _actor_contract(actors)
    calibration, control, layers = _calibration(args.scene)
    status = (
        f"Development review only. The draft has {blocked} blocked cases. This package cannot start a sealed evaluation. "
        "The six-vial simulation references share the same route. The original spare command in "
        "`development_six_vial_spare.json` is 22 mm. The centered spare command in "
        "`development_centered_spare.json` is 25.2 mm. Both keep the old box at 22 mm. "
        "They require a commissioned handle and measured box feedback. Keep the nominal exchange route for empty boxes."
        if review else
        "This bundle freezes the two candidate actors for one sealed simulation evaluation. "
        "A separate sealed report records the simulation outcome."
    )
    files = actors | {name: (STATION / name).read_bytes() for name in PREPROCESSOR} | {
        "calibration.json": _json(calibration),
        "control.json": _json(control),
        "grip_routes.json": (PROJECT / SORT_ROUTES).read_bytes(),
        "exchange_route.json": (PROJECT / M3 / "rack_b_route.json").read_bytes(),
        "HANDOVER.md": HANDOVER.format(status=status).encode(),
    } | {name: path.read_bytes() for name, path in EXCHANGE_SORT_ROUTES.items()}
    if review:
        from m3_box_setup import CENTERED_SPARE_CLOSE_M

        files["development_six_vial_spare.json"] = LOADED_SPARE.read_bytes()
        centered = LOADED_SPARE.with_name("spare_centered.json").read_bytes()
        original = json.loads(files["development_six_vial_spare.json"])
        if json.loads(centered) != original | {"spare_close_m": CENTERED_SPARE_CLOSE_M}:
            raise ValueError("The centered spare grip must preserve the checked six-vial route")
        files["development_centered_spare.json"] = centered
    sources = {name: _file_sha(STATION / name) for name in (
        "m4_ppo.py", "m4_live.py", "m4_chain_train.py", "m4_sort_policy.py", "m2_sort.py",
        "m2_cycle.py", "m3_exchange.py", "m4_evaluate.py", "m4_campaign.py", "m4_chain_campaign.py",
        "m4_deployment.py", "m4_chain_recipe.py",
        "m4_switch.py", "m4_switch_run.py", "m4_switch_plan.py", "m4_switch_audit.py",
        "m4_place_switch.py", "m4_place_transfer.py", "m4_stock_grid.py",
        "m4_inventory.py", "m4_place_inventory.py", "m4_exchange_route.py", "m4_sensor_timing.py", "m4_train.py",
        "m4_hand_eye.py", "m4_pick_cousin.py", "m4_sort_route.py",
        "m4_curriculum.py", "m4_physics_profile.py", "m2_native.py", "m2_tiled.py", "m2_run.py", "m2_physics.py",
        "motion.py", "piper_eaik.py", "transfer_monitor.py",
        "m2_pick.py", "m2_layout.py", "m2_jaw.py", "m2_retention.py", "m2_seated_height.py",
        "m2_slot_faces.py", "m2_sort_contacts.py", "m2_sort_batch.py", "m2_target_check.py",
        "m3_box_setup.py", "m3_exchange_plan.py", "lid_sweep.py", "box_vision.py",
        "simulation/cameras.py", "simulation/config.py", "simulation/scene.py",
        "simulation/lighting.py", "simulation/results.py",
        "run_m1.sh", "run_m2.sh", *PREPROCESSOR,
    )}
    sources[os.path.relpath(QR_DECODER, STATION)] = _file_sha(QR_DECODER)
    manifest = {
        "schema": "m4_development_review_v1" if review else SCHEMA,
        "status": "development_review_only" if review else "frozen_for_sealed_evaluation",
        "candidate": candidate,
        "development_report_sha256": _sha(selection),
        "sealed_schedule_sha256": schedule["schedule_sha256"],
        "sealed_manifest_sha256": _file_sha(args.sealed_schedule),
        "review_file_sha256" if review else "frozen_file_sha256": {name: _sha(data) for name, data in files.items()},
        "reference_scene_layers_sha256": layers,
        "reference_camera_source_sha256": _file_sha(GEOMETRY),
        "reference_implementation_sha256": sources,
        "export_runtime_torch": str(torch_version),
        "physical_validation": "pending_operator",
    }
    if review:
        manifest["blocked_cases"] = blocked
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        (args.output / name).parent.mkdir(exist_ok=True)
        (args.output / name).write_bytes(data)
    (args.output / "manifest.json").write_bytes(_json(manifest))
    return manifest


def freeze(args):
    return _package(args, review=False)


def prepare_review(args):
    return _package(args, review=True)


def verified_bundle(bundle):
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    if manifest["schema"] != SCHEMA or manifest["status"] != "frozen_for_sealed_evaluation":
        raise ValueError("Only a frozen M4 deployment bundle can enter sealed evaluation")
    files = manifest["frozen_file_sha256"]
    if set(files) != FILES:
        raise ValueError("Invalid M4 deployment bundle manifest")
    for name, expected in files.items():
        if _file_sha(bundle / name) != expected:
            raise ValueError(f"Frozen file hash mismatch for {name}")
    candidate = {skill: files[name] for skill, name in ACTORS.items()}
    if candidate != manifest["candidate"]:
        raise ValueError("Frozen actor hashes differ from the candidate receipt")
    return manifest


def verified_seal(bundle, schedule_path, manifest):
    schedule = _sealed_schedule(schedule_path, manifest["candidate"])
    if (_file_sha(schedule_path) != manifest["sealed_manifest_sha256"]
            or schedule["schedule_sha256"] != manifest["sealed_schedule_sha256"]):
        raise ValueError("The sealed schedule differs from the one pinned at freeze")
    if any(not case["eligible"] for case in schedule["cases"]):
        raise ValueError("The frozen sealed schedule contains blocked cases")
    references = {
        **{(STATION / name).resolve(): expected
           for name, expected in manifest["reference_implementation_sha256"].items()},
        **{Path(name).resolve(): expected for name, expected in manifest["reference_scene_layers_sha256"].items()},
        GEOMETRY.resolve(): manifest["reference_camera_source_sha256"],
    }
    routes = {
        "grip_routes.json": PROJECT / SORT_ROUTES,
        "exchange_route.json": PROJECT / M3 / "rack_b_route.json",
        **EXCHANGE_SORT_ROUTES,
    }
    references.update({path.resolve(): manifest["frozen_file_sha256"][name] for name, path in routes.items()})
    verify_files(references)
    inputs = {
        **references,
        **{(PROJECT / name).resolve(): expected for name, expected in schedule["inputs"].items()},
        schedule_path.resolve(): manifest["sealed_manifest_sha256"],
        **{(bundle / name).resolve(): expected for name, expected in manifest["frozen_file_sha256"].items()},
    }
    return schedule, inputs


def _sealed_acceptance(schedule, summary, outcomes, coverage):
    alpha = schedule["chain_significance_alpha"]
    evidence = acceptance_facts(summary, chain_alpha=alpha)
    loads = ("empty-box", "six-vial-box")
    exchange_panels = [evidence["continuous_policy_against_scripted"][load] for load in loads]
    complete = all(panel["complete"] for panel in exchange_panels)
    pooled = {
        "loads": list(loads),
        "complete": complete,
        "pairs": sum(panel["pairs"] for panel in exchange_panels),
        "significant_policy_improvement": None,
    }
    if complete:
        measured = {row["case_id"]: row["success"] for row in outcomes}
        verdicts = {"scripted": {}, "policy": {}}
        for row in schedule["cases"]:
            if row["panel"] == "chain" and row["load"] in loads:
                verdicts[row["controller"]][row["pair_id"]] = measured[row["case_id"]]
        pairs = sorted(verdicts["scripted"])
        pooled.update(_paired([verdicts["scripted"][pair] for pair in pairs],
                              [verdicts["policy"][pair] for pair in pairs]))
        pooled["significant_policy_improvement"] = (
            pooled["right_minus_left_pp"] > 0.0 and pooled["exact_mcnemar_p"] <= alpha
        )
    evidence["pooled_continuous_sort_exchange"] = pooled
    passed = (
        coverage == "all_cases_reported"
        and all(value is True for value in evidence["adjacent_switch_at_least_95_percent"].values())
        and all(panel["complete"] for panel in evidence["fixed_heatmap_bias_4mm"].values())
        and evidence["grid"]["complete"]
        and pooled["significant_policy_improvement"] is True
    )
    return evidence, passed


def _audit_placement_drift(case, folder, outcome):
    from m4_chain_campaign import _review_sort
    from m4_switch_audit import _audit_scanner

    report = json.loads((folder / "report.json").read_bytes())
    m4 = report["m4"]
    start = m4.get("placement_start_sha256")
    bias = case["heatmap_bias_mm"]
    if (report["mode"] != "continuous" or report.get("checkpoint_prepared_at_reader")
            or Path(report["scene"]).resolve() != SCENE.resolve()
            or (report["backend"], report["physics_hz"], report["control_hz"]) != ("gpu-pgs", 480, 120)
            or any(report[key] != case[key] or outcome[key] != case[key] for key in ("source", "destination"))
            or outcome["load"] != case["load"] or outcome["reset_count"] != 1
            or m4["actors_sha256"] != {"pick": None, "place": case["actor_sha256"]}
            or m4["heatmap_bias_mm"] != bias or outcome["effective_heatmap_bias_mm"] != bias
            or m4["initial_state_sha256"] != outcome["initial_state_sha256"]
            or start != outcome.get("placement_start_sha256")
            or outcome["phase"] != report["phases"][-1]["phase"] or outcome["reason"] != report.get("reason")
            or outcome["success"] is not _review_sort(folder, report)):
        raise ValueError("The native placement drift differs from its scheduled pickup, placement actor or verdict")
    if not start:
        if outcome["success"]:
            raise ValueError("A verified placement drift must record the measured placement start")
        return None
    phases = {row["phase"]: row for row in report["phases"]}
    if not (phases["lift_verified"]["step"] < phases["read_verified"]["step"]
            < phases["return_clear"]["step"] <= phases["insert"]["step"]):
        raise ValueError("The placement start must follow the continuous live pickup and scanner return")
    scan = _audit_scanner(folder, report, phases)
    return start, scan["scanner_code"], scan["scanner_offset_deg"]


def _verify_pickup_results(schedule, paths, outcomes, *, schedule_file_sha256, scene_sha256):
    """Reconcile drift and grid verdicts with the native pickup probe that measured them."""
    cases = {row["case_id"]: row for row in schedule["cases"]
             if row.get("skill") == "pick" and row["panel"] in ("drift", "grid")}
    observed = {row["case_id"]: row for row in outcomes if row["case_id"] in cases}
    if not observed:
        return

    from m2_retention import MIN_FINGER_NORMAL_N

    routes = {f"{row['rack']}/{row['slot']}": digest(row)
              for row in json.loads((PROJECT / SORT_ROUTES).read_bytes())}
    rate = {"backend": "PhysX Direct GPU PGS", "physics_hz": 480, "control_hz": 120}
    audited, drift_configs = set(), {}
    for path in paths:
        if path.name == "case_result.json":
            rows = [json.loads(path.read_bytes())]
        elif path.name == "case_results.json":
            rows = json.loads(path.read_bytes())
        else:
            continue
        records = {row["case_id"]: row for row in rows}
        if not observed.keys() & records.keys():
            continue
        folder = path.parent
        data = (folder / "report.json").read_bytes()
        report = json.loads(data)
        report_sha256 = _sha(data)
        bindings = report.get("scheduled_cases_by_arm_row")
        if not bindings or report.get("case_schedule_file_sha256") != schedule_file_sha256:
            raise ValueError(f"Native pickup lacks ordered replica bindings to the frozen schedule in {folder}")
        if any(row.get("native_report_sha256") != report_sha256 for row in rows):
            raise ValueError(f"Native pickup report bytes differ from their case results in {folder}")
        count = report["envs"]
        measures = report["terminal_measures"]
        lanes = [binding["replica"] for binding in bindings]
        identities = [binding["case_id"] for binding in bindings]
        native_ids = {identity for identity, measure in zip(identities, measures, strict=True)
                      if measure is not None}
        status = ("probe_cutoff" if None in measures else
                  "lift_verified" if all(row["success"] for row in measures) else "lift_failed")
        if (not scene_sha256 or Path(report["scene"]).resolve() != SCENE.resolve()
                or report["scene_sha256"] != scene_sha256
                or any(report[key] != expected for key, expected in rate.items())
                or any(report.get(key) is not None for key in (
                    "camera_timing", "physics_profile", "hand_eye_profile", "translated_installation",
                ))
                or report["status"] != status or report["render_scale"] not in (1, 2)
                or (path.name == "case_result.json") != (count == 1)
                or report["case_id"] != (identities[0] if count == 1 else None)
                or sorted(lanes) != list(range(count)) or len(set(identities)) != count
                or not set(identities) <= cases.keys() or records.keys() != native_ids
                or any(len(report[key]) != count for key in (
                    "loads_by_replica", "side_light_by_replica", "sources_by_arm_row", "registration",
                    "effective_heatmap_bias_mm", "initial_state_sha256_by_arm_row",
                ))):
            raise ValueError(f"Native pickup report differs from the frozen fixture, batch or result file in {folder}")

        for index, binding in enumerate(bindings):
            identity, lane = binding["case_id"], binding["replica"]
            case, measure = cases[identity], measures[index]
            source, load, light = case["source"], case["load"], case["light"]
            bias = case["heatmap_bias_mm"]
            registration = report["registration"][index]
            hold = binding["hold_seconds"]
            qualification = case.get("pickup_qualification")
            route = qualification["route_sha256"] if qualification is not None else routes.get(source)
            if (case["layout"] != "observed" or case["xy_mm"] != [0.0, 0.0]
                    or not route or binding["route_sha256"] != route
                    or (count == 1 and report["route_sha256"] != route)
                    or not math.isfinite(hold) or hold <= 0
                    or (case["panel"] == "grid" and (
                        qualification is None or hold != qualification["hold_seconds"]
                    ))
                    or report["actor_sha256"] != case["actor_sha256"]
                    or report["sources_by_arm_row"][index] != source
                    or report["loads_by_replica"][lane] != load or report["side_light_by_replica"][lane] != light
                    or report["effective_heatmap_bias_mm"][index] != bias
                    or registration["lane"] != index or registration["passed"] is not True):
                raise ValueError(f"Native pickup setup differs from scheduled case {identity}")
            if measure is None:
                continue
            start = report["initial_state_sha256_by_arm_row"][index]
            success, wrong = measure["success"], measure["wrong_vial"]
            reason = None if success else ("neighbor cleared its cell" if wrong else
                                          "target did not sustain opposed pad contact above the cell")
            pads = measure["pad_normal_load_N"]
            opposed = measure["opposed_above_rim_s"]
            if (type(success) is not bool or type(wrong) is not bool or len(pads) != 2
                    or not all(math.isfinite(value) for value in (*pads, opposed))
                    or len(start) != 64 or any(digit not in "0123456789abcdef" for digit in start)
                    or (success and (wrong or measure["above_rim_seen"] is not True
                                     or min(pads) < MIN_FINGER_NORMAL_N or opposed <= 0))
                    or records[identity] != observed.get(identity)
                    or records[identity] != {
                        "case_id": identity, "success": success, "split": case["split"], "address": source,
                        "phase": "pickup", "reason": reason, "initial_state_sha256": start,
                        "effective_heatmap_bias_mm": bias, "actor_sha256": case["actor_sha256"],
                        "measurement": measure, "native_report_sha256": report_sha256, **rate,
                    }):
                raise ValueError(f"Native pickup verdict differs from the measured terminal sample for {identity}")
            if case["panel"] == "drift":
                settings = (hold, report["render_scale"], registration["survey_joint_target_rad"])
                if drift_configs.setdefault(case["pair_id"], settings) != settings:
                    raise ValueError("Matched pickup drift changed the native hold or survey configuration")
            audited.add(identity)
    if audited != observed.keys():
        raise ValueError("Sealed pickup drift and grid tests require their original native case results")


def _verify_placement_results(schedule, paths, outcomes, *, pickup_actor=None):
    """Require the original native evidence for both switches and placement drift."""
    cases = {row["case_id"]: row for row in schedule["cases"]
             if row["panel"] == "switch" or (row["panel"] == "drift" and row["skill"] == "place")}
    observed = {row["case_id"] for row in outcomes if row["case_id"] in cases}
    if not observed:
        return
    from m4_switch_audit import (
        PICKUP_PLAN,
        audit_pickup_case,
        load_pickup_actor,
        verify_pickup_pair,
    )
    from m4_switch_audit import (
        audit_case as audit_switch,
    )

    pickup_plan, actor = None, None
    if any(cases[identity]["skill"] == "pick" for identity in observed):
        pickup_plan = json.loads(PICKUP_PLAN.read_bytes())
        if pickup_actor is not None:
            actor = load_pickup_actor(pickup_actor, schedule["candidate"]["pick"])

    audited, scans, pickup_pairs = set(), {}, {}
    for path in paths:
        if path.name == "case_result.json":
            rows = [json.loads(path.read_bytes())]
        elif path.name == "case_results.jsonl":
            rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
        else:
            continue
        for row in rows:
            identity = row["case_id"]
            if identity not in observed:
                continue
            case = cases[identity]
            if case["skill"] == "pick":
                result = audit_pickup_case(case, path.parent, row, plan=pickup_plan, actor=actor)
                pickup_pairs.setdefault(case["pair_id"], []).append((case, result))
            elif path.name != "case_result.json":
                continue
            elif case["panel"] == "switch":
                audit_switch(case, path.parent, row)
            else:
                scan = _audit_placement_drift(case, path.parent, row)
                if scan is not None:
                    group = case["pair_id"], scan[0]
                    previous = scans.setdefault(group, scan[1:])
                    if previous != scan[1:]:
                        raise ValueError("The matched placement drift runs used different scanner codes or angles")
            audited.add(identity)
    if audited != observed:
        raise ValueError("Sealed switch and placement tests require their original native case results")
    pickup_starts = set()
    for pair in pickup_pairs.values():
        if len(pair) == 2:
            pair_cases, results = zip(*pair, strict=True)
            verify_pickup_pair(pair_cases, results)
            start = results[0]["initial_state_sha256"]
            if start in pickup_starts:
                raise ValueError("Repeated physical pickup starts cannot count as distinct sealed switch pairs")
            pickup_starts.add(start)


def verify(args):
    manifest = verified_bundle(args.bundle)
    candidate = manifest["candidate"]
    result = {"status": "bundle_verified", "candidate": candidate,
              "sealed_schedule_sha256": manifest["sealed_schedule_sha256"],
              "acceptance_passed": False, "physical_validation": "pending_operator"}
    if args.sealed_schedule is None:
        return result
    schedule, _ = verified_seal(args.bundle, args.sealed_schedule, manifest)
    if args.evaluation_report is None:
        return result
    data = args.evaluation_report.read_bytes()
    report = json.loads(data)
    outcomes, result_files = read_results(args.results, schedule)
    from m4_chain_campaign import verify_sealed_chain_results

    verify_sealed_chain_results(schedule, manifest, args.results, outcomes)
    _verify_pickup_results(
        schedule, args.results, outcomes, schedule_file_sha256=manifest["sealed_manifest_sha256"],
        scene_sha256=manifest["reference_scene_layers_sha256"].get(str(SCENE.resolve())),
    )
    _verify_placement_results(schedule, args.results, outcomes, pickup_actor=args.bundle / ACTORS["pick"])
    verify_stock_results(schedule, args.results, outcomes, manifest["sealed_manifest_sha256"])
    summary = summarize(schedule["cases"], outcomes)
    if (report["split"] != "sealed" or report["candidate"] != candidate
            or sorted(result_files.values()) != sorted(report["result_files"].values())
            or any(report[key] != value for key, value in summary.items())):
        raise ValueError("The sealed report does not match the frozen candidate and live outcomes")
    all_cases = len(schedule["cases"]) == len(outcomes)
    paired = all(row["complete"] for panel in ("switch", "drift", "chain") for row in summary[panel].values())
    expected_status = "all_cases_reported" if all_cases and paired else "incomplete"
    if report["status"] != expected_status:
        raise ValueError("The sealed report status differs from its coverage and matched pairs")
    acceptance, passed = _sealed_acceptance(schedule, summary, outcomes, expected_status)
    return result | {"status": "sealed_evidence_verified", "coverage": expected_status,
                     "evaluation_report_sha256": _sha(data),
                     "acceptance_passed": passed, "acceptance_evidence": acceptance}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function, help_text in (
        ("freeze", freeze, "Create a fresh sealed-evaluation candidate package"),
        ("prepare-review", prepare_review, "Export development artifacts for offline review only"),
    ):
        package = commands.add_parser(name, help=help_text)
        package.set_defaults(run=function)
        for flag in ("pick-actor", "place-actor", "development-report", "sealed-schedule", "output"):
            package.add_argument(f"--{flag}", type=Path, required=True)
        package.add_argument("--scene", type=Path, default=SCENE)
    chain_cli = commands.add_parser("run-chain", help="Execute the frozen continuous-chain panel once")
    chain_cli.add_argument("bundle", type=Path)
    chain_cli.add_argument("--sealed-schedule", dest="schedule", type=Path, required=True)
    chain_cli.add_argument("--output", type=Path, required=True)
    chain_cli.add_argument("--gpu", default="0", help="Single CUDA device index or UUID")
    chain_cli.set_defaults(pick_actor=None, place_actor=None, load=None)
    verify_cli = commands.add_parser("verify", help="Verify bundle and sealed evidence hashes")
    verify_cli.set_defaults(run=verify)
    verify_cli.add_argument("bundle", type=Path)
    verify_cli.add_argument("--sealed-schedule", type=Path)
    verify_cli.add_argument("--evaluation-report", type=Path)
    verify_cli.add_argument("--results", type=Path, nargs="+", action="extend", default=[])
    args = parser.parse_args(argv)
    if args.command == "run-chain":
        from m4_chain_campaign import run

        if not args.gpu or "," in args.gpu:
            parser.error("Select one CUDA device per chain campaign")
        raise SystemExit(run(args))
    if args.command == "verify" and (bool(args.evaluation_report) != bool(args.results)
                                     or args.evaluation_report and not args.sealed_schedule):
        parser.error("Verify a sealed report with its original schedule and raw results")
    result = args.run(args)
    print(json.dumps(result if args.command == "verify" else {"bundle": str(args.output), "status": result["status"]}))


if __name__ == "__main__":
    main()
