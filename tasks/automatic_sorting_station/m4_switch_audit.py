"""Audit switch decisions against their native physical and policy input receipts."""

import argparse
import importlib.util
import json
import math
from pathlib import Path

import torch

from m2_layout import SLOTS
from m4_campaign import file_sha256, read_results, read_schedule
from m4_chain_campaign import _review_sort
from m2_retention import MIN_FINGER_NORMAL_N
from m4_curriculum import PICKUP_SCENE, PROJECT, digest
from m4_evaluate import summarize
from m4_place_switch import DEVELOPMENT_PAIR, DEVELOPMENT_STOCK, development_binding
from m4_switch import MAX_BRIDGE_JOINT_STEP_RAD, MAX_BRIDGE_TRANSLATION_STEP_M, choose_bridge, tensor_sha256
from simulation.config import QR_DECODER


PICKUP_PLAN = PROJECT / "MyResults/M4/pick_midpoint_slot_axis.json"
PICKUP_START_MODES = {"fresh_settled_midpoint", "settled_midpoint_after_reset"}
PICKUP_RIGID_VIEWS = {
    "reset_Rack_.*", "reset_Box_A", "reset_Box_B", "reset_Box_ALid", "reset_Box_BLid",
    "reset_SpareBox", "reset_SpareBoxLid",
}
PICKUP_SNAPSHOT_KEYS = {
    "slots", "inputs", "feedback", "physical_start", "approach_joints_rad", "flange", "physics_step",
}
PICKUP_SNAPSHOT_IDENTITY_KEYS = {"case_id", "pair_id", "split", "plan_sha256"}
PICKUP_SHARED_INPUT_KEYS = {"common_inputs_sha256", "measured_inputs"}


def _float_tensors(values, shapes):
    return len(values) == len(shapes) and all(
        isinstance(value, torch.Tensor) and value.shape == shape
        and value.dtype == torch.float32 and bool(torch.isfinite(value).all())
        for value, shape in zip(values, shapes, strict=True)
    )


def _policy_input_hashes(record, pair):
    shapes = ((2, 8, 160, 160), (2, 4, 21), (2, 2))
    if tuple(record["slots"]) != pair or not _float_tensors(record["inputs"], shapes):
        raise ValueError("The switch snapshot does not match the paired actor interface")
    images, history, pixel_error = record["inputs"]
    public = [tensor_sha256(images[i, [0, 1, 2, 4, 5, 6]], history[i], pixel_error[i]) for i in range(2)]
    heatmaps = [tensor_sha256(images[i, [3, 7]]) for i in range(2)]
    if public[0] != public[1] or heatmaps[0] == heatmaps[1]:
        raise ValueError("The switch snapshot must vary only the heatmaps")
    return public[0], heatmaps


def _pickup_input_receipt(record, case, outcome, pair, plan_hash):
    identity = {
        "case_id": case["case_id"], "pair_id": case["pair_id"], "split": case["split"], "plan_sha256": plan_hash,
    }
    keys = set(record)
    declared = PICKUP_SNAPSHOT_IDENTITY_KEYS <= keys
    shared = bool(PICKUP_SHARED_INPUT_KEYS & keys or "common_inputs_sha256" in outcome)
    expected = PICKUP_SNAPSHOT_KEYS | (PICKUP_SNAPSHOT_IDENTITY_KEYS if declared else set())
    if shared:
        expected |= PICKUP_SHARED_INPUT_KEYS
    if keys != expected or (declared and any(record[key] != value for key, value in identity.items())):
        raise ValueError("The pickup switch requires its complete snapshot and planned case identity")
    public, heatmaps = _policy_input_hashes(record, pair)
    if not shared:
        return public, heatmaps, {"declared_snapshot_identity": declared}

    common = record["common_inputs_sha256"]
    if (not declared or case["variant"] != "right" or outcome["start_mode"] != "fresh_settled_midpoint"
            or not isinstance(common, str) or len(common) != 64 or outcome.get("common_inputs_sha256") != common):
        raise ValueError("The shared pickup observation must bind the planned right case to the left snapshot")
    measured_public, measured_heatmaps = _policy_input_hashes(
        {"slots": record["slots"], "inputs": record["measured_inputs"]}, pair,
    )
    _, history, pixel = record["inputs"]
    _, measured_history, measured_pixel = record["measured_inputs"]
    if (heatmaps != measured_heatmaps or not torch.equal(history, measured_history)
            or not torch.equal(pixel, measured_pixel)):
        raise ValueError("A shared pickup observation may replace only the RGB channels")
    return public, heatmaps, {
        "declared_snapshot_identity": True,
        "common_inputs_sha256": common,
        "measured_public_without_heatmap_sha256": measured_public,
    }


def _pickup_physical_digest(physical, stock_count):
    arms, bodies = physical["arms"], physical["rigid_bodies"]
    if (set(physical) != {"arms", "rigid_bodies"} or set(arms) != {"primary", "opposite"}
            or bodies.keys() != PICKUP_RIGID_VIEWS):
        raise ValueError("The pickup switch snapshot omits a registered arm or rigid-body view")
    for feedback in arms.values():
        if not _float_tensors(feedback, ((1, 9), (1, 9))):
            raise ValueError("The pickup switch snapshot has invalid full arm feedback")
    for name, samples in bodies.items():
        count = stock_count if name == "reset_Rack_.*" else 1
        if not _float_tensors(samples, ((count, 3), (count, 4), (count, 6))):
            raise ValueError(f"The pickup switch snapshot has invalid rigid-body feedback for {name}")
    return {kind: {name: tensor_sha256(*samples) for name, samples in views.items()}
            for kind, views in physical.items()}


def _audit_pickup_verdict(outcome, pair, branch):
    if branch is None:
        if (outcome["success"] is not False or outcome["selected_address"] is not None
                or outcome["reason"] != "No forward lateral branch"
                or "pickup" in outcome or "vial_measurements" in outcome):
            raise ValueError("A pickup with no lateral branch cannot have a physical selection")
        return
    pickup, measured = outcome["pickup"], outcome["vial_measurements"]
    if (set(measured) != set(pair) or type(pickup["success"]) is not bool
            or type(pickup["wrong_vial"]) is not bool or not math.isfinite(pickup["lift_mm"])):
        raise ValueError("The pickup switch has invalid per-vial contact evidence")
    held = []
    for address, sample in measured.items():
        loads = sample["pad_normal_load_N"]
        if (type(sample["above_rim"]) is not bool or len(loads) != 2
                or not all(math.isfinite(load) and load >= 0 for load in loads)):
            raise ValueError("The pickup switch must measure both pads and each candidate's rim crossing")
        if sample["above_rim"] and min(loads) >= MIN_FINGER_NORMAL_N:
            held.append(address)
    selected = held[0] if len(held) == 1 else None
    passed = pickup["success"] and selected == branch == outcome["address"]
    if (outcome["selected_address"] != selected or outcome["success"] is not passed
            or (pickup["success"] and (pickup["wrong_vial"] or pickup["lift_mm"] <= 0
                or not pickup["above_rim_seen"] or pickup["opposed_above_rim_s"] <= 0))):
        raise ValueError("The pickup switch verdict disagrees with the held vial and physical lift")


def audit_pickup_case(case, output, outcome, *, plan, actor=None):
    """Recompute a pickup decision's settled state, input hashes and selected physical vial."""
    pair = tuple(case["midpoint"])
    start_mode = outcome.get("start_mode")
    name = outcome.get("policy_inputs")
    expected_name = ("pickup_switch_inputs.pt" if start_mode == "fresh_settled_midpoint"
                     else f'{case["case_id"]}_pickup_inputs.pt')
    if (case["panel"] != "switch" or case["skill"] != "pick" or case["controller"] != "policy"
            or not case["eligible"] or case["load"] != "paired-occupied"
            or case["occupied"] != list(pair) or tuple(plan["pair"]) != pair
            or case["target"] not in pair or outcome["address"] != case["target"]
            or outcome["case_id"] != case["case_id"] or outcome["split"] != case["split"]
            or outcome["actor_sha256"] != case["actor_sha256"] or outcome["phase"] != "pickup"
            or not case["actor_sha256"] or start_mode not in PICKUP_START_MODES or name != expected_name
            or outcome["reset_count"] != 1 or type(outcome["success"]) is not bool
            or (outcome["backend"], outcome["physics_hz"], outcome["control_hz"])
                != ("PhysX Direct GPU PGS", 480, 120)):
        raise ValueError("The pickup switch lacks its scheduled settled native snapshot")
    path = output / name
    if not path.is_file():
        raise ValueError(f"The pickup switch is missing its original policy input snapshot: {path}")
    report = json.loads((output / "report.json").read_bytes())
    plan_hash = digest(plan)
    scene = Path(plan["scene"])
    registration = report["registration"]
    if (report["mode"] != "policy" or report["actor_sha256"] != case["actor_sha256"]
            or report["midpoint_plan_sha256"] != plan_hash
            or case["qualification"]["plan_sha256"] != plan_hash
            or file_sha256(scene) != plan["scene_sha256"]
            or report["start_mode"] != start_mode or len(registration) != 1
            or registration[0]["passed"] is not True
            or (report["backend"], report["physics_hz"], report["control_hz"])
                != ("PhysX Direct GPU PGS", 480, 120)):
        raise ValueError("The native pickup report disagrees with its actor, plan or survey")
    if start_mode == "fresh_settled_midpoint":
        if (outcome != (report | {"case_id": case["case_id"], "split": case["split"]})
                or report["status"] != ("lift_verified" if outcome["success"] else "lift_failed")):
            raise ValueError("The pickup result does not reproduce its native per-order report")
    elif report["trace"] != "case_results.jsonl":
        raise ValueError("The batched pickup switch is missing its native case trace")

    record = torch.load(path, map_location="cpu", weights_only=True)
    public, heatmaps, input_receipt = _pickup_input_receipt(record, case, outcome, pair, plan_hash)
    if not _float_tensors(record["feedback"], ((1, 6), (1, 6), (1, 6), (1,))):
        raise ValueError("The pickup switch has invalid measured encoder and aperture feedback")
    q, dq, target, aperture = record["feedback"]
    _, history, _ = record["inputs"]
    midpoint = plan["midpoint"]
    approach, flange, step = record["approach_joints_rad"], record["flange"], record["physics_step"]
    if (not approach or any(len(node) != 6 or not all(map(math.isfinite, node)) for node in approach)
            or (start_mode == "fresh_settled_midpoint" and len(approach) < 3)
            or not torch.equal(target[0], q.new_tensor(midpoint["joints_rad"]))
            or not torch.equal(target[0], q.new_tensor(approach[-1]))
            or not torch.equal(history[0, -1, :18], torch.cat((q, dq, target - q), dim=1)[0])
            or not torch.equal(history[0, -1, -1:], aperture)
            or not _float_tensors((flange,), ((4, 4),))
            or not torch.equal(flange[3], flange.new_tensor([0., 0., 0., 1.]))
            or bool((q - target).abs().max() > MAX_BRIDGE_JOINT_STEP_RAD)
            or bool((flange[:3, 3] - flange.new_tensor(midpoint["world_from_flange"])[:3, 3]).norm()
                    > MAX_BRIDGE_TRANSLATION_STEP_M)
            or type(step) is not int or step <= 0):
        raise ValueError("The pickup snapshot is not at the end of the measured common midpoint approach")
    # The registered scene has 115 stock bodies. A separately bound development
    # fixture supplies its smaller composed inventory count as part of its plan.
    stock_count = plan.get("measured_stock_fixture", {}).get("authored_stock_count", 115)
    physical = _pickup_physical_digest(record["physical_start"], stock_count)
    state = digest([physical, tensor_sha256(q, dq, target, aperture)])
    lane = pair.index(case["target"])
    if (state != outcome["initial_state_sha256"] or state != outcome.get("settled_state_sha256")
            or digest(approach) != outcome["approach_sha256"]
            or public != outcome["initial_public_without_heatmap_sha256"]
            or heatmaps[lane] != outcome["initial_heatmap_sha256"]):
        raise ValueError("The reported pickup hashes differ from the settled physical and public snapshot")
    action = flange.new_tensor(outcome["action"])
    branch = choose_bridge(action, flange, plan)
    if branch != outcome["branch_address"]:
        raise ValueError("The pickup branch differs from its measured flange-frame decision")
    replay_receipt = {}
    if actor is not None:
        directions = flange.new_tensor([plan["branches"][address]["direction_world_xy"] for address in pair])
        scores = {}
        with torch.inference_mode():
            for i, address in enumerate(pair):
                replay = actor(*(value[i:i + 1] for value in record["inputs"]))
                if replay.shape != (1, 5):
                    raise ValueError("The pinned pickup actor does not reproduce the five-component interface")
                scores[address] = {
                    "branch": choose_bridge(replay[0], flange, plan), "action": replay[0].tolist(),
                    "lateral_scores_by_address": dict(zip(
                        pair, (directions @ (flange[:2, :3] @ replay[0, :3])).tolist(), strict=True,
                    )),
                }
        if scores[case["target"]]["branch"] != branch:
            raise ValueError("The pinned pickup actor does not reproduce the recorded lateral branch")
        replay_receipt["same_frame_cpu_scores"] = scores
    _audit_pickup_verdict(outcome, pair, branch)
    return {**outcome, "policy_inputs_sha256": file_sha256(path),
            "ordered_heatmap_sha256": heatmaps, "flange_sha256": tensor_sha256(flange),
            "switch_step": step, **input_receipt, **replay_receipt}


def verify_pickup_pair(cases, audited):
    """Require both raw acquisitions to match at the settled decision."""
    if (len(cases) != 2 or cases[0]["pair_id"] != cases[1]["pair_id"]
            or {row["variant"] for row in cases} != {"left", "right"}):
        raise ValueError("Provide one complete scheduled pickup pair")
    summary = summarize(cases, audited)["switch"]["pick"]
    if (not summary["complete"] or any(audited[0][key] != audited[1][key] for key in (
            "ordered_heatmap_sha256", "flange_sha256", "start_mode",
    ))):
        raise ValueError("The pickup pair does not share the same settled physical, public and approach sample")
    pair = {case["variant"]: row for case, row in zip(cases, audited, strict=True)}
    left, right = pair["left"], pair["right"]
    common = right.get("common_inputs_sha256")
    if "common_inputs_sha256" in left or (common is not None and (
            not left["declared_snapshot_identity"] or not right["declared_snapshot_identity"]
            or common != left["policy_inputs_sha256"] or left["switch_step"] != right["switch_step"])):
        raise ValueError("The right pickup decision must use the exact paired left snapshot")
    return summary


def load_pickup_actor(path, actor_sha256):
    if file_sha256(path) != actor_sha256:
        raise ValueError("The pickup switch replay actor differs from the scheduled actor")
    return torch.jit.load(str(path), map_location="cpu").eval()


def _audit_scanner(output, report, phases):
    import cv2
    from pxr import Usd

    scan, read = report["scan"], phases["read_verified"]
    frame_name = scan["frame"]
    scene = Usd.Stage.Open(report["scene"])
    spec = importlib.util.spec_from_file_location("station_qr", QR_DECODER)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    scanner = scene.GetPrimAtPath(reader.SCANNER_PATH)
    rack, row, col, _ = next(slot for slot in SLOTS if f"{slot[0]}/{slot[3]}" == report["source"])
    tube = scene.GetPrimAtPath(f"/World/Tubes/Rack_{rack}_R{row + 1:02d}_C{col + 1:02d}")
    expected = tube.GetAttribute("tube:qrPayload").Get()
    if (Path(frame_name).name != frame_name or scan["expected_qr"] != expected or not expected
            or scan["code"] != expected or read["code"] != expected
            or scan["read_camera"] != reader.SCANNER_CAMERA
            or not any(row["frame"] == frame_name and row["code"] == expected and row["rendered_frames"] > 0
                       and row["offset_deg"] == scan["matched_offset_deg"] == read["offset_deg"]
                       and phases["scan"]["step"] <= row["physics_step"] <= read["step"]
                       for row in scan["observations"])):
        raise ValueError("The placement switch lacks a fresh scanner receipt for the scheduled vial")
    frame = output / frame_name
    bgr = cv2.imread(str(frame), cv2.IMREAD_COLOR)
    contrast = scanner.GetAttribute("scanner:declaredMinimumContrast").Get()
    if bgr is None or reader.decode_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cv2.QRCodeDetector(), contrast) != expected:
        raise ValueError("The saved scanner frame does not decode as the scheduled vial")
    return {"scanner_frame": frame_name, "scanner_frame_sha256": file_sha256(frame),
            "scanner_code": expected, "scanner_offset_deg": scan["matched_offset_deg"]}


def _audit_inputs(output, switch, pair, measured_joints):
    name = switch["policy_inputs"]
    if Path(name).name != name:
        raise ValueError("The placement switch input receipt must belong to its native output")
    path = output / name
    record = torch.load(path, map_location="cpu", weights_only=True)
    public, heatmaps = _policy_input_hashes(record, pair)
    _, history, _ = record["inputs"]
    if not torch.equal(history[0, -1, :6], history.new_tensor(measured_joints)):
        raise ValueError("The placement policy encoder history does not match the native switch joint feedback")
    if (public != record["initial_public_without_heatmap_sha256"]
            or public != switch["initial_public_without_heatmap_sha256"]
            or heatmaps != record["initial_heatmap_sha256"]
            or heatmaps[pair.index(switch["address"])] != switch["initial_heatmap_sha256"]
            or any(not switch[key] or record[key] != switch[key] for key in ("initial_state_sha256", "approach_sha256"))):
        raise ValueError("The saved placement inputs did not hold the public observation fixed while switching the heatmap")
    return {"policy_inputs_sha256": file_sha256(path), "ordered_heatmap_sha256": heatmaps}, record


def _audit_seating(report, switch, pair, phases):
    if "seats" not in switch:
        if "withdrawn" in phases or switch["selected_address"] is not None or switch["success"]:
            raise ValueError("The placement switch has no supporting seat measurements")
        return False

    release, withdrawn, terminal = (phases[key] for key in ("release", "withdrawn", report["phases"][-1]["phase"]))
    if (len(release["sample"]["contact_pad_fingers"]) != 2 or withdrawn["sample"]["contact_pad_fingers"]
            or set(switch["seats"]) != set(pair) or report["seating"] != switch["seats"][switch["address"]]
            or terminal["step"] - withdrawn["step"] != 20 * report["physics_hz"] // 30):
        raise ValueError("The placement switch lacks a retained release and 20 post-withdrawal seat samples")
    supported = []
    for address, seat in switch["seats"].items():
        count, load = seat["floor_contact_samples"], seat["mean_floor_load_N"]
        margin, motion, axis = seat["minimum_cad_wall_margin_mm"], seat["motion_mm"], seat["final_shaft_axis"]
        if (seat["observed_s"] != 20 / 30 or type(count) is not int or not 0 <= count <= 20
                or len(axis) != 3 or not all(map(math.isfinite, (load, margin, motion, *axis)))
                or motion < 0 or load < 0 or (count > 0) != (load > 0)):
            raise ValueError(f"Invalid measured seat evidence for {address}")
        if count == 20 and margin >= 0 and motion < .0475 and axis[2] > 0:
            supported.append(address)
    selected = supported[0] if len(supported) == 1 else None
    if switch["selected_address"] != selected or switch["success"] != (selected == switch["branch_address"] == switch["address"]):
        raise ValueError("The placement switch verdict disagrees with the physically supported cell")
    return True


def _audit_development_placement(case, output, report, phases, record):
    """Bind the B-side development decision to the raw scanner and midpoint tensors."""
    import numpy as np
    from pxr import Usd
    from scipy.spatial.transform import Rotation

    from m2_sort import tube_path

    binding = development_binding()
    m4, scan = report["m4"], report["scan"]
    if (case["split"] != "development" or case["case_id"] != binding["case_ids"].get(case["variant"])
            or case["qualification"] != binding["qualification"] or case["source"] != binding["source"]
            or case["layout"] != "observed" or case["light"] != "reference"
            or case["actor_sha256"] != binding["actor_sha256"] or m4["actors_sha256"]["pick"] is not None
            or file_sha256(Path(report["scene"])) != binding["scene_sha256"]
            or file_sha256(PROJECT / binding["route_file"]) != binding["route_file_sha256"]
            or report["stock"] != DEVELOPMENT_STOCK or "placement_fixture" in report or "illumination" in report
            or scan["offsets_deg"] != [binding["scanner_offset_deg"]]
            or len(scan["observations"]) != 1
            or scan["observations"][0]["requested_renders"] != binding["scanner_rgb_renders"]):
        raise ValueError("The native B/F5–B/F6 placement differs from the registered development fixture")

    saved = m4.get("postscan_state", {})
    if saved.get("file") != "postscan_state.pt" or "physical_state" not in record:
        raise ValueError("The B placement switch requires the raw postscan and midpoint samples")
    path = output / saved["file"]
    postscan = torch.load(path, map_location="cpu", weights_only=True)
    raw, switch = postscan["measurements"], m4["placement_switch"]
    read = phases["read_verified"]
    stage = Usd.Stage.Open(report["scene"])
    stock = {str(prim.GetPath()) for prim in stage.GetPrimAtPath("/World/Tubes").GetChildren()
             if prim.GetName().startswith("Rack_")}
    if (tensor_sha256(*raw.values()) != saved["sha256"]
            or postscan["physics_step"] != saved["physics_step"] or postscan["physics_step"] != read["step"]
            or tensor_sha256(*record["feedback"], *record["physical_state"]) != switch["initial_state_sha256"]
            or digest(record["approach_joints_rad"]) != switch["approach_sha256"]
            or digest(record["checked_branches"]) != switch["live_checked_branches_sha256"]
            or tuple(record["checked_branches"]["pair"]) != DEVELOPMENT_PAIR
            or record["physics_step"] != phases["placement_switch"]["step"]
            or len(postscan["vial_paths"]) != report["stock"] or set(postscan["vial_paths"]) != stock):
        raise ValueError("The B placement switch state or checked approach does not match the native report")

    axes = [postscan["arm_dof_names"].index(f"joint{i}") for i in range(1, 7)]
    source_slot = next(slot for slot in SLOTS if f"{slot[0]}/{slot[3]}" == binding["source"])
    vial = postscan["vial_paths"].index(tube_path(source_slot))
    xyz = raw["vial_world_xyz"][vial].numpy() - np.array(report["station_origin_m"])
    axis = Rotation.from_quat(raw["vial_world_quaternion"][vial].numpy(), scalar_first=True).as_matrix()[:, 2]
    if (raw["full_joint_positions"][0, axes].tolist() != read["sample"]["q_rad"]
            or xyz.tolist() != read["sample"]["tube_world_xyz_m"] or axis.tolist() != read["sample"]["tube_axis"]
            or record["feedback"][0][0].tolist() != phases["placement_switch"]["sample"]["q_rad"]):
        raise ValueError("The B placement switch snapshots do not match the scanner and midpoint feedback")

    candidate = PROJECT / binding["actor"]
    if file_sha256(candidate) != case["actor_sha256"]:
        raise ValueError("The B placement replay actor differs from its development schedule")
    actor = torch.jit.load(str(candidate), map_location="cpu").eval()
    index = DEVELOPMENT_PAIR.index(case["target"])
    with torch.inference_mode():
        action = actor(*(value[index:index + 1] for value in record["inputs"]))[0]
    if choose_bridge(action, record["flange"], record["checked_branches"]) != switch["branch_address"]:
        raise ValueError("The registered actor chooses a different B placement branch on the raw observation")
    return {"postscan_state_sha256": saved["sha256"], "postscan_file_sha256": file_sha256(path)}


def audit_case(case, output, outcome):
    """Cross-check a scheduled placement order against its original native evidence."""
    report = json.loads((output / "report.json").read_bytes())
    m4 = report["m4"]
    switch = m4["placement_switch"]
    pair = tuple(case["midpoint"])
    actor = case["actor_sha256"]
    if (case["panel"] != "switch" or case["skill"] != "place" or case["controller"] != "policy"
            or not case["eligible"] or case["load"] != "paired-vacant" or case["vacant"] != list(pair)
            or len(pair) != 2 or len(set(pair)) != 2 or switch["address"] not in pair
            or switch["address"] != case["target"] or report["destination"] != case["target"]
            or report["mode"] != "continuous" or report.get("checkpoint_prepared_at_reader")
            or Path(report["scene"]).resolve() != (PROJECT / PICKUP_SCENE).resolve()
            or not actor or actor != m4["actors_sha256"]["place"] or actor != switch["actor_sha256"]
            or outcome["actor_sha256"] != actor or outcome["reset_count"] != 1
            or any(outcome[key] != case[key] for key in ("case_id", "split", "source", "destination", "load"))
            or report["source"] != case["source"] or outcome["address"] != case["target"]
            or any(outcome[key] != switch[key] for key in ("initial_state_sha256", "approach_sha256",
                   "initial_public_without_heatmap_sha256", "initial_heatmap_sha256", "selected_address"))
            or outcome["effective_heatmap_bias_mm"] != case["heatmap_bias_mm"]
            or m4["heatmap_bias_mm"] != case["heatmap_bias_mm"]
            or (report["backend"], report["physics_hz"], report["control_hz"]) != ("gpu-pgs", 480, 120)):
        raise ValueError("The native placement switch disagrees with its scheduled actor, case or start")

    phases = {row["phase"]: row for row in report["phases"]}
    steps = [row["step"] for row in report["phases"]]
    required = ("lift_verified", "scan", "read_verified", "return_clear", "placement_switch")
    phase_order = list(phases)
    positions = [phase_order.index(key) for key in required]
    choice = phases["placement_switch"]
    action = switch["action"]
    if (len(phases) != len(steps) or steps != sorted(steps) or positions != sorted(positions)
            or not phases["lift_verified"]["step"] < phases["scan"]["step"] <= phases["read_verified"]["step"]
                   < phases["return_clear"]["step"] < choice["step"]
            or choice["requested"] != switch["address"] or choice["branch"] != switch["branch_address"]
            or switch["branch_address"] not in (*pair, None)
            or action != switch["same_frame_policy_actions"][switch["address"]]
            or len(action) != 5 or not all(-1 <= value <= 1 for value in action)):
        raise ValueError("The placement switch does not preserve its continuous scan and selection timeline")
    if "withdrawn" in phases and not choice["step"] < phases["insert"]["step"] < phases["release"]["step"] < phases["withdrawn"]["step"]:
        raise ValueError("The placement switch reports withdrawal outside the physical placement timeline")
    scanner = _audit_scanner(output, report, phases)
    inputs, record = _audit_inputs(output, switch, pair, choice["sample"]["q_rad"])
    raw = _audit_development_placement(case, output, report, phases, record) if pair == DEVELOPMENT_PAIR else {}
    observed = _audit_seating(report, switch, pair, phases)
    if outcome["success"] is not _review_sort(output, report) or outcome["success"] is not switch["success"]:
        raise ValueError("The scheduled placement switch verdict disagrees with its native sort")
    if outcome["phase"] != report["phases"][-1]["phase"] or outcome["reason"] != report.get("reason"):
        raise ValueError("The placement switch terminal receipt disagrees with its physical outcome")
    return {**outcome, **scanner, **inputs, **raw, "seating_observed": observed, "seats": switch.get("seats"),
            "sort_start_sha256": m4["initial_state_sha256"],
            "live_checked_branches_sha256": switch["live_checked_branches_sha256"], "switch_step": choice["step"]}


def audit_pair(schedule_path, results):
    """Require both placement orders to share one digested physical and public start."""
    schedule = read_schedule(schedule_path)
    outcomes, _ = read_results(results, schedule)
    indexed = {row["case_id"]: row for row in schedule["cases"]}
    cases = [indexed[row["case_id"]] for row in outcomes]
    if (len(cases) != 2 or cases[0]["pair_id"] != cases[1]["pair_id"]
            or {row["variant"] for row in cases} != {"left", "right"}
            or any(row["actor_sha256"] != schedule["candidate"]["place"] for row in cases)):
        raise ValueError("Provide one complete scheduled placement switch pair for the pinned actor")
    development = any(tuple(case["midpoint"]) == DEVELOPMENT_PAIR for case in cases)
    if development:
        development_binding(schedule_path)
    audited = [audit_case(case, path.parent, outcome) for case, path, outcome in zip(cases, results, outcomes, strict=True)]
    summary = summarize(cases, audited)["switch"]["place"]
    if not summary["complete"] or any(audited[0][key] != audited[1][key] for key in (
        "sort_start_sha256", "live_checked_branches_sha256", "ordered_heatmap_sha256", "switch_step",
        "scanner_offset_deg",
    )):
        raise ValueError("The two placement switches did not share the same physical start, scan pose and policy input")
    if development and any(audited[0][key] != audited[1][key] for key in ("postscan_file_sha256", "policy_inputs_sha256")):
        raise ValueError("The two B placement switches did not share identical raw postscan and midpoint samples")
    return {"split": schedule["split"], "schedule_sha256": schedule["schedule_sha256"],
            "candidate_sha256": schedule["candidate"]["place"],
            "summary": summary, "results": audited}


def audit_pickup_pair(schedule_path, results, *, plan_path=PICKUP_PLAN, actor_path=None):
    """Audit a pair from two native case files or one native JSONL trace."""
    schedule = read_schedule(schedule_path)
    outcomes, _ = read_results(results, schedule)
    indexed = {row["case_id"]: row for row in schedule["cases"]}
    cases = [indexed[row["case_id"]] for row in outcomes]
    if len(cases) != 2:
        raise ValueError("Provide two native pickup cases from one pair")
    if [path.name for path in results] not in (["case_result.json"] * 2, ["case_results.jsonl"]):
        raise ValueError("Provide original native pickup case files or the native JSONL trace")
    candidate = schedule["candidate"]["pick"]
    if any(case["actor_sha256"] != candidate for case in cases):
        raise ValueError("The pickup results differ from the paired candidate")
    plan = json.loads(plan_path.read_bytes())
    actor = load_pickup_actor(actor_path, candidate) if actor_path else None
    folders = [path.parent for path in results]
    if len(folders) == 1 and results[0].name == "case_results.jsonl":
        folders *= 2
    audited = [audit_pickup_case(case, folder, outcome, plan=plan, actor=actor)
               for case, folder, outcome in zip(cases, folders, outcomes, strict=True)]
    summary = verify_pickup_pair(cases, audited)
    return {"split": schedule["split"], "schedule_sha256": schedule["schedule_sha256"],
            "candidate_sha256": candidate, "summary": summary, "results": audited}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--results", type=Path, nargs="+", required=True)
    parser.add_argument("--skill", choices=("pick", "place"), default="place")
    parser.add_argument("--midpoint-plan", type=Path, default=PICKUP_PLAN)
    parser.add_argument("--actor", type=Path, help="Replay a pickup decision with the scheduled actor")
    args = parser.parse_args()
    if args.skill == "pick":
        result = audit_pickup_pair(args.schedule, args.results, plan_path=args.midpoint_plan, actor_path=args.actor)
    else:
        if len(args.results) != 2 or args.actor or args.midpoint_plan != PICKUP_PLAN:
            parser.error("A placement audit needs two original case files")
        result = audit_pair(args.schedule, args.results)
    print(json.dumps(result, indent=2))
