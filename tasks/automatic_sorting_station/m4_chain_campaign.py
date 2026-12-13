"""Run a scheduled matched campaign of continuous M4 transactions."""

import argparse
import json
import math
import os
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path

from m2_layout import LIGHTS
from m3_box_setup import CENTERED_SPARE_CLOSE_M, HANDLE_CLOSE_M
from m4_campaign import file_sha256, read_results, read_schedule
from m4_chain_recipe import load_recipe
from m4_curriculum import M3, PICKUP_SCENE, PROJECT, SORT_ROUTES, digest
from m4_deployment import (
    ACTORS,
    LOADED_SPARE,
    verified_bundle,
    verified_seal,
    verify_files,
)
from m4_evaluate import summarize
from simulation.results import write_json

STATION = Path(__file__).resolve().parent
SEALED_RECEIPTS = PROJECT / "outputs/automatic_sorting_station/m4_sealed_chain"
EXCHANGE_PLAN = PROJECT / M3 / "rack_b_route.json"
LOWER_PITCH_PLAN = PROJECT / "MyResults/M4/development/loaded_alignment_20261212/pitch_24.json"
SHOULDER_PLAN = PROJECT / "MyResults/M4/development/shoulder_dock_20261212/shoulder.json"
INSET_PLAN = PROJECT / "MyResults/M4/development/inset_dock_20261212/inset.json"
EXCHANGES = {
    "empty-box": (0, "empty", "exchange_empty_03"),
    "six-vial-box": (6, "six_vials", "exchange_partial_6_02"),
}
SORTS = {
    ("A/F5", "A/G5"): PROJECT / SORT_ROUTES,
    ("A/F6", "A/G6"): PROJECT / "MyResults/M4/f6_g6_geometry/sort_route.json",
}


def _read(path):
    return json.loads(path.read_bytes())


def _recipe_for_case(case):
    if "chain_recipe" not in case:
        return None
    setup = load_recipe(case["chain_recipe"], case["split"])
    if (case["kind"] != "sort-exchange" or (case["source"], case["destination"]) != ("A/F5", "A/G5")
            or case["load"] != setup["load"] or case["light"] != setup["light"]
            or case["qualification"] != case["chain_recipe"]
            or case["pair_id"] != setup["physical_condition"] + "/0"):
        raise ValueError("The chain case does not match its authorized recipe and physical condition")
    return setup


def route_for_case(case):
    if setup := _recipe_for_case(case):
        return setup["files"]["grip_route"]
    job = case["source"], case["destination"]
    if case["load"] == "authored" and case["kind"] == "sort":
        return SORTS[job]
    if case["load"] in EXCHANGES and case["kind"] == "sort-exchange" and job == ("A/F5", "A/G5"):
        return PROJECT / "MyResults/M4/exchange_geometry" / EXCHANGES[case["load"]][1] / "sort_route.json"
    raise ValueError(f"No registered continuous route for case {case['case_id']}")


def exchange_plan_for_case(case):
    if setup := _recipe_for_case(case):
        return setup["files"]["exchange_plan"]
    binding = case["qualification"]
    if not binding or "exchange_plan" not in binding:
        return EXCHANGE_PLAN
    plan = (PROJECT / binding["exchange_plan"]).resolve()
    checked = _read(LOADED_SPARE)
    actual = _read(plan)
    original_paths = actual in (checked, checked | {"spare_close_m": CENTERED_SPARE_CLOSE_M})
    # Only the instrumented development runner may use these seven replanned segments.
    loaded_route = (not original_paths and "support_recipe_sha256" in binding
                    and any(actual == _read(path) for path in (LOWER_PITCH_PLAN, SHOULDER_PLAN, INSET_PLAN)))
    if (case["load"] != "six-vial-box" or case["split"] != "development"
            or file_sha256(plan) != binding["exchange_plan_sha256"]
            or not (original_paths or loaded_route)):
        raise ValueError("The spare grasp must match the checked six-vial development plan")
    return plan


def check_exchange_commands(exchange, plan, *, spare_lift=False):
    """Older nominal receipts predate width logging. A centered grip always needs explicit evidence."""
    if Path(exchange["plan"]).resolve() != plan.resolve():
        raise ValueError("Native exchange used a different plan")
    route = _read(plan)
    spare_width = route.get("spare_close_m", HANDLE_CLOSE_M)
    if "spare" in exchange and exchange["spare"].get("grip_raise_m") != route.get("spare_grip_raise_m"):
        raise ValueError("The spare grasp height differs from the checked plan")
    if "spare" in exchange and exchange["spare"].get("grip_advance_m", 0.) != route.get("spare_grip_advance_m", 0.):
        raise ValueError("The spare grasp advance differs from the checked plan")
    for label, width in (("old", HANDLE_CLOSE_M), ("spare", spare_width)):
        if label not in exchange:
            if spare_lift or exchange["status"] == "exchange_verified":
                raise ValueError(f"The {label} lift record is missing")
        elif exchange[label].get("close_command_m", HANDLE_CLOSE_M) != width:
            raise ValueError(f"The {label} grip command differs from the checked plan")


def command_for_case(case, schedule, pick_actor, place_actor, output):
    rack, address = case["source"].split("/")
    setup = _recipe_for_case(case)
    paths = setup["files"] if setup else {}
    scene = paths["stock_scene"] if setup else PROJECT / PICKUP_SCENE
    route = paths["grip_route"] if setup else route_for_case(case)
    command = [
        STATION / "run_m2.sh", "sort", "--backend", "gpu-pgs", "--scene", scene,
        "--grip-routes", route, "--contact-rack", rack, "--contact-slot", address,
        "--destination", case["destination"], "--m4-case-file", schedule, "--m4-case-id", case["case_id"],
        "--m4-heatmap-bias-mm", *map(str, case["heatmap_bias_mm"]), "--render-scale", "1", "--output", output,
    ]
    if case["controller"] == "scripted":
        command.append("--m4-zero-residual")
    else:
        command += ["--m4-pick-actor", pick_actor, "--m4-place-actor", place_actor]
    if case["load"] in EXCHANGES:
        exchange_plan = exchange_plan_for_case(case)
        command += ["--m4-exchange-plan", exchange_plan, "--m4-exchange-vials", str(EXCHANGES[case["load"]][0])]
    if setup:
        command += ["--overview-catalog", paths["overview_catalog"], "--m4-side-light", setup["light"]]
    return list(map(str, command))


def _condition(case):
    condition = {name: case[name] for name in (
        "source", "destination", "load", "seed", "layout", "xy_mm", "light", "heatmap_bias_mm", "eligible",
    )}
    if "chain_recipe" in case:
        condition["chain_recipe"] = case["chain_recipe"]
    return condition


def _review_sort(output, report):
    if report["status"] == "blocked":
        if not report["reason"] or report["phases"][-1]["phase"] != "blocked" or (output / "inventory.json").exists():
            raise ValueError("The stopped sort has an inconsistent physical or inventory receipt")
        return False
    scan, seating = report["scan"], report["seating"]
    code = scan["expected_qr"]
    inventory = _read(output / "inventory.json")
    frame = scan["frame"]
    phases = {row["phase"]: row["step"] for row in report["phases"]}
    if (report["status"] != "placed_verified" or not code or scan["code"] != code
            or Path(frame).name != frame or not (output / frame).is_file()
            or not any(row["code"] == code and row["frame"] == frame and row["rendered_frames"] > 0
                       and phases["scan"] <= row["physics_step"] <= phases["read_verified"]
                       for row in scan["observations"])
            or not phases["lift_verified"] < phases["read_verified"] < phases["release"]
                   < phases["withdrawn"] < phases["verified"]
            or seating["floor_contact_samples"] != 20 or not math.isfinite(seating["minimum_cad_wall_margin_mm"])
            or seating["minimum_cad_wall_margin_mm"] < 0 or not 0 <= seating["motion_mm"] < .0475
            or inventory != {"source": report["source"], "destination": report["destination"],
                             "code": code, "status": "placed_verified"}):
        raise ValueError("The sort receipt lacks a fresh read, supported seating or the matching inventory commit")
    return True


def check_release_evidence(case, output, report):
    """Distinguish a measured support transfer from the original elevated opening."""
    requested = bool(case["qualification"] and "support_recipe_sha256" in case["qualification"])
    if not requested:
        if "supported_release" in report:
            raise ValueError("Unscheduled supported release")
        return
    if case["split"] != "development":
        raise ValueError("The instrumented release is restricted to development")
    phases = {row["phase"]: row["step"] for row in report["phases"]}
    if report["status"] == "blocked" and "release" not in phases:
        return
    if "support_approach" not in phases or "supported_release" not in report:
        raise ValueError("The scheduled supported release has no approach evidence")
    support = report["supported_release"]
    loaded = support["loaded"]
    start, end = phases["support_approach"], phases["release"]
    if (not start < support["first_upward_step"] <= support["first_supported_step"] <= end
            or loaded["step"] != end or loaded["phase"] != "hold" or len(loaded["contact_pad_fingers"]) != 2
            or not (loaded["floor_N"] > 0 and 0 <= loaded["gap_m"] <= .0000475
                    and loaded["axis"][2] > 0 and loaded["wall_m"] >= 0)):
        raise ValueError("The loaded vial did not meet the supported release condition")
    with (output / "support.jsonl").open() as stream:
        observations = [json.loads(line) for line in stream]
    if (len(observations) != report["phases"][-1]["step"] - start + 1
            or any(row["step"] != step for step, row in enumerate(observations, start))
            or observations[end - start] != loaded):
        raise ValueError("The support trace does not match the native release timeline")


def _review_exchange(output, case, sort, sort_success):
    chain = _read(output / "chain.json")
    if chain["sort"] != "report.json" or chain["reset_count"] != 1 or chain["sort_final_step"] != sort["phases"][-1]["step"]:
        raise ValueError("The chain receipt disagrees with the sorting transaction")
    if not sort_success:
        if chain["status"] != "sort_blocked" or chain["exchange"] is not None:
            raise ValueError("A stopped sort must stop the continuous chain")
        return False, None
    if chain["exchange"] != "exchange/report.json":
        raise ValueError("The shared exchange receipt is missing")
    exchange = _read(output / chain["exchange"])
    expected = _read(PROJECT / M3 / EXCHANGES[case["load"]][2] / "report.json")
    first_step, last_step = chain["sort_final_step"], exchange["final"]["world_step"]
    if (not exchange["shared_station"] or exchange["load"] != expected["load"]
            or exchange["inventory"] != expected["inventory"]
            or (exchange["backend"], exchange["physics_hz"], exchange["control_hz"]) != ("gpu-pgs", 480, 120)
            or Path(exchange["scene"]).resolve() != Path(sort["scene"]).resolve()
            or chain["exchange_entry_step"] != first_step or exchange["entry_world_step"] != first_step
            or chain.get("exchange_final_step", last_step) != last_step):
        raise ValueError("Sort and exchange do not share the scheduled loaded station and exact handoff step")

    steps, phases = [], []
    with (output / "exchange/trace.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            steps.append(row["world_step"])
            if not phases or row["phase"] != phases[-1]:
                phases.append(row["phase"])
    if not steps or steps[0] != first_step or steps != sorted(steps) or last_step < steps[-1]:
        raise ValueError("The exchange trace does not preserve the running world timeline")
    check_exchange_commands(exchange, exchange_plan_for_case(case), spare_lift="spare trial lift" in phases)
    success = exchange["status"] == "exchange_verified"
    if success:
        required = ("park primary after sorting", "primary parked", "old lid closed",
                    "old supported after withdrawal", "spare supported after withdrawal", "spare lid open and stock verified")
        positions = [phases.index(phase) for phase in required] if all(phase in phases for phase in required) else []
        if (not positions or positions != sorted(positions) or last_step <= first_step
                or steps[-1] != last_step or chain["status"] != "chain_verified"
                or any(exchange["final"]["boxes"][box]["retained_slots"] != stock
                       for box, stock in expected["inventory"].items())):
            raise ValueError("The exchange verdict lacks continuous parking, support, opening or inventory evidence")
    elif exchange["status"] != "blocked" or not exchange["reason"] or chain["status"] != "exchange_blocked":
        raise ValueError("The exchange stopped without a physical failure receipt")
    return success, {"entry_world_step": first_step, "final_world_step": last_step}


def review_lighting(stage, report, light):
    from m2_sort import sort_light_readback
    from simulation.lighting import apply_light_scale

    expected = apply_light_scale(stage, 1., LIGHTS[light])
    recorded = report["illumination"]
    readback = sort_light_readback(stage, "/World", expected["intensities"])
    if (recorded != (expected | {"light": light, "applied_at_step": recorded["applied_at_step"]})
            or recorded["applied_at_step"] > report["phases"][0]["step"]
            or any(row.get("illumination_readback") != readback for row in report["phases"])):
        raise ValueError("The native lamp or phase readbacks differ from the scheduled profile")


def _review_prepared_condition(report, setup):
    from pxr import Usd

    paths = setup["files"]
    measured_scene = Path(report["scene"]).resolve()
    stage = Usd.Stage.Open(str(measured_scene))
    if (stage.GetRootLayer().subLayerPaths != [str(paths["stock_scene"])]
            or report["stock"] != setup["cad"]["sort_stock_count_after"]):
        raise ValueError("The live sorter did not register the prescribed stock derivative")
    overview = report["m4"]["survey_overview"]
    view = setup["survey"]
    if (overview["catalog"] != str(paths["overview_catalog"])
            or overview["catalog_sha256"] != file_sha256(paths["overview_catalog"])
            or overview["scene"] != str(paths["stock_scene"]) or overview["light"] != setup["light"]
            or (overview["pose"], overview["q_rad"], overview["visible_slots"])
                != (view["pose"], view["q"], view["visible_slots"])):
        raise ValueError("The native survey does not match the pinned fixture and lamp")
    review_lighting(stage, report, setup["light"])


def audit_case(case, output, outcome, candidate):
    """Cross-check one simulator verdict against its commands, world steps and task receipts."""
    report = _read(output / "report.json")
    setup = _recipe_for_case(case)
    actors = candidate if case["controller"] == "policy" else {"pick": None, "place": None}
    initial = report["m4"]["initial_state_sha256"]
    chain = _read(output / "chain.json") if case["load"] in EXCHANGES else None
    matched_start = digest([initial, chain["exchange_initial_state_sha256"]]) if chain else initial
    if (report["source"] != case["source"] or report["destination"] != case["destination"]
            or report["mode"] != "continuous" or report.get("checkpoint_prepared_at_reader")
            or report["m4"]["actors_sha256"] != actors
            or report["m4"]["heatmap_bias_mm"] != case["heatmap_bias_mm"]
            or outcome["case_id"] != case["case_id"] or outcome["actor_sha256"] != actors
            or any(outcome[key] != case[key] for key in ("source", "destination", "load", "split"))
            or outcome["effective_heatmap_bias_mm"] != case["heatmap_bias_mm"]
            or outcome["initial_state_sha256"] != matched_start or not initial
            or (chain and not chain["exchange_initial_state_sha256"]) or outcome["reset_count"] != 1):
        raise ValueError("The native transaction does not match the scheduled controller or physical start")
    scene = Path(report["scene"])
    if case["load"] in EXCHANGES:
        route = setup["files"]["grip_route"] if setup else route_for_case(case)
        [selected] = _read(route)
        if (scene.resolve() != (output / "exchange_station.usda").resolve()
                or file_sha256(scene) != selected["exchange_transit"]["scene_sha256"]
                or _read(output / "exchange_sort_route.json") != [selected]):
            raise ValueError("The shared transaction did not use its checked loaded scene and detour")
        if setup:
            _review_prepared_condition(report, setup)
    elif scene.resolve() != (PROJECT / PICKUP_SCENE).resolve():
        raise ValueError("The sort did not use the registered nominal scene")
    sort_success = _review_sort(output, report)
    check_release_evidence(case, output, report)
    if "read_verified" in (phases := {row["phase"]: row for row in report["phases"]}):
        from m4_switch_audit import _audit_scanner

        _audit_scanner(output, report, phases)
    success, steps = (_review_exchange(output, case, report, sort_success) if case["load"] in EXCHANGES
                      else (sort_success, None))
    if outcome["success"] != success:
        raise ValueError("The case verdict disagrees with the audited task receipts")
    audited = {**outcome, "runtime_scene_sha256": file_sha256(scene),
               "grip_route_sha256": file_sha256(setup["files"]["grip_route"] if setup else route_for_case(case)),
               "continuous_exchange_steps": steps, "sort_final_step": report["phases"][-1]["step"]}
    if setup:
        audited.update(chain_recipe=case["chain_recipe"], physical_condition=setup["physical_condition"])
    return audited


def chain_cases(schedule, loads=None):
    """Use both arms of every scheduled comparison in a stable order."""
    pairs = defaultdict(list)
    for case in schedule["cases"]:
        if case["panel"] == "chain" and (not loads or case["load"] in loads):
            pairs[case["pair_id"]].append(case)
    if not pairs:
        raise ValueError("The evaluation schedule has no selected continuous chain pairs")
    cases = []
    for candidates in pairs.values():
        if sorted(row["controller"] for row in candidates) != ["policy", "scripted"]:
            raise ValueError("Each chain pair requires one scripted control and one policy")
        scripted, policy = sorted(candidates, key=lambda row: row["controller"] == "policy")
        # Pair evidence must match, but its path and labels cannot create a new sealed partition.
        if (_condition(scripted) != _condition(policy) or scripted["qualification"] != policy["qualification"]
                or (scripted["variant"], policy["variant"]) != ("scripted", "policy")):
            raise ValueError("The chain variants do not share the same scheduled physical condition")
        setup = _recipe_for_case(scripted)
        light = setup["light"] if setup else "reference"
        if (scripted["layout"], scripted["xy_mm"], scripted["light"]) != ("observed", [0., 0.], light):
            raise ValueError("The continuous chain requires its registered installation and authorized lamp")
        cases.extend((scripted, policy))
    return cases


def _sealed_receipt(cases):
    # The original nominal controls retain the existing one-use claim. Adding
    # a fixture to the sealed schedule cannot create a second chain partition.
    conditions = {digest({key: value for key, value in _condition(case).items() if key not in ("seed", "eligible")})
                  for case in cases if "chain_recipe" not in case}
    partition_hash = digest(sorted(conditions))
    return SEALED_RECEIPTS / f"{partition_hash}.json"


def _sealed_identity(manifest, cases):
    return {
        "schema": "m4_sealed_chain_execution_v1",
        "sealed_manifest_sha256": manifest["sealed_manifest_sha256"],
        "sealed_schedule_sha256": manifest["sealed_schedule_sha256"],
        "candidate": manifest["candidate"],
        "ordered_case_ids": [case["case_id"] for case in cases],
    }


def _claim_sealed_chain(manifest, cases, output):
    receipt = _sealed_receipt(cases)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    try:
        with receipt.open("x", encoding="utf-8") as stream:
            json.dump(_sealed_identity(manifest, cases) | {"output": str(output)}, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as error:
        raise ValueError(f"The sealed chain partition already has an execution receipt: {receipt}") from error
    for folder in (receipt.parent, receipt.parent.parent):
        directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def _native_evidence(case, folder):
    names = ["case_result.json", "report.json"]
    sort = _read(folder / "report.json")
    if sort["status"] == "placed_verified":
        names += ["inventory.json", sort["scan"]["frame"]]
    if case["load"] in EXCHANGES:
        names += ["chain.json", "exchange_station.usda", "exchange_sort_route.json"]
        if _read(folder / "chain.json")["exchange"]:
            names += ["exchange/report.json", "exchange/trace.jsonl"]
    return {name: file_sha256(folder / name) for name in names}


def case_directory(output, index, case):
    return output / f"case_{index:04d}_{case['controller']}"


def verify_sealed_chain_results(schedule, manifest, paths, outcomes):
    """Bind sealed chain verdicts to the native case directories in the one-use execution."""
    cases = chain_cases(schedule)
    by_id = {case["case_id"]: (index, case) for index, case in enumerate(cases)}
    chain_outcomes = [row for row in outcomes if row["case_id"] in by_id]
    if not chain_outcomes:
        return
    receipt = _read(_sealed_receipt(cases))
    identity = _sealed_identity(manifest, cases)
    if any(receipt[key] != value for key, value in identity.items()):
        raise ValueError("The sealed chain execution receipt differs from the frozen schedule")
    output = Path(receipt["output"])
    executions = {row["case_id"]: row for row in _read(output / "execution.json")}
    result_paths = {path.resolve() for path in paths}
    for row in chain_outcomes:
        index, case = by_id[row["case_id"]]
        folder = case_directory(output, index, case)
        if (folder / "case_result.json").resolve() not in result_paths:
            raise ValueError("Sealed chain verdicts require their original native case results")
        execution = executions[row["case_id"]]
        if execution["exit_code"] or execution.get("technical_failure"):
            raise ValueError(f"The sealed chain case did not produce a successful native execution: {row['case_id']}")
        audit_case(case, folder, row, manifest["candidate"])
        if execution["native_evidence_sha256"] != _native_evidence(case, folder):
            raise ValueError(f"Native evidence changed after sealed execution for {row['case_id']}")


def run(args):
    bundle = getattr(args, "bundle", None)
    schedule_file = args.schedule.resolve()
    if bundle:
        if args.pick_actor or args.place_actor or args.load:
            raise ValueError("Sealed chain execution uses the bundle actors and every scheduled chain pair")
        frozen = verified_bundle(bundle)
        manifest, inputs = verified_seal(bundle, schedule_file, frozen)
        candidate = frozen["candidate"]
        actors = {skill: (bundle / name).resolve() for skill, name in ACTORS.items()}
    else:
        if not args.pick_actor or not args.place_actor:
            raise ValueError("Supply both actor paths for development, or a frozen bundle for sealed execution")
        actors = {"pick": args.pick_actor.resolve(), "place": args.place_actor.resolve()}
        candidate = {skill: file_sha256(path) for skill, path in actors.items()}
        manifest = read_schedule(schedule_file)
        if manifest["kind"] != "evaluation" or manifest["split"] != "development" or manifest["candidate"] != candidate:
            raise ValueError("Use a development evaluation schedule that pins these two continuous sort actors")
    cases = chain_cases(manifest, args.load)
    if any(row["qualification"] and "support_recipe_sha256" in row["qualification"] for row in cases):
        raise ValueError("Run the instrumented support pair with its pinned development runner")
    executable = [row for row in cases if row["eligible"]]
    native_inputs = {
        schedule_file, *actors.values(), (PROJECT / PICKUP_SCENE).resolve(),
        *(STATION / name for name in ("run_m1.sh", "run_m2.sh", "m2_sort.py", "m4_sort_policy.py", "m3_exchange.py")),
        *(route_for_case(row).resolve() for row in executable),
    }
    for row in executable:
        if row["load"] in EXCHANGES:
            native_inputs.add(exchange_plan_for_case(row).resolve())
        if setup := _recipe_for_case(row):
            native_inputs.add(STATION / "m4_chain_recipe.py")
            for name, expected in setup["pins"].items():
                if manifest["inputs"].get(name) != expected:
                    raise ValueError(f"The schedule does not pin its authorized chain input: {name}")
                native_inputs.add((PROJECT / name).resolve())
    if bundle:
        if missing := native_inputs - inputs.keys():
            raise ValueError(f"The frozen bundle does not pin these continuous chain inputs: {sorted(map(str, missing))}")
    else:
        inputs = {path: file_sha256(path) for path in sorted(native_inputs)}

    verify_files(inputs)
    args.output.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(args.gpu)}
    out = args.output.resolve()
    if bundle:
        _claim_sealed_chain(frozen, cases, out)
    outcomes, execution = [], []
    write_json(out / "inputs.json", {
        "schedule_sha256": manifest["schedule_sha256"],
        "candidate": candidate, "gpu": args.gpu, "ordered_case_ids": [row["case_id"] for row in cases],
        "file_sha256": {str(path): value for path, value in inputs.items()},
    })
    for index, case in enumerate(executable):
        folder = case_directory(out, index, case)
        log = folder.with_suffix(".log")
        command = command_for_case(case, schedule_file, actors["pick"], actors["place"], folder)
        start = time.perf_counter()
        print(f"Starting {case['pair_id']} {case['controller']} on GPU {args.gpu}", flush=True)
        with log.open("x") as stream:
            process = subprocess.run(command, cwd=PROJECT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
        record = {"case_id": case["case_id"], "command": command, "log": log.name,
                  "wall_s": time.perf_counter() - start, "exit_code": process.returncode}
        execution.append(record)
        try:
            if process.returncode:
                raise ValueError(f"The native process exited {process.returncode}")
            verify_files(inputs)
            [outcome], _ = read_results((folder / "case_result.json",), manifest)
            audited = audit_case(case, folder, outcome, candidate)
            if bundle:
                record["native_evidence_sha256"] = _native_evidence(case, folder)
            outcomes.append(audited)
        except (OSError, KeyError, ValueError) as error:
            record["technical_failure"] = str(error)
            print(f"Stopped on {case['case_id']}: {error}", flush=True)
            break
        finally:
            write_json(out / "execution.json", execution)
            write_json(out / "case_results.json", outcomes)

    summary = summarize(cases, outcomes)
    starts = defaultdict(set)
    matched_cases = {row["case_id"]: row for row in cases}
    for result in outcomes:
        starts[matched_cases[result["case_id"]]["load"]].add(result["initial_state_sha256"])
    summary.update(
        status="all_cases_reported" if len(outcomes) == len(cases) and all(row["complete"] for row in summary["chain"].values())
        else "incomplete",
        candidate=candidate, split=manifest["split"], parent_schedule_sha256=manifest["schedule_sha256"],
        unique_reported_physical_starts={key: len(value) for key, value in starts.items()},
        run_verdict_counts=dict(Counter("passed" if row["success"] else "failed" for row in outcomes)),
    )
    write_json(out / "report.json", summary)
    return int(summary["status"] != "all_cases_reported")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--pick-actor", type=Path)
    parser.add_argument("--place-actor", type=Path)
    parser.add_argument("--bundle", type=Path, help="Consume the sealed chain partition of this frozen deployment bundle")
    parser.add_argument("--load", choices=("authored", *EXCHANGES), action="append")
    parser.add_argument("--gpu", default="0", help="Single CUDA device index or UUID")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.gpu or "," in args.gpu:
        parser.error("Select one CUDA device per chain campaign")
    raise SystemExit(run(args))
