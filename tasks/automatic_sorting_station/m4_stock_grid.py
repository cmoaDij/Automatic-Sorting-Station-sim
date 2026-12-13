"""Bind sparse and dense live placement trials to checked routes and native evidence."""

import json
from pathlib import Path

from m2_layout import (
    INSTALLATIONS,
    LIGHTS,
    PROJECT,
    REGISTERED_FIXTURE,
    overview_catalog,
)
from m4_campaign import file_sha256
from m4_curriculum import PICKUP_SCENE, evidence
from m4_place_inventory import (
    DENSE_DESTINATION,
    SPARSE_DESTINATION,
    VIAL_PATHS,
    adjacent_addresses,
    vacant_addresses,
)

MODES = {"sparse": SPARSE_DESTINATION, "dense": DENSE_DESTINATION}


def _read(path):
    return json.loads(path.read_bytes())


def is_stock_case(case):
    return (case.get("panel") == "grid" and case["skill"] == "place" and case["load"] in MODES)


def _stock_files(folder, fixture):
    files = {"station.usda": file_sha256(folder / "station.usda")}
    if files["station.usda"] != fixture["scene_sha256"]:
        raise ValueError("The placement USD differs from the stock receipt")
    if fixture.get("added_addresses"):
        files["dense_qr.png"] = file_sha256(folder / "dense_qr.png")
        if files["dense_qr.png"] != fixture["dense_qr_atlas_sha256"]:
            raise ValueError("The dense QR atlas differs from the stock receipt")
    return files


def checked_setups(paths, records):
    """Index only lights whose registered survey starts the exact checked path."""
    setups = {}
    nominal = PROJECT / PICKUP_SCENE
    for path in paths:
        [route] = _read(path)
        check = route["sort_qualification"]
        source, destination = check["source"], check["destination"]
        receipt = Path(check["placement_fixture_receipt"])
        fixture = _read(receipt)
        scene = Path(fixture["base_scene"])
        layout = "observed" if scene == nominal else scene.stem
        mode = fixture["mode"]
        if mode not in MODES.values() or layout not in INSTALLATIONS:
            raise ValueError("Use a checked sparse or dense placement fixture on a registered installation")
        load = next(key for key, value in MODES.items() if value == mode)
        before = set(fixture["occupied_before"])
        after = before - vacant_addresses(source, destination, mode)
        if mode == DENSE_DESTINATION:
            after |= adjacent_addresses(destination)
        if (check["status"] != "cad_route_verified" or check["total_cad_checks"] <= 0
                or check["pickup_qualification"] != records["pickup_routes"][source]
                or source != f"{route['rack']}/{route['slot']}" or source not in before
                or (source, destination) != (fixture["source"], fixture["destination"])
                or source != ("A/F6" if destination == "A/F5" else records["verified_sort"]["source"])
                or fixture["source_qr_payload"] != check["expected_qr"]
                or set(fixture["occupied_after"]) != after or len(fixture["occupied_after"]) != len(after)
                or fixture["scene"] != str(receipt.with_name("station.usda")) or check["scene"] != fixture["scene"]
                or check["scene_sha256"] != fixture["scene_sha256"]
                or scene != (nominal if layout == "observed" else nominal.with_name(layout + ".usda"))
                or str(scene) not in fixture["base_scene_layers_sha256"]):
            raise ValueError(f"The checked route differs from its registered placement fixture in {path}")
        _stock_files(receipt.parent, fixture)
        for filename, sha in fixture["base_scene_layers_sha256"].items():
            if file_sha256(Path(filename)) != sha:
                raise ValueError(f"A registered placement layer changed in {filename}")
        if layout != "observed":
            from m4_train import cousin_qualification

            parent = check["translated_pickup"]
            pickup_path = Path(parent["route"])
            [pickup] = _read(pickup_path)
            if (file_sha256(pickup_path) != parent["route_file_sha256"]
                    or pickup["m4_cousin"]["installation"] != layout
                    or pickup["m4_cousin"] != route["m4_cousin"]
                    or cousin_qualification(Path(parent["native_probe"]), pickup, scene=scene, light="reference")
                    != parent["native_probe_sha256"]):
                raise ValueError("Translated placement lacks the checked pickup and native probe")
        survey = Path(check.get("survey_catalog", REGISTERED_FIXTURE / "overviews" / f"{scene.stem}.json"))
        survey_hash = file_sha256(survey)
        if "survey_catalog" in check and survey_hash != check["survey_catalog_sha256"]:
            raise ValueError("The checked placement survey changed")
        views = overview_catalog(scene, survey)
        binding = {
            "route": str(path.resolve()), "route_sha256": file_sha256(path),
            "fixture_sha256": file_sha256(receipt), "scene": str(scene), "mode": mode,
            "survey": str(survey), "survey_sha256": survey_hash,
        }
        for light in LIGHTS:
            view = next((v for v in views if v["light"] == light and v["passed"] and v["visible_slots"] == 200
                         and v["q"] == route["survey_to_pick"][0]), None)
            if view is None:
                continue
            key = f"grid/{layout}/{light}/{load}/{destination}/place"
            if key in setups:
                raise ValueError(f"Multiple routes for {key}")
            setups[key] = binding | {"pose": view["pose"], "q_rad": view["q"]}
    return setups


def check_binding(case, records):
    binding = case["qualification"]
    key = f"grid/{case['layout']}/{case['light']}/{case['load']}/{case['destination']}/place"
    path = Path(binding["route"])
    if (checked_setups([path], records).get(key) != binding
            or case["target"] != case["destination"] or case["kind"] != "place"
            or case["source"] != _read(path)[0]["sort_qualification"]["source"]
            or case["xy_mm"] != [1000 * v for v in INSTALLATIONS[case["layout"]]]
            or case["heatmap_bias_mm"] != [0.0, 0.0] or case["controller"] != "policy"):
        raise ValueError(f"Placement grid binding differs from the checked order at {key}")


def bind_launch(args, options, case, schedule):
    binding = case["qualification"]
    check_binding(case, evidence())
    if case["split"] == "sealed":
        from m4_deployment import verified_bundle, verified_seal

        bundle = options.m4_place_actor.parent
        verified_seal(bundle, options.m4_case_file, verified_bundle(bundle))
    if (schedule["kind"] != "evaluation" or case["actor_sha256"] != schedule["candidate"]
            or not options.m4_pick_actor or not options.m4_place_actor
            or case["actor_sha256"] != {"pick": file_sha256(options.m4_pick_actor),
                                       "place": file_sha256(options.m4_place_actor)}
            or args.scene.resolve() != Path(binding["scene"]) or args.grip_routes.resolve() != Path(binding["route"])
            or (args.overview_catalog and args.overview_catalog.resolve() != Path(binding["survey"]))
            or options.m4_placement_stock != binding["mode"] or options.scan_offset is not None
            or options.scan_frames != 24 or args.max_velocity_iterations is not None
            or args.hold_seconds != 0.5 or args.render_scale != 1 or args.envs != 1):
        raise ValueError("Use the scheduled stock, survey, route, both actors and standard continuous sort settings")
    args.overview_catalog = Path(binding["survey"])
    options.m4_survey_pose = binding["pose"]
    options.m4_side_light = case["light"]


def verify_fixture(case, fixture):
    checked = _read(Path(case["qualification"]["route"]))[0]["sort_qualification"]
    original = _read(Path(checked["placement_fixture_receipt"]))
    if fixture != original | {"scene": fixture["scene"]}:
        raise ValueError("The runtime placement inventory differs from the checked CAD stock")


def native_files(output, report):
    fixture = output / "placement_fixture"
    inventory = fixture / "inventory.json"
    files = {f"placement_fixture/{name}": value for name, value in _stock_files(fixture, _read(inventory)).items()}
    files["placement_fixture/inventory.json"] = file_sha256(inventory)
    files["report.json"] = file_sha256(output / "report.json")
    if "read_verified" in {p["phase"] for p in report["phases"]}:
        frame = report["scan"]["frame"]
        if Path(frame).name != frame:
            raise ValueError("A placement scan must belong to the native case")
        files[frame] = file_sha256(output / frame)
    if report["status"] == "placed_verified":
        files["inventory.json"] = file_sha256(output / "inventory.json")
    return files


def audit_case(case, output, outcome, schedule_sha256):
    from m4_chain_campaign import _review_sort, review_lighting
    from m4_switch_audit import _audit_scanner
    from pxr import Usd

    report = _read(output / "report.json")
    m4, grid = report["m4"], report["placement_grid"]
    binding = case["qualification"]
    fixture_dir = output / "placement_fixture"
    fixture = _read(fixture_dir / "inventory.json")
    verify_fixture(case, fixture)
    expected_paths = [VIAL_PATHS[address] for address in fixture["occupied_after"]]
    survey = m4["survey_overview"]
    phases = {p["phase"]: p for p in report["phases"]}
    if (grid["case_id"] != case["case_id"] or grid["schedule_file_sha256"] != schedule_sha256
            or grid["route_sha256"] != binding["route_sha256"] or grid["reset_count"] != 1
            or grid["stock_paths"] != outcome["stock_paths"] or sorted(grid["stock_paths"]) != sorted(expected_paths)
            or report["stock"] != len(expected_paths) or fixture["scene"] != report["scene"]
            or report["scene"] != str((fixture_dir / "station.usda").resolve())):
        raise ValueError("The native route, schedule or active placement stock changed")
    if (survey["catalog"] != binding["survey"] or survey["catalog_sha256"] != binding["survey_sha256"]
            or any(survey[key] != binding[key] for key in ("pose", "q_rad", "scene"))
            or survey["light"] != case["light"] or survey["visible_slots"] != 200):
        raise ValueError("The native survey does not start the checked placement route")
    if (any(report[key] != case[key] for key in ("source", "destination"))
            or report["mode"] != "continuous" or report.get("checkpoint_prepared_at_reader")
            or (report["backend"], report["physics_hz"], report["control_hz"]) != ("gpu-pgs", 480, 120)
            or m4["actors_sha256"] != case["actor_sha256"] or m4["heatmap_bias_mm"] != case["heatmap_bias_mm"]
            or not m4["initial_state_sha256"] or m4["initial_state_sha256"] != outcome["initial_state_sha256"]
            or m4.get("placement_start_sha256") != outcome["placement_start_sha256"]
            or ("insert" in phases) != bool(m4.get("placement_start_sha256"))):
        raise ValueError("The placement actors, measured starts or continuous sort settings changed")
    if (any(outcome[key] != case[key] for key in ("case_id", "split", "source", "destination", "load", "actor_sha256"))
            or outcome["address"] != case["target"] or outcome["reset_count"] != 1
            or outcome["effective_heatmap_bias_mm"] != m4["heatmap_bias_mm"]
            or outcome["phase"] != report["phases"][-1]["phase"] or outcome["reason"] != report.get("reason")
            or outcome["native_files_sha256"] != native_files(output, report)
            or outcome["success"] is not _review_sort(output, report)):
        raise ValueError("The placement result differs from its original files or physical verdict")
    review_lighting(Usd.Stage.Open(report["scene"]), report, case["light"])
    if "read_verified" in phases:
        _audit_scanner(output, report, phases)
    if "insert" in phases and not (phases["lift_verified"]["step"] < phases["read_verified"]["step"]
                                  < phases["return_clear"]["step"] <= phases["insert"]["step"]):
        raise ValueError("Placement must follow the live pickup and scanner return")


def verify_results(schedule, paths, outcomes, schedule_sha256):
    cases = {row["case_id"]: row for row in schedule["cases"] if is_stock_case(row)}
    observed = {row["case_id"]: row for row in outcomes if row["case_id"] in cases}
    if not observed:
        return
    records = evidence()
    for path in paths:
        if path.name != "case_result.json":
            continue
        outcome = _read(path)
        identity = outcome["case_id"]
        if identity in observed:
            case = cases[identity]
            if observed.pop(identity) != outcome or case["actor_sha256"] != schedule["candidate"]:
                raise ValueError("The native placement result differs from the scheduled candidate")
            check_binding(case, records)
            audit_case(case, path.parent, outcome, schedule_sha256)
    if observed:
        raise ValueError("Placement grid outcomes require their original native case directories")
