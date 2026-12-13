"""Plan and review development placement probes with one vacant target per case."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shlex

from m4_campaign import file_sha256, read_schedule, write_schedule
from m4_chain_campaign import _review_sort
from m4_curriculum import ADDRESSES, NOMINAL_SORT, NOMINAL_SOURCE, PICKUP_SCENE, PROJECT, SORT_ROUTES, case, digest
from m4_evaluate import summarize, write_heatmaps
from m4_place_inventory import VIAL_PATHS
from simulation.results import write_json


GEOMETRY = PROJECT / "MyResults/M4/placement_geometry"
DIRECT_SCREEN = GEOMETRY / "vacated.MM7YCE/all_addresses.json"
F5_ALTERNATE = GEOMETRY / "f6_to_vacated_f5.SmDdGe"
TERMINAL_AUDIT = GEOMETRY / "terminal_audit.2xHCLrSM"
AB3_ROUTE = GEOMETRY.parent / "f6_g6_geometry/sort_route.json"
AB3_REPLAY = TERMINAL_AUDIT / "AB3_placement.json"
F6_NATIVE_SORT = GEOMETRY.parent / "development/placement_grid_probes.b90KHg/A_F5_sort/report.json"
WAYPOINTS = (
    GEOMETRY / "waypoint_variants/routes_short.json",
    GEOMETRY / "waypoint_variants/routes_yaw_sample.json",
    GEOMETRY / "vacated_waypoint_variants/combined.json",
    GEOMETRY / "waypoint_sweep.qiTdBz/occupied.json",
    GEOMETRY / "waypoint_sweep.qiTdBz/vacant.json",
    TERMINAL_AUDIT / "AB9_placement.json",
)
SCENE = PROJECT / PICKUP_SCENE
ROUTE = PROJECT / SORT_ROUTES
RUNNER = Path(__file__).with_name("run_m2.sh").resolve()
PROTOCOL = "m4_placement_vacated_target_v1"
SPLIT = "development"
LOAD = "vacated-target"


def _read(path):
    return json.loads(path.read_bytes())


def _base_inventory():
    from pxr import Ar, Usd

    stage = Usd.Stage.Open(str(SCENE))
    layers = sorted({
        Path(Ar.SplitPackageRelativePathOuter(layer.realPath)[0] if Ar.IsPackageRelativePath(layer.realPath)
             else layer.realPath)
        for layer in stage.GetUsedLayers() if layer.realPath
    })
    stock = [address for address, path in VIAL_PATHS.items()
             if (vial := stage.GetPrimAtPath(path)) and vial.IsActive()]
    qr = stage.GetPrimAtPath(VIAL_PATHS[NOMINAL_SOURCE]).GetAttribute("tube:qrPayload").Get()
    return {"scene": str(SCENE), "layers_sha256": {str(path): file_sha256(path) for path in layers},
            "occupied_addresses": stock, "source_qr": qr}


def _geometry(path, inputs, parents=(PICKUP_SCENE, SORT_ROUTES, NOMINAL_SORT)):
    record = _read(path)
    if record["physical_admission"] is not False or any(
        record["inputs_sha256"][str(asset)] != inputs[str(PROJECT / asset)] for asset in parents
    ):
        raise ValueError(f"Geometry evidence differs from the registered fixture or route: {path}")
    return record


def plan(args):
    args.split = SPLIT
    actor = args.place_actor.resolve(strict=True)
    base = _base_inventory()
    alternative_route = F5_ALTERNATE / "sort_route.json"
    alternate_scan = F5_ALTERNATE / "scanner_replay.json"
    alt_stock = F5_ALTERNATE / "placement_fixture/inventory.json"
    alt_scene = F5_ALTERNATE / "placement_fixture/station.usda"
    f6_sort = _read(F6_NATIVE_SORT)
    f6_frame = F6_NATIVE_SORT.with_name(f6_sort["scan"]["frame"])
    paths = (PROJECT / NOMINAL_SORT, ROUTE, DIRECT_SCREEN, *WAYPOINTS, actor,
             alternative_route, alternate_scan, alt_stock, alt_scene, AB3_ROUTE, AB3_REPLAY, F6_NATIVE_SORT, f6_frame)
    inputs = base["layers_sha256"] | {str(path): file_sha256(path) for path in paths}
    rows = _geometry(DIRECT_SCREEN, inputs)
    if (rows["source"] != NOMINAL_SOURCE or rows["destination_inventory"] != "vacant per case"
            or rows["authored_stock_count"] != len(base["occupied_addresses"])
            or [row["address"] for row in rows["destinations"]] != list(ADDRESSES)):
        raise ValueError("The geometry screen must account for the target-vacated stock at all 200 addresses")
    alternatives = {address: (path, row.get("removed_destination_vial_prim")) for path in WAYPOINTS
                    for address, row in _geometry(path, inputs)["destinations"].items()
                    if row["status"] == "geometry_path_found"}
    [alternate_data] = _read(alternative_route)
    alternate = alternate_data["sort_qualification"]
    scan = _read(alternate_scan)
    inventory = _read(alt_stock)
    if ((alternate["source"], alternate["destination"], alternate["status"]) != ("A/F6", "A/F5", "cad_route_verified")
            or scan["source"] != alternate["source"] or not scan["decoded"]
            or scan["decoded"] != alternate["expected_qr"] or scan["decoded"] != inventory["source_qr_payload"]
            or alternate["scene_sha256"] != inputs[str(alt_scene)] or inventory["scene_sha256"] != inputs[str(alt_scene)]
            or inventory["deactivated_addresses"] != ["A/F5"] or inventory["base_scene_layers_sha256"] != base["layers_sha256"]):
        raise ValueError("The alternate A/F6 source does not match its checked vacancy and barcode")
    alternate_source = {
        "grip_route": str(alternative_route), "source_qr": scan["decoded"],
        "scan_offset_deg": int(scan["archived_matched_angle_deg"]), "vacant_scene_sha256": inputs[str(alt_scene)],
    }
    f6_parents = (PICKUP_SCENE, *(path.relative_to(PROJECT) for path in (AB3_ROUTE, F6_NATIVE_SORT, f6_frame)))
    ab3 = _geometry(AB3_REPLAY, inputs, f6_parents)
    ab3_geometry = ab3["destinations"]["A/B3"]
    if (ab3["source"] != "A/F6" or "A/B3" in base["occupied_addresses"]
            or (f6_sort["source"], f6_sort["status"]) != ("A/F6", "placed_verified")
            or f6_sort["scan"]["code"] != ab3["start"]["scan_code"]
            or f6_sort["scan"]["offsets_deg"] != [ab3["start"]["scan_offset_deg"]]
            or ab3_geometry["status"] != "geometry_path_found" or ab3_geometry["removed_destination_vial_prim"]):
        raise ValueError("The A/B3 approach differs from its measured A/F6 grip or authored vacancy")
    f6_source = {"grip_route": str(AB3_ROUTE), "source_qr": ab3["start"]["scan_code"],
                 "scan_offset_deg": ab3["start"]["scan_offset_deg"]}
    alternate_pickups = {
        NOMINAL_SOURCE: ("A/F6", "direct", None, alternate_source),
        "A/B3": ("A/F6", "waypoint", AB3_REPLAY, f6_source),
    }

    cases = []
    for row in rows["destinations"]:
        address = row["address"]
        deactivated = [address] if address in base["occupied_addresses"] else []
        alternate = alternatives.get(address)
        blockers = ()
        source_variant = None
        waypoint = None
        if address in alternate_pickups:
            source, approach, waypoint, source_variant = alternate_pickups[address]
        else:
            if row["removed_destination_vial_prim"] != (VIAL_PATHS[address] if deactivated else None):
                raise ValueError(f"The geometry screen records a different inventory change at {address}")
            source = NOMINAL_SOURCE
            if row["status"] == "geometry_path_found":
                approach = "direct"
            elif (row["status"] == "direct_path_unreachable" and alternate
                  and alternate[1] == row["removed_destination_vial_prim"]):
                approach = "waypoint"
                waypoint = alternate[0]
            else:
                approach = None
                blockers = (f"{row['blocked_phase']}: {row['reason']}",)
        qualifications = {
            "geometry_only": True, "direct_screen_row": row,
            "approach": approach, "waypoint_report": str(waypoint) if waypoint else None,
            "deactivated_addresses": deactivated, "source_variant": source_variant,
        }
        cases.append(case("place", source, address, load=LOAD, blockers=blockers) | {
            "case_id": digest([PROTOCOL, args.seed, address]), "split": SPLIT, "panel": "grid",
            "pair_id": f"observed/reference/{LOAD}/{address}/place/0", "variant": "target",
            "skill": "place", "target": address, "controller": "policy", "seed": args.seed,
            "actor_sha256": inputs[str(actor)], "qualification": qualifications,
        })
    return write_schedule(args, {"inputs": inputs}, cases, kind="evaluation",
                          protocol=PROTOCOL, candidate={"place": inputs[str(actor)]},
                          base_inventory=base, grip_route=str(ROUTE), place_actor=str(actor),
                          scan_offset_deg=0)


def _manifest(path):
    manifest = read_schedule(path)
    if (manifest.get("protocol") != PROTOCOL or manifest["split"] != SPLIT or manifest["kind"] != "evaluation"
            or [row["target"] for row in manifest["cases"]] != list(ADDRESSES)):
        raise ValueError("Use a complete development-only vacated placement grid schedule")
    for filename, expected in manifest["inputs"].items():
        if file_sha256(Path(filename)) != expected:
            raise ValueError(f"A pinned development input changed: {filename}")
    return manifest


def _scenario(manifest, case):
    return case["qualification"].get("source_variant") or {
        "grip_route": manifest["grip_route"], "source_qr": manifest["base_inventory"]["source_qr"],
        "scan_offset_deg": manifest["scan_offset_deg"],
    }


def command(args):
    manifest = _manifest(args.schedule)
    selected = next(row for row in manifest["cases"] if row["target"] == args.target)
    if not selected["eligible"]:
        raise ValueError(f"Blocked placement at {args.target}: " + ", ".join(selected["blockers"]))
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    rack, slot = selected["source"].split("/")
    scenario = _scenario(manifest, selected)
    argv = [str(RUNNER), "sort", "--backend", "gpu-pgs", "--scene", manifest["base_inventory"]["scene"],
            "--grip-routes", scenario["grip_route"], "--contact-rack", rack, "--contact-slot", slot,
            "--destination", args.target, "--scan-offset", str(scenario["scan_offset_deg"]),
            "--m4-place-actor", manifest["place_actor"], "--render-scale", "1", "--output", str(output)]
    profile = selected["qualification"]
    if profile["deactivated_addresses"]:
        argv.append("--m4-vacate-destination")
    if profile["approach"] == "waypoint":
        argv.extend(("--m4-place-transfer", profile["waypoint_report"]))
    with args.inputs.open("x", encoding="utf-8") as stream:
        for name, sha in manifest["inputs"].items():
            stream.write(f"{sha}  {name}\n")
    print(shlex.join(argv))
    return 0


def _launcher_inputs(path):
    inputs = {}
    for line in path.read_text().splitlines():
        sha, name = line.split("  ", 1)
        inputs[str((PROJECT / name).resolve())] = sha
    return inputs


def _review_probe(run, launch_inputs, selected, manifest):
    report_path = run / "report.json"
    report = _read(report_path)
    base = manifest["base_inventory"]
    profile = selected["qualification"]
    scenario = _scenario(manifest, selected)
    parents = [base["scene"], scenario["grip_route"], manifest["place_actor"]]
    if profile["waypoint_report"]:
        parents.append(profile["waypoint_report"])
    launched = _launcher_inputs(launch_inputs)
    if any(launched.get(name) != manifest["inputs"][name] for name in parents):
        raise ValueError(f"Launch input hashes differ from the scheduled placement at {selected['target']}")
    physical = (report["backend"], report["physics_hz"], report["control_hz"])
    m4, scan = report["m4"], report["scan"]
    if (physical != ("gpu-pgs", 480, 120) or report["mode"] != "continuous"
            or (report["source"], report["destination"]) != (selected["source"], selected["destination"])
            or m4["actors_sha256"] != {"pick": None, "place": selected["actor_sha256"]}
            or m4["heatmap_bias_mm"] != selected["heatmap_bias_mm"] or not m4["initial_state_sha256"]
            or scan["expected_qr"] != scenario["source_qr"]):
        raise ValueError(f"The native sort does not match the scheduled placement at {selected['target']}")

    if report["status"] not in ("placed_verified", "blocked"):
        raise ValueError(f"The sort has no terminal physical verdict at {selected['target']}")
    success = _review_sort(run, report)
    angle = [scenario["scan_offset_deg"]]
    if (success or "offsets_deg" in scan) and scan.get("offsets_deg") != angle:
        raise ValueError(f"The scanner used a different test angle at {selected['target']}")
    if profile["approach"] == "waypoint" and (success or "placement_transfer" in m4):
        if m4["placement_transfer"]["geometry_report_sha256"] != manifest["inputs"][profile["waypoint_report"]]:
            raise ValueError(f"The live waypoint differs from the checked transfer at {selected['target']}")
    if profile["approach"] == "direct" and "placement_transfer" in m4:
        raise ValueError("The direct placement used an alternate transfer")

    removed = profile["deactivated_addresses"]
    expected_stock = [address for address in base["occupied_addresses"] if address not in removed]
    scene = Path(report["scene"]).resolve()
    if removed:
        fixture_dir = run / "placement_fixture"
        receipt = fixture_dir / "inventory.json"
        fixture = _read(receipt)
        if (scene != (fixture_dir / "station.usda").resolve() or Path(fixture["scene"]).resolve() != scene
                or fixture["mode"] != "vacate_target_only" or fixture["scene_sha256"] != file_sha256(scene)
                or fixture["source"] != selected["source"] or fixture["destination"] != selected["destination"]
                or fixture["source_qr_payload"] != scenario["source_qr"] or fixture["deactivated_addresses"] != removed
                or fixture["base_scene"] != base["scene"] or fixture["base_scene_layers_sha256"] != base["layers_sha256"]
                or fixture["occupied_before"] != base["occupied_addresses"] or fixture["occupied_after"] != expected_stock
                or report["placement_fixture"] != {
                    "receipt": "placement_fixture/inventory.json", "scene_sha256": fixture["scene_sha256"],
                    "deactivated_addresses": removed,
                }):
            raise ValueError(f"The live inventory derivative differs from the scheduled stock at {selected['target']}")
        if "vacant_scene_sha256" in scenario and fixture["scene_sha256"] != scenario["vacant_scene_sha256"]:
            raise ValueError(f"The alternate pickup used different scene bytes at {selected['target']}")
    elif scene != Path(base["scene"]) or "placement_fixture" in report:
        raise ValueError("The nominally vacant placement requires the authored fixture")
    if report["stock"] != len(expected_stock):
        raise ValueError("The native body count differs from the scheduled stock")

    return {
        "case_id": selected["case_id"], "success": success, "split": SPLIT, "address": selected["target"],
        "backend": physical[0], "physics_hz": physical[1], "control_hz": physical[2],
        "initial_state_sha256": m4["initial_state_sha256"], "actor_sha256": selected["actor_sha256"],
        "phase": "placement", "reason": report.get("reason"), "stock_body_count": report["stock"],
        "deactivated_addresses": removed, "report": str(report_path), "report_sha256": file_sha256(report_path),
        "launch_inputs_sha256": file_sha256(launch_inputs), "scene_sha256": file_sha256(scene),
        "seating": report.get("seating"),
        "station_prim": report["station_prim"], "station_origin_m": report["station_origin_m"],
    }


def review(args):
    manifest = _manifest(args.schedule)
    by_address = {row["target"]: row for row in manifest["cases"]}
    results = []
    for run, inputs in args.run:
        run = run.resolve(strict=True)
        selected = by_address[_read(run / "report.json")["destination"]]
        if not selected["eligible"]:
            raise ValueError(f"The development schedule blocks placement at {selected['target']}")
        results.append(_review_probe(run, inputs, selected, manifest))
    report = summarize(manifest["cases"], results)
    report.update(split=SPLIT, protocol=PROTOCOL, candidate=manifest["candidate"],
                  status="runnable_cases_reported" if len(results) == manifest["counts"]["runnable"] else "incomplete",
                  geometry_approaches=dict(Counter(row["qualification"]["approach"] or "blocked"
                                                  for row in manifest["cases"])),
                  audited_native_results=results)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "report.json", report)
    write_heatmaps(report, args.output)
    print(args.output / "report.json")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    planning = sub.add_parser("plan")
    planning.add_argument("--place-actor", required=True, type=Path)
    planning.add_argument("--seed", default=0, type=int)
    planning.set_defaults(run_command=plan)
    probe = sub.add_parser("command")
    probe.add_argument("--schedule", required=True, type=Path)
    probe.add_argument("--target", required=True, choices=ADDRESSES)
    probe.add_argument("--inputs", required=True, type=Path, help="Fresh SHA sidecar for the native launch")
    probe.set_defaults(run_command=command)
    reporting = sub.add_parser("review")
    reporting.add_argument("--schedule", required=True, type=Path)
    reporting.add_argument("--run", nargs=2, action="append", default=[], type=Path, metavar=("RUN", "INPUTS"))
    reporting.set_defaults(run_command=review)
    for action in (planning, probe, reporting):
        action.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    raise SystemExit(arguments.run_command(arguments))
