"""Plan M4 cases, audit live-contact outcomes and request a curriculum revision."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from m2_layout import (
    INSTALLATIONS,
    LIGHTS,
    PROJECT,
    REGISTERED_FIXTURE,
    overview_catalog,
)
from m4_curriculum import (
    ADDRESSES,
    PICKUP_SCENE,
    RAPP,
    digest,
    evidence,
    revise_with_agent,
    training_cases,
)
from m4_evaluate import (
    CHAIN_SIGNIFICANCE_ALPHA,
    case_actors,
    evaluation_cases,
    summarize,
    write_heatmaps,
)
from simulation.results import create_run_directory, write_json

SCHEMA = "m4_schedule_v1"


def read_schedule(path):
    manifest = json.loads(path.read_bytes())
    cases = manifest["cases"]
    if (
        manifest["schema"] != SCHEMA
        or digest(cases) != manifest["schedule_sha256"]
        or any(row["split"] != manifest["split"] for row in cases)
    ):
        raise ValueError(f"Invalid M4 schedule or schedule digest in {path}")
    return manifest


def select_case(path, case_id):
    """Load one runnable row from a digested schedule."""
    return scheduled_case(read_schedule(path), case_id)


def scheduled_case(manifest, case_id):
    matches = [row for row in manifest["cases"] if row["case_id"] == case_id]
    if len(matches) != 1:
        raise ValueError(f"Schedule must contain one row for {case_id}")
    case = matches[0]
    if not case["eligible"]:
        raise ValueError(f"Blocked case {case_id}: " + ", ".join(case["blockers"]))
    if case["kind"] == "sort-exchange" and case["qualification"] and "support_recipe_sha256" in case["qualification"]:
        recipe = Path(__file__).with_name("support_recipe.json")
        if (case["split"] != "development" or not recipe.is_file()
                or file_sha256(recipe) != case["qualification"]["support_recipe_sha256"]):
            raise ValueError("This release requires its pinned development runner")
    return case


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_schedule(args, records, cases, *, kind, **metadata):
    runnable = sum(row["eligible"] for row in cases)
    blocked = len(cases) - runnable
    status = (
        "runnable" if not blocked else "partially_runnable" if runnable else "blocked"
    )
    manifest = {
        "schema": SCHEMA,
        "kind": kind,
        "split": args.split,
        "seed": args.seed,
        "inputs": records["inputs"],
        "status": status,
        "counts": {"planned": len(cases), "runnable": runnable, "blocked": blocked},
        "cases": cases,
        "schedule_sha256": digest(cases),
        **metadata,
    }
    output = create_run_directory(args, "m4") / "schedule.json"
    write_json(output, manifest)
    print(f"{output} ({runnable} runnable, {blocked} blocked)")
    return 0 if runnable else 1


def plan_train(args):
    records = evidence()
    revision = json.loads(args.revision.read_bytes()) if args.revision else None
    if revision is not None and args.split != "train":
        raise ValueError("Revision sampling only applies to training starts")
    cases = training_cases(
        records,
        args.stage,
        args.count,
        args.seed,
        revision,
        skill=args.skill,
        split=args.split,
        bounded_heatmap_bias=args.bounded_heatmap_bias,
    )
    return write_schedule(
        args,
        records,
        cases,
        kind="training",
        revision_sha256=digest(revision) if revision is not None else None,
    )


def plan_eval(args):
    from m4_chain_recipe import recipe_inputs, recipe_table

    if bool(args.pick_actor) != bool(args.place_actor):
        raise ValueError("Provide both actor artifacts to pin an evaluation candidate")
    if args.split == "sealed" and (not args.pick_actor or args.panel):
        raise ValueError(
            "A sealed plan requires both actors and the complete evaluation schedule"
        )
    actors = (
        {
            skill: file_sha256(path)
            for skill, path in (("pick", args.pick_actor), ("place", args.place_actor))
        }
        if args.pick_actor
        else None
    )
    records = evidence()
    setup_file = args.checked_setups
    setups = json.loads(setup_file.read_bytes()) if setup_file else {}
    recipes = setups.get("chain/starts", [])
    table = recipe_table(recipes, args.split)
    records["inputs"] = recipe_inputs(table, records["inputs"])
    if args.placement_route:
        from m4_stock_grid import checked_setups

        placement = checked_setups(args.placement_route, records)
        if setups.keys() & placement.keys():
            raise ValueError("The checked setup file and placement routes specify the same grid row")
        setups.update(placement)
    cases = evaluation_cases(
        records, seed=args.seed, repeats=args.repeats, split=args.split, checked_setups=setups, chain_recipes=table
    )
    if args.panel:
        cases = [row for row in cases if row["panel"] in args.panel]
    for row in cases:
        if (row["kind"] == "sort-exchange" and "chain_recipe" not in row
                and row["qualification"] and "exchange_plan" in row["qualification"]):
            from m4_chain_campaign import exchange_plan_for_case

            path = exchange_plan_for_case(row)
            records["inputs"][str(path.relative_to(PROJECT))] = file_sha256(path)
    if actors:
        for case in cases:
            if case["controller"] == "policy":
                case["actor_sha256"] = case_actors(case, actors)
    return write_schedule(
        args, records, cases, kind="evaluation", candidate=actors,
        **({"chain_recipes": recipes} if recipes else {}),
        repeats=args.repeats, chain_significance_alpha=CHAIN_SIGNIFICANCE_ALPHA,
        checked_setups_sha256=file_sha256(setup_file) if setup_file else None,
    )


def plan_place_grid(args):
    """Schedule CAD-checked development probes without granting full-task admission."""
    from m4_stock_grid import checked_setups

    records = evidence()
    setups = checked_setups(args.placement_route, records)
    actors = {"pick": file_sha256(args.pick_actor), "place": file_sha256(args.place_actor)}
    cases = []
    for row in evaluation_cases(records, seed=args.seed, repeats=1, split="development", checked_setups=setups):
        if row["panel"] != "grid" or row["skill"] != "place":
            continue
        checked = bool(row["qualification"])
        cases.append({**row, "actor_sha256": actors, "eligible": checked,
                      "blockers": [] if checked else ["No checked placement stock, survey and scanner route"]})
    return write_schedule(args, records, cases, kind="evaluation", candidate=actors, repeats=1,
                          scope="Development placement with checked destination stock", full_task_rapp_admitted=False)


def translated_grid_route(routes, census, address, load):
    """Use a separately screened isolated grip only on the single-vial reset."""
    if load == "sparse" and "isolated_route" in census[address]:
        return census[address]["isolated_route"]
    return routes[address]


def translated_grid_geometry(folder, records, overview, optical_sha256):
    """Bind one CAD screen to its station layers, survey views and nominal pickup parents."""
    from pxr import Ar, Usd

    report_path, routes_path = (folder / name for name in ("report.json", "routes.json"))
    report_data, routes_data = report_path.read_bytes(), routes_path.read_bytes()
    report, routes = json.loads(report_data), json.loads(routes_data)
    layout = report["installation"]
    if layout not in INSTALLATIONS or layout == "observed":
        raise ValueError("The pickup geometry must name one registered translated installation")
    scene = (PROJECT / PICKUP_SCENE).with_name(f"{layout}.usda")
    scene_sha256 = file_sha256(scene)
    if (
        (PROJECT / report["scene"]).resolve() != scene
        or report["scene_sha256"] != scene_sha256
        or report["source_evidence_sha256"] != records["inputs"]
        or report["stock"] != "dense CAD screen"
        or report["physical_admission"] is not False
    ):
        raise ValueError("The translated geometry does not match the current station and nominal evidence")
    census = {row["address"]: row for row in report["rows"]}
    verified = {address for address, row in census.items() if row["status"] == "geometry_verified"}
    by_address = {f"{route['rack']}/{route['slot']}": route for route in routes}
    if (set(census) != set(ADDRESSES) or len(census) != len(report["rows"])
            or any("isolated_route" in row and address not in verified for address, row in census.items())
            or set(by_address) != verified or len(by_address) != len(routes)):
        raise ValueError("The translated geometry must account for each address without duplicate routes")
    xy_mm = [1000 * value for value in INSTALLATIONS[layout]]
    for address, route in by_address.items():
        cousin = route["m4_cousin"]
        nominal = records["pickup_routes"][address]
        checked = route["fine_replay"]
        measured = census[address]
        if (
            (cousin["installation"], cousin["scene"], cousin["scene_sha256"]) != (layout, report["scene"], scene_sha256)
            or cousin["reference_route_sha256"] != nominal["route_sha256"]
            or cousin["qualification"] != "geometry_only"
            or any(abs(actual - expected) > 1e-9 for actual, expected in zip(cousin["offset_mm"], [*xy_mm, 0.0], strict=True))
            or not (route["pick_lift_path"] and checked["passed"])
            or checked != {key: measured[key] for key in checked}
        ):
            raise ValueError(f"The translated pickup route differs from its checked parent for {address}")
        if "isolated_route" in measured:
            alternative = measured["isolated_route"]
            binding = cousin | {"qualification": "isolated_geometry_only", "parent_sha256": digest(route)}
            if (alternative["m4_cousin"] != binding
                    or any(alternative.get(k) != route.get(k) for k in (
                        "rack", "slot", "closed_gap_m", "pickup_effort_limit_n", "lift_time_scale"))
                    or not (alternative["pick_lift_path"] and alternative["fine_replay"]["passed"])):
                raise ValueError(f"Isolated grip differs from its checked fixture or parent at {address}")
    survey = overview or REGISTERED_FIXTURE / "overviews" / f"{layout}.json"
    views = overview_catalog(scene, survey)
    if {row["light"] for row in views if row["passed"] and row["visible_slots"] == len(ADDRESSES)} != set(LIGHTS):
        raise ValueError("The translated overview must supply checked all-slot views for every planned light")
    stage = Usd.Stage.Open(str(scene))
    layers = {
        layer.realPath for layer in stage.GetUsedLayers() if layer.realPath
    }
    layer_files = {Ar.SplitPackageRelativePathOuter(path)[0] if Ar.IsPackageRelativePath(path) else path
                   for path in layers}
    geometry = {
        "installation": layout, "scene": str(scene), "scene_sha256": scene_sha256, "xy_mm": xy_mm,
        "scene_layers_sha256": {name: file_sha256(Path(name)) for name in sorted(layer_files)},
        "geometry_report": str(report_path.resolve()), "geometry_report_sha256": hashlib.sha256(report_data).hexdigest(),
        "route_archive": str(routes_path.resolve()), "route_archive_sha256": hashlib.sha256(routes_data).hexdigest(),
        "optical_sha256": optical_sha256,
        "overview_catalog": str(survey.resolve()), "overview_catalog_sha256": file_sha256(survey),
    }
    return geometry, census, by_address


def translated_pickup_receipt(case):
    return case["translated_pickup"] | {field: case[field] for field in ("layout", "xy_mm", "load", "light")}


def plan_pickup_grid(args):
    """Cross pickup routes with measured optical coverage and both stock resets."""
    records = evidence()
    optical_path = RAPP / "slots.csv"
    optical_data = (PROJECT / optical_path).read_bytes()
    optical_sha256 = hashlib.sha256(optical_data).hexdigest()
    geometry = None
    layout = "observed"
    if args.translated_geometry:
        geometry, census, by_address = translated_grid_geometry(
            args.translated_geometry, records, args.overview_catalog, optical_sha256,
        )
        layout = geometry["installation"]
        geometry_sha256 = digest(geometry)
    elif args.overview_catalog:
        raise ValueError("An override survey requires translated geometry")
    records["inputs"][str(optical_path)] = optical_sha256
    if geometry is not None:
        records["inputs"].update(geometry["scene_layers_sha256"])
        records["inputs"].update(
            {geometry[key]: geometry[f"{key}_sha256"] for key in ("geometry_report", "route_archive", "overview_catalog")}
        )
    optical = {
        (f"{row['rack']}/{row['slot']}", row["light"]): row
        for row in csv.DictReader(optical_data.decode().splitlines()) if row["layout"] == layout
    }
    actor = None if args.scripted else file_sha256(args.pick_actor)
    controller = "scripted" if args.scripted else "policy"
    cases = []
    for row in evaluation_cases(records, seed=args.seed, repeats=1, split="development"):
        if (row["panel"], row["layout"], row.get("skill")) != ("grid", layout, "pick"):
            continue
        address, light = row["source"], row["light"]
        projection = optical[address, light]
        valid_optics = float(projection["side_lamp_scale"]) == LIGHTS[light] and all(
            projection[field] == "True" for field in ("tag_registration", "in_crop", "correct_address", "pick_projection")
        )
        pickup = records["pickup_routes"].get(address)
        blockers = []
        if not pickup:
            blockers.append("No qualified dense-stock pickup route")
        elif geometry is not None and address not in by_address:
            blockers.append(f"Translated CAD route blocked: {census[address]['reason']}")
        if not valid_optics:
            blockers.append("No checked optical projection for this address and light")
        stock = "derived_isolated_target" if row["load"] == "sparse" else "qualified_dense_route"
        case = {**row, "eligible": not blockers, "blockers": blockers, "actor_sha256": actor,
                "pickup_qualification": pickup, "optical_evidence": str(optical_path), "stock_evidence": stock}
        if geometry is not None or args.scripted:
            case.update(case_id=digest([case["case_id"], controller]), controller=controller)
        if geometry is not None:
            route = translated_grid_route(by_address, census, address, row["load"]) if address in by_address else None
            if route is not None and route["m4_cousin"]["qualification"] == "isolated_geometry_only":
                case.update(case_id=digest([case["case_id"], digest(route)]))
            case.update(
                stock_evidence="translated_dense_cad" if row["load"] == "dense" else stock,
                translated_pickup={
                    "geometry_sha256": geometry_sha256,
                    "scene_sha256": geometry["scene_sha256"],
                    "route_sha256": digest(route) if route is not None else None,
                },
            )
        cases.append(case)
    return write_schedule(args, records, cases, kind="evaluation", candidate={"pick": actor}, repeats=1,
                          scope=f"Pickup phase at the {layout} installation", full_task_rapp_admitted=False,
                          **({"translated_pickup_geometry": geometry} if geometry is not None else {}))


def read_results(paths, manifest):
    cases = {row["case_id"]: row for row in manifest["cases"]}
    outcomes = {}
    inputs = {}
    for path in paths:
        data = path.read_bytes()
        inputs[str(path.resolve())] = hashlib.sha256(data).hexdigest()
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        else:
            rows = json.loads(data)
            if isinstance(rows, dict):
                rows = [rows]
        for index, row in enumerate(rows):
            ident = row["case_id"]
            case = cases.get(ident)
            if case is None or not case["eligible"] or ident in outcomes:
                raise ValueError(f"Unexpected, blocked or duplicate result for {ident}")
            if row.get("split", manifest["split"]) != manifest["split"]:
                raise ValueError(
                    f"Result split differs from the planned split for {ident}"
                )
            if type(row["success"]) is not bool or (
                row["backend"] not in ("PhysX Direct GPU PGS", "gpu-pgs")
                or (row["physics_hz"], row["control_hz"]) != (480, 120)
            ):
                raise ValueError(
                    f"Result lacks an independent 480/120 Hz GPU PGS verdict for {ident}"
                )
            if "actor_sha256" in case and case["actor_sha256"] != row.get(
                "actor_sha256"
            ):
                raise ValueError(
                    f"Result has a different actor from the evaluation candidate for {ident}"
                )
            if case["kind"] == "sort-exchange":
                from m4_chain_campaign import (
                    audit_case, case_directory, check_exchange_commands, check_release_evidence, exchange_plan_for_case,
                )

                plan = exchange_plan_for_case(case).resolve()
                if "exchange_plan_sha256" in row and row["exchange_plan_sha256"] != file_sha256(plan):
                    raise ValueError(f"Result has a different exchange plan for {ident}")
                if path.name == "case_results.json":
                    folder = case_directory(path.parent, index, case)
                    native = json.loads((folder / "case_result.json").read_bytes())
                    if audit_case(case, folder, native, manifest["candidate"]) != row:
                        raise ValueError(f"Aggregate exchange result differs from its native transaction for {ident}")
                else:
                    chain = json.loads((path.parent / "chain.json").read_bytes())
                    check_release_evidence(case, path.parent, json.loads((path.parent / "report.json").read_bytes()))
                    if chain["exchange"]:
                        exchange = json.loads((path.parent / chain["exchange"]).read_bytes())
                        check_exchange_commands(exchange, plan)
            if "translated_pickup" in case and (
                row.get("translated_pickup") != translated_pickup_receipt(case)
                or row.get("address") != case["source"]
                or row.get("phase") != "pickup"
                or row.get("effective_heatmap_bias_mm") != case["heatmap_bias_mm"]
                or not row.get("initial_state_sha256")
                or row.get("measurement", {}).get("success") is not row["success"]
            ):
                raise ValueError(f"Result does not close the planned translated pickup for {ident}")
            outcomes[ident] = row
    return list(outcomes.values()), inputs


def report(args):
    from m4_stock_grid import verify_results

    manifest = read_schedule(args.schedule)
    if manifest["kind"] != "evaluation":
        raise ValueError("The directional report requires an evaluation schedule")
    cases = manifest["cases"]
    results, inputs = read_results(args.results, manifest)
    verify_results(manifest, args.results, results, file_sha256(args.schedule))
    summary = summarize(cases, results)
    paired_complete = all(
        entry["complete"]
        for panel in ("switch", "drift", "chain")
        for entry in summary[panel].values()
    )
    summary.update(
        {
            "status": "all_cases_reported"
            if paired_complete and len(cases) == len(results)
            else "incomplete",
            "split": manifest["split"],
            "candidate": manifest["candidate"],
            "result_files": inputs,
        }
    )
    output = create_run_directory(args, "m4")
    write_json(output / "report.json", summary)
    write_heatmaps(summary, output)
    print(output / "report.json")
    return 0


def revise(args):
    from astra_station import transport

    manifest = read_schedule(args.schedule)
    if manifest["split"] != "development":
        raise ValueError("Revisions require a development schedule")
    config = json.loads(args.agent_config.read_bytes())
    if "transport" not in config:
        raise ValueError("The decision transport must be explicit in --agent-config")
    agent = transport.make(config)
    previous = json.loads(args.previous.read_bytes()) if args.previous else None
    results, inputs = read_results(args.results, manifest)
    cases = {row["case_id"]: row for row in manifest["cases"]}
    development = []
    for row in results:
        case = cases[row["case_id"]]
        if case.get("controller") == "scripted":
            continue
        address = case.get("target") or case["destination"] or case["source"]
        if row["address"] != address:
            raise ValueError(
                f"Development result address differs from its case at {row['case_id']}"
            )
        development.append(
            {key: row[key] for key in ("address", "success", "phase", "reason")}
            | {"split": "development", "case_id": row["case_id"]}
        )
    trainable_addresses = evidence()["pickup_routes"].keys()
    output = create_run_directory(args, "m4") / "revision.json"
    revision = revise_with_agent(
        agent, previous, development, trainable_addresses=trainable_addresses
    )
    write_json(
        output,
        {
            **revision,
            "schedule_sha256": manifest["schedule_sha256"],
            "result_files": inputs,
        },
    )
    print(output)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser(
        "plan-train", help="Plan qualified training or development starts"
    )
    train.set_defaults(run=plan_train)
    train.add_argument("--stage", type=int, choices=(1, 2, 3, 4), required=True)
    train.add_argument("--skill", choices=("pick", "place"), default="pick")
    train.add_argument("--count", type=int, required=True)
    train.add_argument("--split", choices=("train", "development"), default="train")
    train.add_argument("--revision", type=Path)
    train.add_argument("--bounded-heatmap-bias", action="store_true")
    evaluate = commands.add_parser(
        "plan-eval", help="Plan paired tests and the coverage grid"
    )
    evaluate.set_defaults(run=plan_eval)
    evaluate.add_argument("--repeats", type=int, required=True)
    evaluate.add_argument(
        "--split", choices=("development", "sealed"), default="development"
    )
    evaluate.add_argument(
        "--panel", choices=("switch", "drift", "grid", "chain"), action="append"
    )
    evaluate.add_argument("--pick-actor", type=Path)
    evaluate.add_argument("--place-actor", type=Path)
    evaluate.add_argument("--checked-setups", type=Path, help="Checked midpoint, grid and chain fixture records")
    evaluate.add_argument("--placement-route", type=Path, action="append", help="Bind a CAD-checked stock route")
    place_grid = commands.add_parser("plan-place-grid", help="Plan live development placement on checked stock")
    place_grid.set_defaults(run=plan_place_grid, split="development")
    place_grid.add_argument("--placement-route", type=Path, action="append", required=True)
    place_grid.add_argument("--pick-actor", type=Path, required=True)
    place_grid.add_argument("--place-actor", type=Path, required=True)
    pickup_grid = commands.add_parser("plan-pickup-grid", help="Plan a development pickup grid across lights and stock")
    pickup_grid.set_defaults(run=plan_pickup_grid, split="development")
    controller = pickup_grid.add_mutually_exclusive_group(required=True)
    controller.add_argument("--pick-actor", type=Path)
    controller.add_argument("--scripted", action="store_true", help="Plan zero-residual pickup controls")
    pickup_grid.add_argument("--translated-geometry", type=Path, help="Directory with the translated CAD report and routes")
    pickup_grid.add_argument("--overview-catalog", type=Path, help="Pin a checked survey ordering for the translated scene")
    reporting = commands.add_parser(
        "report", help="Compute reports and heatmaps from live outcomes"
    )
    reporting.set_defaults(run=report)
    revision = commands.add_parser(
        "revise", help="Request one reward or sampling change"
    )
    revision.set_defaults(run=revise)
    revision.add_argument(
        "--agent-config",
        type=Path,
        required=True,
        help="Explicit station transport JSON",
    )
    revision.add_argument("--previous", type=Path)
    for command in (train, evaluate, pickup_grid, place_grid):
        command.add_argument("--seed", type=int, required=True)
    for command in (reporting, revision):
        command.add_argument("--schedule", type=Path, required=True)
        command.add_argument(
            "--results",
            type=Path,
            nargs="+",
            action="extend",
            default=[],
            help="Result JSON or JSONL paths",
        )
    for command in (train, evaluate, pickup_grid, place_grid, reporting, revision):
        command.add_argument(
            "--output", type=Path, required=True, help="Fresh output directory"
        )
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
