"""M4 case schedules and development-only reward and sampling revisions."""

import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

from m2_layout import LIGHTS, PROJECT, SLOTS


ADDRESSES = tuple(f"{rack}/{slot}" for rack, _, _, slot in SLOTS)
NOMINAL_SOURCE, NOMINAL_DESTINATION = "A/F5", "A/G5"
M2 = Path("MyResults/M2")
M3 = Path("MyResults/M3")
RAPP = M2 / "inner_grip/shaft_11p8/review_20261209/contact_geometry_checkpoint_v6"
M2_SLOTS = M2 / "short_checks_20261210/slots.csv"
SORT_ROUTES = M2 / "corner_grip_20261210/registered_sort_route.json"
EDGE = M2 / "edge_pickup_20261210"
PICKUP_SCENE = M2 / "inner_grip/shaft_11p8/station.usda"
NOMINAL_SORT = M3 / "sort_verified/report.json"
DEFAULT_WEIGHTS = dict(alignment=1.0, lift=1.0, smoothness=0.01, neighbor_motion=0.05)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _address(row):
    return f"{row['rack']}/{row['slot']}"


def _edge_pickups(read):
    nominal_file, recovered_file = EDGE / "selected_routes.json", EDGE / "recovered_routes.json"
    nominal = {_address(row): row for row in json.loads(read(nominal_file))}
    recovered = {_address(row): row for row in json.loads(read(recovered_file))}
    runs = ("verify_shard0", "verify_shard1", "retry", "k2_retry")
    retry_inputs = {"retry": EDGE / "retry_candidates.json", "k2_retry": EDGE / "k2_candidates.json"}
    tested_candidates = {run: json.loads(read(path)) for run, path in retry_inputs.items()}
    measurements = {}
    for run in runs:
        config_path, slots_path = EDGE / run / "run.json", EDGE / run / "grip_slots.json"
        config = json.loads(read(config_path))
        if (not config["scene"].endswith("/" + str(PICKUP_SCENE))
                or (config["backend"], config["physics_hz"], config["control_hz"]) != ("gpu-pgs", 480, 120)
                or config["stock"] != "test vial and up to eight occupied adjacent cells"):
            raise ValueError(f"Unexpected physical context in {config_path}")
        if run.startswith("verify_") and not config["routes"].endswith("/" + str(nominal_file)):
            raise ValueError(f"The native run used a different route file in {config_path}")
        for index, row in enumerate(json.loads(read(slots_path))):
            if run.startswith("verify_") and row["parameter"] == "nominal":
                key = (_address(row), "fresh full sweep", None)
            elif not run.startswith("verify_") and row["parameter"] == "route":
                key = (_address(row), run, row["candidate"])
            else:
                continue
            if key in measurements:
                raise ValueError(f"More than one native pickup record for {key}")
            measurements[key] = slots_path, index, row

    indexed = {f"{rack}/{slot}": (rack, row, col) for rack, row, col, slot in SLOTS}
    qualified = {}
    for row in csv.DictReader(read(EDGE / "slots.csv").decode().splitlines()):
        if row["pass_across_fresh_and_retry"] != "True":
            continue
        address = _address(row)
        run, candidate = row["passing_run"], row["passing_candidate"] or None
        pick = nominal[address] if candidate is None else recovered[address]
        route_file = nominal_file if candidate is None else recovered_file
        record_file, index, measured = measurements[address, run, candidate]
        tested_file = nominal_file
        if candidate is not None:
            tested_file = retry_inputs[run]
            tested = tested_candidates[run][measured["value"]]
            if pick != {**tested, "qualification_source": run}:
                raise ValueError(f"Recovery for {address} does not match its physical trial")
        if not (pick["pick_lift_path"] and pick["fine_replay"]["passed"]
                and measured["grasp_trajectory_tested"] and measured["arm_gravity_control"]
                and measured["picked_with_opposed_finger_load"] and measured["held_at_return_check"]
                and measured["seated_with_floor_support"]):
            raise ValueError(f"Missing a passing native pickup and CAD route for {address}")
        rack, r, c = indexed[address]
        stock = [slot for slot, (k, i, j) in indexed.items()
                 if k == rack and abs(i - r) <= 1 and abs(j - c) <= 1]
        qualified[address] = {
            "address": address, "route_file": str(route_file), "route_candidate": pick.get("candidate"),
            "route_sha256": digest(pick), "scene": str(PICKUP_SCENE),
            "backend": "gpu-pgs", "physics_hz": 480, "control_hz": 120,
            "hold_seconds": measured["hold_s"], "arm_gravity_control": True,
            "stock": {"scope": "addressed test vial and occupied adjacent cells",
                      "occupied_addresses": stock},
            "tested_route_file": str(tested_file), "contact_file": str(record_file), "contact_row": index,
        }
    return qualified


def load_pickup_route(entry, project=PROJECT):
    """Load the exact route referenced by a phase-specific qualification record."""
    rows = json.loads((project / entry["route_file"]).read_bytes())
    route = next(row for row in rows if _address(row) == entry["address"]
                 and row.get("candidate") == entry["route_candidate"])
    if digest(route) != entry["route_sha256"]:
        raise ValueError(f"The route changed after qualification for {entry['address']}")
    return route


def evidence(project=PROJECT):
    """Read route and physical qualification records without promoting local probes."""
    inputs = {}

    def read(path):
        data = (project / path).read_bytes()
        inputs[str(path)] = hashlib.sha256(data).hexdigest()
        return data

    catalog = json.loads(read(RAPP / "catalog.json"))
    rapp = json.loads(read(RAPP / "rapp.json"))
    conditions = catalog["conditions"]
    admitted = {(row["layout"], row["light"]) for row in catalog["admitted"]}
    if admitted != {(row["layout"], row["light"])
                    for row in rapp["qualified_operating_conditions"]}:
        raise ValueError("RAPP and the operating catalog disagree on admitted conditions")
    full_settings = rapp["full_task_tested_settings"]
    for row in conditions:
        layout, light = row["layout"], row["light"]
        expected = (layout, light) in admitted
        if row["admitted"] != expected or (expected and (
            row["counts"]["qualified"] != len(ADDRESSES)
            or [row["xy_mm"], LIGHTS[light]] not in full_settings
        )):
            raise ValueError(f"Inconsistent full-task evidence for {layout}/{light}")

    slots = {}
    for row in csv.DictReader(read(M2_SLOTS).decode().splitlines()):
        address = f"{row['rack']}/{row['slot']}"
        slots[address] = {name: row[name] == "True" for name in (
            "authored_occupant", "cycle_pass", "centered_release_floor_pass",
            "stationary_rgb_match",
        )}
    if set(slots) != set(ADDRESSES):
        raise ValueError("The nominal M2 records must account for both 100-slot racks")

    registered = sorted({f"{row['rack']}/{row['slot']}" for row in json.loads(read(SORT_ROUTES))})
    sort = json.loads(read(NOMINAL_SORT))
    scan = sort["scan"]
    receipt = json.loads(read(NOMINAL_SORT.with_name("inventory.json")))
    if ((sort["source"], sort["destination"]) != (NOMINAL_SOURCE, NOMINAL_DESTINATION)
            or sort["status"] != "placed_verified" or sort["mode"] != "continuous"
            or (sort["backend"], sort["physics_hz"], sort["control_hz"]) != ("gpu-pgs", 480, 120)
            or not scan["code"] or scan["code"] != scan["expected_qr"]
            or not any(row["code"] == scan["code"] and row["frame"] == scan["frame"]
                       and row["rendered_frames"] > 0 for row in scan["observations"])
            or sort["seating"]["floor_contact_samples"] != 20
            or receipt != {"source": sort["source"], "destination": sort["destination"],
                           "status": sort["status"], "code": scan["code"]}):
        raise ValueError("The M3 nominal sort does not support the M4 reference")
    read(NOMINAL_SORT.with_name(scan["frame"]))
    exchanges = {}
    for folder, count in (("exchange_empty_03", 0), ("exchange_partial_6_02", 6)):
        path = M3 / folder / "report.json"
        record = json.loads(read(path))
        if (record["status"] != "exchange_verified"
                or (record["backend"], record["physics_hz"], record["control_hz"]) != ("gpu-pgs", 480, 120)
                or sorted(map(len, record["inventory"].values())) != [count] * 2):
            raise ValueError(f"The M3 exchange evidence differs from the {count}-vial reference")
        exchanges[str(count)] = str(path)

    pickups = _edge_pickups(read)

    return {
        "inputs": inputs,
        "conditions": [{"layout": row["layout"], "xy_mm": row["xy_mm"],
                        "light": row["light"], "admitted": row["admitted"]} for row in conditions],
        "rapp": {key: rapp[key] for key in (
            "training_sampler_enabled", "full_task_tested_settings", "range_rule",
            "unmeasured_real_distributions", "component_tested_settings",
        )},
        "slots": slots,
        "registered_sources": registered,
        "pickup_routes": pickups,
        "verified_sort": {"source": sort["source"], "destination": sort["destination"],
                          "code": scan["code"], "report": str(NOMINAL_SORT)},
        "verified_exchanges": exchanges,
    }


def case(kind, source, destination=None, *, condition=None, load="authored", bias=(0.0, 0.0), blockers=()):
    return {
        "kind": kind, "source": source, "destination": destination,
        "layout": "observed" if condition is None else condition["layout"],
        "xy_mm": [0.0, 0.0] if condition is None else condition["xy_mm"],
        "light": "reference" if condition is None else condition["light"],
        "load": load, "heatmap_bias_mm": list(bias),
        "eligible": not blockers, "blockers": list(blockers),
    }


def case_seed(seed, split, identity):
    return int(digest([seed, split, identity])[:8], 16)


def training_cases(records, stage, count, seed, revision=None, *, skill="pick", split="train",
                   bounded_heatmap_bias=False):
    """Sample only supported starts. Stage 4 continues from actual live sort pickup."""
    if stage not in (1, 2, 3, 4) or skill not in ("pick", "place"):
        raise ValueError("Expected an M4 stage from 1 to 4 and a pick or place skill")
    if split not in ("train", "development") or count < 1:
        raise ValueError("Expected a positive training or development case count")
    contract = records["verified_sort"]
    if stage == 4 or skill == "place":
        # Placement samples traverse pickup and live scan before the policy's turn.
        options = [case("sort", contract["source"], contract["destination"])]
    elif stage == 1:
        options = [case("pick", contract["source"])]
    else:
        options = [{**case("pick", address, load="dense"), "pickup_qualification": qualification}
                   for address, qualification in records["pickup_routes"].items()]
    if not options:
        raise ValueError("No registered live-contact route can run this training stage")
    sampling = revision["sampling_weights"] if revision and split == "train" else {}
    rng = random.Random(case_seed(seed, split, [stage, skill]))
    if stage == 2 and skill == "pick" and not sampling:
        full_passes, remainder = divmod(count, len(options))
        population = options
        options = [row for _ in range(full_passes) for row in rng.sample(population, len(population))]
        options.extend(rng.sample(population, remainder))
    else:
        options = rng.choices(options, weights=[sampling.get(row["source"], 1.0) for row in options], k=count)
    biases = [(0.0, 0.0)]
    if bounded_heatmap_bias and stage > 1:
        component = records["rapp"]["component_tested_settings"]
        biases.extend((x, 0.0) for x in component["heatmap_bias_x"]["passed_all_tested_sites"])
        biases.extend((0.0, y) for y in component["heatmap_bias_y"]["passed_all_tested_sites"])
    result = []
    for index, option in enumerate(options):
        identity = [stage, skill, seed, index]
        bias = list(rng.choice(biases))
        result.append({**option, "case_id": digest([split, identity, option, bias]), "split": split,
                       "stage": stage, "skill": skill, "seed": case_seed(seed, split, identity),
                       "heatmap_bias_mm": bias, "constrain_heatmap_bias": bounded_heatmap_bias})
    return result


def development_feedback(rows):
    """Developer-visible physical failures grouped by phase, addressed slot and measured cause."""
    if any(row["split"] != "development" for row in rows):
        raise ValueError("Reward and sampling revision only consumes development runs")
    failure_counts = Counter((row["phase"], row["address"], row["reason"])
                             for row in rows if not row["success"])
    return [{"phase": phase, "address": address, "reason": reason, "failures": count}
            for (phase, address, reason), count in sorted(failure_counts.items())]


def revise(previous, development_rows, decision, *, trainable_addresses):
    """Apply one agent-proposed reward or sampling change, retaining the physical judge."""
    reports = development_feedback(development_rows)
    if not reports or set(decision) != {"target", "name", "weight", "rationale"}:
        raise ValueError("A revision requires development failures and one evidenced change")
    address_weights = previous["sampling_weights"].copy() if previous else {}
    reward_weights = previous["reward_weights"].copy() if previous else DEFAULT_WEIGHTS.copy()
    name, weight = decision["name"], decision["weight"]
    if (type(weight) not in (int, float) or not math.isfinite(weight)
            or weight < 0 or not isinstance(decision["rationale"], str) or not decision["rationale"].strip()):
        raise ValueError("The revised weight must be finite and nonnegative with a rationale")
    if decision["target"] == "reward" and name in DEFAULT_WEIGHTS and weight != reward_weights[name]:
        reward_weights[name] = weight
    elif (decision["target"] == "sampling" and name in trainable_addresses
          and name in {report["address"] for report in reports} and weight > address_weights.get(name, 1.0)):
        address_weights[name] = weight
    else:
        raise ValueError("Change one existing shaping term or raise sampling for an evidenced training address")
    return {
        "reward_weights": reward_weights, "sampling_weights": address_weights,
        "decision": decision, "development_feedback": reports,
        "development_sha256": digest(development_rows),
        "parent_sha256": digest(previous) if previous else None,
    }


def revise_with_agent(agent, previous, development_rows, *, trainable_addresses):
    """Request a single shaping or hard-case revision via the station decision transport."""
    reports = development_feedback(development_rows)
    if not reports:
        raise ValueError("No development failures support a curriculum revision")
    known = previous or {"reward_weights": DEFAULT_WEIGHTS, "sampling_weights": {}}
    prompt = (
        "Revise the M4 sorting-station PPO curriculum using the development outcomes below. "
        "Modify exactly one existing shaping weight or raise the sampling weight of one failed "
        "trainable address. Keep the independent physical judge, success bonus, wrong-target "
        "termination, contact limits and test cases fixed. Name a specific physical hypothesis "
        "and a matched comparison against the previous revision in your rationale. "
        'Return JSON with tool "revise_m4" and arguments containing target (reward or sampling), '
        "name, weight and rationale. The weight must be finite and nonnegative.\n"
        + json.dumps({"failures": reports, "reward_weights": known["reward_weights"],
                      "sampling_weights": known["sampling_weights"],
                      "trainable_addresses": sorted(trainable_addresses)}, allow_nan=False)
    )
    response, audit = agent.decide(prompt)
    if response["tool"] != "revise_m4":
        raise ValueError("The station agent did not request an M4 curriculum revision")
    revision = revise(previous, development_rows, response["arguments"],
                      trainable_addresses=trainable_addresses)
    return {**revision, "agent_audit": audit}
