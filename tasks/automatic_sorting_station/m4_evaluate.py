"""Paired M4 evaluation schedules and reports for the frozen physical judge."""

import math
from collections import Counter, defaultdict

from m2_layout import ROWS, SLOTS
from m4_curriculum import ADDRESSES, case, case_seed, digest

CHAIN_SIGNIFICANCE_ALPHA = 0.05


def case_actors(row, candidate):
    """A stock placement evaluates both learned phases of the continuous sort."""
    if row["panel"] == "chain" or (row["panel"] == "grid" and row["skill"] == "place"):
        return candidate
    return candidate[row["skill"]]


def evaluation_cases(records, *, seed, repeats, split="sealed", checked_setups=None, chain_recipes=()):
    """Declare both racks and requested strata, even when the inherited route is unavailable."""
    if repeats < 1 or split not in ("development", "sealed"):
        raise ValueError("Expected a positive repeat count and an evaluation split")

    source = records["verified_sort"]["source"]
    destination = records["verified_sort"]["destination"]
    checked_setups = checked_setups or {}
    cases = []

    def add(panel, pair, variant, row, *, controller="policy", **setup):
        identity = [split, seed, panel, pair, variant]
        if panel == "chain" and (binding := setup.get("qualification")) and "exchange_plan_sha256" in binding:
            identity.append(binding["exchange_plan_sha256"])
        case_id = digest(identity)
        cases.append({**row, **setup, "case_id": case_id, "split": split, "panel": panel,
                      "pair_id": pair, "variant": variant, "controller": controller,
                      "seed": case_seed(seed, split, [panel, pair])})

    for repeat in range(repeats):
        for skill in ("pick", "place"):
            setup = checked_setups.get(f"switch/{skill}")
            neighbors = ("A/E5", "A/E6") if setup is None else tuple(setup["pair"])
            for side, address in zip(("left", "right"), neighbors, strict=True):
                blockers = () if setup else (f"No checked common midpoint approach for {skill}",)
                if skill == "pick":
                    row = case("pick", address, load="paired-occupied", blockers=blockers)
                else:
                    row = case("place", source, address, load="paired-vacant", blockers=blockers)
                add("switch", f"{skill}/{repeat}", side, row, skill=skill,
                    target=address, midpoint=list(neighbors),
                    occupied=list(neighbors) if skill == "pick" else [],
                    vacant=list(neighbors) if skill == "place" else [], qualification=setup)

            # Test a fixed translation in rack coordinates and preserve its full magnitude.
            for variant, bias in (("nominal", (0.0, 0.0)), ("bias_4mm", (4.0, 0.0))):
                row = (case("pick", source, bias=bias) if skill == "pick"
                       else case("sort", source, destination, bias=bias))
                add("drift", f"{skill}/{repeat}", variant, row, skill=skill,
                    target=source if skill == "pick" else destination)

        for load in ("authored", "empty-box", "six-vial-box"):
            setup = checked_setups.get(f"chain/{load}")
            blockers = () if load == "authored" or setup else ("No continuous sort-to-exchange runner",)
            for controller in ("scripted", "policy"):
                add("chain", f"{load}/{repeat}", controller,
                    case("sort" if load == "authored" else "sort-exchange", source, destination,
                         load=load, blockers=blockers), controller=controller, target=destination,
                    qualification=setup)

        for condition in records["conditions"]:
            scope = f"{condition['layout']}/{condition['light']}"
            for load in ("sparse", "dense"):
                for address in ADDRESSES:
                    for skill in ("pick", "place"):
                        blockers = []
                        pickup = (
                            records.get("pickup_routes", {}).get(address)
                            if scope == "observed/reference" and load in ("dense", "sparse") and skill == "pick"
                            else None
                        )
                        if not condition["admitted"] and pickup is None:
                            blockers.append("M2 catalog has no full-task admission for this installation and light")
                        setup = checked_setups.get(f"grid/{scope}/{load}/{address}/{skill}")
                        if not setup and pickup is None:
                            blockers.append("No checked grid inventory reset for this skill and load")
                            if skill == "pick" and address not in records["registered_sources"]:
                                blockers.append("No registered pickup route")
                            if skill == "place" and address != destination:
                                blockers.append("No registered live-scan placement route")
                        place_source = source if address != source else "A/F6"
                        row = case(skill, address if skill == "pick" else place_source,
                                   address if skill == "place" else None,
                                   condition=condition, load=load, blockers=blockers)
                        add("grid", f"{scope}/{load}/{address}/{skill}/{repeat}", "target", row,
                            skill=skill, target=address, qualification=setup,
                            **({"pickup_qualification": pickup,
                                "stock_evidence": ("derived_isolated_target" if load == "sparse"
                                                   else "qualified_dense_route")} if pickup else {}))
    # A stock change adds a measured physical start. Keep all prescribed controls.
    for binding, recipe in chain_recipes:
        condition = {"layout": "observed", "xy_mm": [0., 0.], "light": recipe["light"]}
        for controller in ("scripted", "policy"):
            add("chain", f'{recipe["physical_condition"]}/0', controller,
                case("sort-exchange", source, destination, condition=condition, load=recipe["load"]),
                controller=controller, target=destination, qualification=binding, chain_recipe=binding)
    return cases


def validate_sealed_coverage(schedule, records):
    """Reject a sealed manifest that omits prescribed conditions, cases or paired variants."""
    from m4_chain_recipe import recipe_inputs, recipe_table

    cases = schedule["cases"]
    table = recipe_table(schedule.get("chain_recipes", ()), "sealed")
    if schedule["inputs"] != recipe_inputs(table, records["inputs"]) or not cases:
        raise ValueError("The sealed plan must pin all current operating evidence")
    repeat_ids = {int(row["pair_id"].rsplit("/", 1)[-1]) for row in cases}
    repeats = schedule["repeats"]
    if type(repeats) is not int or repeats != len(repeat_ids) or repeat_ids != set(range(repeats)):
        raise ValueError("The sealed plan must contain consecutive paired repeat IDs")
    if schedule["chain_significance_alpha"] != CHAIN_SIGNIFICANCE_ALPHA:
        raise ValueError("The sealed paired test must pin the planned significance level")
    records_by_address = {f"{rack}/{slot}": (rack, row, col) for rack, row, col, slot in SLOTS}
    setups = {}
    for skill in ("pick", "place"):
        rows = [row for row in cases if row["panel"] == "switch" and row["skill"] == skill]
        neighbors = {tuple(row["midpoint"]) for row in rows}
        if len(neighbors) != 1:
            raise ValueError(f"The sealed {skill} switch needs a single common pair")
        pair, = neighbors
        if len(pair) != 2 or any(address not in records_by_address for address in pair):
            raise ValueError(f"The sealed {skill} switch needs two registered addresses")
        (rack_a, row_a, col_a), (rack_b, row_b, col_b) = map(records_by_address.__getitem__, pair)
        if rack_a != rack_b or abs(row_a - row_b) + abs(col_a - col_b) != 1:
            raise ValueError(f"The sealed {skill} switch cases must address adjacent cells")
        setups[f"switch/{skill}"] = {"pair": pair}

    expected = evaluation_cases(
        records, seed=schedule["seed"], repeats=repeats, split="sealed", checked_setups=setups, chain_recipes=table
    )
    # Qualification metadata can differ as new operating evidence arrives.
    # Coverage, scene conditions, target and trial identity come from the contract.
    fields = ("case_id", "seed", "panel", "pair_id", "variant", "controller", "kind", "skill",
              "source", "destination", "target", "midpoint", "occupied", "vacant",
              "layout", "xy_mm", "light", "load", "heatmap_bias_mm", "chain_recipe")

    def indexed(rows):
        return {row["case_id"]: tuple(row.get(field) for field in fields) for row in rows}

    actual = indexed(cases)
    if len(actual) != len(cases) or actual != indexed(expected):
        raise ValueError("The sealed plan must retain every prescribed case and matched variant")

    planned = {row["case_id"]: row for row in expected}
    admitted = {(row["layout"], row["light"]) for row in records["conditions"] if row["admitted"]}
    for row in cases:
        if row["panel"] != "grid" or not row["eligible"]:
            continue
        reference = planned[row["case_id"]].get("pickup_qualification")
        if reference is not None:
            if row["pickup_qualification"] != reference:
                raise ValueError(f"The sealed pickup qualification changed at {row['target']}")
        elif (row["layout"], row["light"]) not in admitted:
            raise ValueError(f"The sealed grid cannot grant full-task admission for {row['layout']}/{row['light']}")
        elif not row["qualification"]:
            raise ValueError(f"The sealed grid needs its checked stock and route at {row['target']}")


def acceptance_facts(summary, *, chain_alpha=CHAIN_SIGNIFICANCE_ALPHA):
    """Expose switch, drift, coverage and preregistered matched comparison facts."""
    skills = ("pick", "place")
    switching = {
        skill: summary["switch"].get(skill, {}).get("both_sides_at_least_95_percent")
        for skill in skills
    }
    drift = {}
    for skill in skills:
        result = summary["drift"].get(skill, {})
        drift[skill] = {
            "complete": bool(result.get("complete")),
            "pairs": result.get("pairs", 0),
            "nominal_rate": result.get("left_rate"),
            "fixed_4mm_rate": result.get("right_rate"),
            "fixed_minus_nominal_pp": result.get("right_minus_left_pp"),
        }
    grid = summary["grid"]
    measured_grid = sum(bool(row["runs"]) for row in grid)
    chain = {}
    for load in ("authored", "empty-box", "six-vial-box"):
        result = summary["chain"].get(load, {})
        change = result.get("right_minus_left_pp")
        p_value = result.get("exact_mcnemar_p")
        complete = bool(result.get("complete"))
        chain[load] = {
            "complete": complete,
            "pairs": result.get("pairs", 0),
            "policy_minus_scripted_pp": change,
            "policy_outperforms_scripted": change > 0.0 if change is not None else None,
            "exact_mcnemar_p": p_value,
            "significant_policy_improvement": change > 0.0 and p_value <= chain_alpha if complete else None,
        }
    return {
        "adjacent_switch_at_least_95_percent": switching,
        "fixed_heatmap_bias_4mm": drift,
        "grid": {
            "measured_cells_across_strata": measured_grid,
            "planned_cells_across_strata": len(grid),
            "blocked_cases": sum(row["blocked"] for row in grid),
            "missing_cases": sum(row["missing"] for row in grid),
            "complete": bool(grid) and all(row["runs"] and not row["blocked"] and not row["missing"]
                                           for row in grid),
        },
        "continuous_policy_against_scripted": chain,
        "chain_significance_alpha": chain_alpha,
    }


def _rate(successes, attempts):
    return successes / attempts if attempts else None


def _paired(left, right):
    left_wins = sum(a and not b for a, b in zip(left, right, strict=True))
    right_wins = sum(b and not a for a, b in zip(left, right, strict=True))
    discordant = left_wins + right_wins
    # Exact two-sided matched-pair test on the discordant counts.
    p_value = 1.0 if not discordant else min(1.0, 2 * sum(
        math.comb(discordant, k) / 2**discordant for k in range(min(left_wins, right_wins) + 1)
    ))
    return {
        "pairs": len(left), "left_passes": sum(left), "right_passes": sum(right),
        "left_rate": _rate(sum(left), len(left)), "right_rate": _rate(sum(right), len(right)),
        "right_minus_left_pp": 100 * (right_wins - left_wins) / len(left) if left else None,
        "left_only": left_wins, "right_only": right_wins,
        "exact_mcnemar_p": p_value if left else None,
    }


def _matching_pair(panel, pair_cases, outcomes):
    left, right = outcomes
    if not left.get("initial_state_sha256") or left["initial_state_sha256"] != right.get("initial_state_sha256"):
        return False
    if panel == "switch":
        if pair_cases[0]["skill"] == "pick" and any(
            row.get("start_mode") not in ("fresh_settled_midpoint", "settled_midpoint_after_reset")
            or row.get("settled_state_sha256") != row["initial_state_sha256"]
            for row in outcomes
        ):
            return False
        return (bool(left.get("approach_sha256") and left.get("initial_public_without_heatmap_sha256")
                     and left.get("initial_heatmap_sha256") and right.get("initial_heatmap_sha256"))
                and left["approach_sha256"] == right.get("approach_sha256")
                and left["initial_public_without_heatmap_sha256"] == right.get("initial_public_without_heatmap_sha256")
                and left["initial_heatmap_sha256"] != right["initial_heatmap_sha256"])
    if panel == "drift":
        place = pair_cases[0]["skill"] == "place"
        require_placement_start = pair_cases[0].get("split") == "sealed" or any(
            "placement_start_sha256" in outcome for outcome in outcomes
        )
        if place and require_placement_start:
            placement_start = left.get("placement_start_sha256")
            if not placement_start or placement_start != right.get("placement_start_sha256"):
                return False
        return all(case_row["heatmap_bias_mm"] == outcome.get("effective_heatmap_bias_mm")
                   for case_row, outcome in zip(pair_cases, outcomes, strict=True))
    return left.get("reset_count") == right.get("reset_count") == 1


def summarize(schedule, results):
    """Report denominators from the frozen schedule and use only valid matched pairs."""
    planned = {row["case_id"]: row for row in schedule}
    outcomes = {row["case_id"]: row for row in results}
    if len(planned) != len(schedule) or len(outcomes) != len(results) or outcomes.keys() - planned.keys():
        raise ValueError("Evaluation results must refer once to each reported frozen case")

    pairs = defaultdict(dict)
    counts = defaultdict(Counter)
    grid = defaultdict(Counter)
    grid_blockers = defaultdict(Counter)
    for ident, row in planned.items():
        panel = row["panel"]
        status = "run" if ident in outcomes else "missing" if row["eligible"] else "blocked"
        if status == "run" and (not row["eligible"] or type(outcomes[ident]["success"]) is not bool):
            raise ValueError(f"Case is blocked or has no independent physical verdict: {ident}")
        counts[panel][status] += 1
        if panel == "grid":
            stratum = (row["target"], row["layout"], *row["xy_mm"], row["light"], row["load"], row["skill"])
            grid[stratum][status] += 1
            grid[stratum]["passes"] += int(status == "run" and outcomes[ident]["success"])
            if status == "blocked":
                grid_blockers[stratum].update(row["blockers"])
        else:
            pairs[panel, row["pair_id"]][row["variant"]] = row

    variants = {"switch": ("left", "right"), "drift": ("nominal", "bias_4mm"),
                "chain": ("scripted", "policy")}
    panels = defaultdict(lambda: {"planned_pairs": 0, "invalid_pairs": [], "left": [], "right": []})
    chain_starts = defaultdict(set)
    repeated_chain_pairs = defaultdict(list)
    for (panel, pair), by_variant in pairs.items():
        rows = [by_variant[variant] for variant in variants[panel]]
        stratum = rows[0]["load"] if panel == "chain" else rows[0]["skill"]
        data = panels[panel, stratum]
        data["planned_pairs"] += 1
        if any(row["case_id"] not in outcomes for row in rows):
            continue
        observed = [outcomes[row["case_id"]] for row in rows]
        if not _matching_pair(panel, rows, observed):
            data["invalid_pairs"].append(pair)
            continue
        if panel == "chain":
            physical_start = observed[0]["initial_state_sha256"]
            if physical_start in chain_starts[stratum]:
                repeated_chain_pairs[stratum].append(pair)
                continue
            chain_starts[stratum].add(physical_start)
        scores = [outcome["success"] and (
            panel != "switch" or outcome["selected_address"] == row["target"]
        ) for row, outcome in zip(rows, observed, strict=True)]
        data["left"].append(scores[0])
        data["right"].append(scores[1])

    result = {panel: {} for panel in variants}
    for (panel, stratum), data in panels.items():
        scores = _paired(data["left"], data["right"])
        complete = scores["pairs"] == data["planned_pairs"]
        metrics = {**scores, "variant_order": list(variants[panel]), "complete": complete,
                   "planned_pairs": data["planned_pairs"], "invalid_pairs": data["invalid_pairs"]}
        if panel == "switch":
            metrics["both_sides_at_least_95_percent"] = (
                scores["left_rate"] >= 0.95 and scores["right_rate"] >= 0.95 if complete else None
            )
        if panel == "chain":
            metrics["repeated_physical_start_pairs"] = repeated_chain_pairs[stratum]
        result[panel][stratum] = metrics
    result["grid"] = [{
        "address": address, "layout": layout, "xy_mm": [x, y], "light": light, "load": load,
        "skill": skill, "runs": data["run"], "passes": data["passes"], "missing": data["missing"],
        "blocked": data["blocked"], "pass_rate": _rate(data["passes"], data["run"]),
        "blocker_reasons": dict(grid_blockers[address, layout, x, y, light, load, skill]),
    } for (address, layout, x, y, light, load, skill), data in sorted(grid.items())]
    result["case_counts"] = {key: dict(value) for key, value in counts.items()}
    result["schedule_sha256"] = digest(schedule)
    return result


def write_heatmaps(summary, output):
    """Render measured slot pass rates per XY, lighting, load and skill stratum."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    strata = defaultdict(list)
    for row in summary["grid"]:
        strata[row["layout"], tuple(row["xy_mm"]), row["light"], row["load"], row["skill"]].append(row)

    color = plt.get_cmap("viridis").copy()
    color.set_bad("lightgray")
    for (layout, xy_mm, light, load, skill), rows in strata.items():
        values = np.full((2, 10, 10), np.nan)
        observed = 0
        for row in rows:
            if row["pass_rate"] is not None:
                rack, slot = row["address"].split("/")
                values["AB".index(rack), ROWS.index(slot[0]), int(slot[1:]) - 1] = row["pass_rate"]
                observed += 1
        if not observed:
            continue
        figure, axes = plt.subplots(1, 2, figsize=(10, 5), constrained_layout=True)
        for rack, matrix, ax in zip("AB", values, axes, strict=True):
            image = ax.imshow(matrix, cmap=color, vmin=0, vmax=1)
            ax.set_title(f"Rack {rack}")
            ax.set_xticks(range(10), range(1, 11))
            ax.set_yticks(range(10), list(ROWS))
        figure.colorbar(image, ax=list(axes), label="Measured pass rate")
        figure.suptitle(f"{skill.title()}, {load} stock, {light} light, XY {xy_mm} mm\n"
                        f"{observed} of {len(ADDRESSES)} addresses measured. Gray indicates no measurement.")
        figure.savefig(output / f"grid_{layout}_{light}_{load}_{skill}.png", dpi=140)
        plt.close(figure)
