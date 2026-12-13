"""Regression tests for schedule binding, physical pairing and deployment gates."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from m2_layout import PROJECT
from m4_campaign import main, read_results, read_schedule, scheduled_case
from m4_chain_campaign import (
    EXCHANGE_PLAN,
    INSET_PLAN,
    LOADED_SPARE,
    LOWER_PITCH_PLAN,
    SHOULDER_PLAN,
    _sealed_receipt,
    chain_cases,
    check_exchange_commands,
    check_release_evidence,
    command_for_case,
)
from m4_chain_recipe import recipe_table
from m4_curriculum import evidence
from m4_deployment import freeze, verified_bundle
from m4_evaluate import _paired, case_actors, evaluation_cases, summarize
from m4_stock_grid import bind_launch, check_binding, checked_setups, verify_results

M4 = PROJECT / "MyResults/M4"
DEV = M4 / "development"
GEOMETRY = M4 / "placement_geometry"
ACTORS = {
    "pick": DEV / "pickup_settled_ppo.8UQLIy/training/m4_pick_candidate.pt",
    "place": DEV / "placement_rapp_switch.CZ5PTb/train/m4_place_candidate.pt",
}


def _json(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope="module")
def records():
    return evidence()


def test_loaded_spare_grasp_is_bound_to_both_development_cases(records, tmp_path):
    from m4_campaign import file_sha256

    binding = {"exchange_plan": str(LOADED_SPARE), "exchange_plan_sha256": file_sha256(LOADED_SPARE)}
    schedule = {"cases": evaluation_cases(records, seed=1, repeats=1, split="development",
                                         checked_setups={"chain/six-vial-box": binding})}
    scripted, policy = chain_cases(schedule, ["six-vial-box"])

    def plan(row):
        argv = command_for_case(row, tmp_path / "schedule.json", ACTORS["pick"], ACTORS["place"], tmp_path)
        return Path(argv[argv.index("--m4-exchange-plan") + 1])

    assert plan(scripted) == plan(policy) == LOADED_SPARE
    centered = LOADED_SPARE.with_name("spare_centered.json")
    assert _json(centered) == _json(LOADED_SPARE) | {"spare_close_m": .0252}
    new = {"exchange_plan": str(centered), "exchange_plan_sha256": file_sha256(centered)}
    assert plan(policy | {"qualification": new}) == centered
    for study, expected in (
        ("spare_pitch_24_20261212", LOWER_PITCH_PLAN),
        ("shoulder_dock_20261212", SHOULDER_PLAN),
        ("inset_dock_20261212", INSET_PLAN),
    ):
        loaded = read_schedule(DEV / study / "plan/schedule.json")
        for case in chain_cases(loaded):
            assert plan(case) == expected
            with pytest.raises(ValueError, match="pinned development runner"):
                scheduled_case(loaded, case["case_id"])
            unbound = dict(case["qualification"])
            del unbound["support_recipe_sha256"]
            with pytest.raises(ValueError, match="development plan"):
                plan(case | {"qualification": unbound})
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(_json(centered) | {"spare_close_m": .021}))
    with pytest.raises(ValueError, match="development plan"):
        plan(policy | {"qualification": {"exchange_plan": str(edited), "exchange_plan_sha256": file_sha256(edited)}})
    assert plan(policy | {"qualification": {}}) == EXCHANGE_PLAN
    nominal = evaluation_cases(records, seed=1, repeats=1, split="development")
    original = chain_cases({"cases": nominal}, ["six-vial-box"])
    assert {c["case_id"] for c in original}.isdisjoint({scripted["case_id"], policy["case_id"]})
    with pytest.raises(ValueError, match="development plan"):
        plan(policy | {"split": "sealed"})
    with pytest.raises(ValueError, match="development plan"):
        plan(policy | {"qualification": binding | {"exchange_plan_sha256": "changed"}})
    with pytest.raises(ValueError, match="physical condition"):
        chain_cases({"cases": [scripted, policy | {"qualification": {}}]})


def test_report_rejects_different_grasp_on_same_legacy_case_id():
    # The original experiments shared a seed and case IDs. Native plan provenance disambiguates them.
    trial = DEV / "dock_grasp_20261212"
    manifest = read_schedule(trial / "plan/schedule.json")
    with pytest.raises(ValueError, match="different plan"):
        read_results([DEV / "paired_six_20261212/scripted/case_result.json"], manifest)
    [result], _ = read_results([trial / "scripted/case_result.json"], manifest)
    assert result["phase"] == "exchange_blocked"


def test_verified_grip_requires_the_scheduled_width():
    centered = LOADED_SPARE.with_name("spare_centered.json")
    exchange = {"plan": str(centered), "status": "exchange_verified", "old": {"close_command_m": .022}}
    with pytest.raises(ValueError, match="spare lift record"):
        check_exchange_commands(exchange, centered)
    with pytest.raises(ValueError, match="spare grip command"):
        check_exchange_commands(exchange | {"spare": {}}, centered)
    centered_log = exchange | {"spare": {"close_command_m": .0252}}
    check_exchange_commands(centered_log, centered)
    with pytest.raises(ValueError, match="spare grip command"):
        check_exchange_commands(centered_log | {"plan": str(EXCHANGE_PLAN)}, EXCHANGE_PLAN)


def test_shoulder_grip_requires_the_scheduled_offsets():
    spare = {"close_command_m": .0252}
    exchange = {"plan": str(SHOULDER_PLAN), "status": "exchange_verified",
                "old": {"close_command_m": .022}, "spare": spare}
    with pytest.raises(ValueError, match="grasp height"):
        check_exchange_commands(exchange, SHOULDER_PLAN)
    spare["grip_raise_m"] = .004
    check_exchange_commands(exchange, SHOULDER_PLAN)
    with pytest.raises(ValueError, match="grasp height"):
        check_exchange_commands(exchange | {"plan": str(LOWER_PITCH_PLAN)}, LOWER_PITCH_PLAN)
    exchange["plan"] = str(INSET_PLAN)
    spare["grip_raise_m"] = .00075
    with pytest.raises(ValueError, match="grasp advance"):
        check_exchange_commands(exchange, INSET_PLAN)
    spare["grip_advance_m"] = .004
    check_exchange_commands(exchange, INSET_PLAN)


def test_support_release_needs_a_loaded_hold_and_the_matching_trace(tmp_path):
    study = DEV / "single_centered_release_20261212"
    case = read_schedule(study / "plan/schedule.json")["cases"][1]
    folder = study / "policy"
    report = _json(folder / "report.json")
    check_release_evidence(case, folder, report)
    elevated = DEV / "spare_balance_20261212/paired/scripted"
    with pytest.raises(ValueError, match="no approach evidence"):
        check_release_evidence(case, elevated, _json(elevated / "report.json"))
    lines = (folder / "support.jsonl").read_bytes().splitlines(keepends=True)
    (tmp_path / "support.jsonl").write_bytes(b"".join(lines[1:]))
    with pytest.raises(ValueError, match="timeline"):
        check_release_evidence(case, tmp_path, report)
    report["supported_release"]["loaded"]["floor_N"] = 0
    with pytest.raises(ValueError, match="loaded vial"):
        check_release_evidence(case, folder, report)


def test_aggregate_exchange_is_audited_against_native_cases(tmp_path):
    pytest.importorskip("pxr.Usd")
    manifest = read_schedule(DEV / "rapp_shared_chain.SwIuxT/plan/schedule.json")
    trial = DEV / "six_chain_retry.32BE9k/trial"
    source = trial / "case_results.json"
    rows, _ = read_results([source], manifest)
    assert rows == _json(source)
    folder = trial / "case_0000_scripted"
    (tmp_path / folder.name).symlink_to(folder, target_is_directory=True)
    edited = tmp_path / source.name
    edited.write_text(json.dumps([rows[0] | {"success": not rows[0]["success"]}]))
    with pytest.raises(ValueError, match="Aggregate exchange result"):
        read_results([edited], manifest)


def test_stock_route_does_not_grant_full_task_admission(records):
    routes = [GEOMETRY / "sparse_nominal.hK0kbu/sort_route.json", GEOMETRY / "dense_checked.fru67Y/sort_route.json"]
    setups = checked_setups(routes, records)
    assert len(setups) == 6
    cases = evaluation_cases(records, seed=1, repeats=1, checked_setups=setups)
    grid = [row for row in cases if row["panel"] == "grid"]
    assert len(grid) == 12000
    bound = [row for row in grid if row["qualification"]]
    assert len(bound) == 6
    for row in bound:
        assert not row["eligible"] and len(row["blockers"]) == 1 and "M2 catalog" in row["blockers"][0]
        assert case_actors(row, ACTORS) == ACTORS
        assert row["qualification"]["mode"] == row["load"] + "_destination"
    with pytest.raises(ValueError, match="Multiple routes"):
        checked_setups([routes[0], routes[0]], records)


def test_stock_launch_and_audit_require_original_inputs(records):
    from m4_campaign import file_sha256

    route = GEOMETRY / "translated_stock_route.peamJR/dense_route.json"
    setups = checked_setups([route], records)
    case = next(c for c in evaluation_cases(records, seed=2, repeats=1, split="development", checked_setups=setups)
                if c["pair_id"] == "x_plus_5mm/low/dense/A/G5/place/0")
    candidate = {name: file_sha256(path) for name, path in ACTORS.items()}
    case.update(actor_sha256=candidate)
    schedule = {"kind": "evaluation", "candidate": candidate, "cases": [case]}
    options = SimpleNamespace(m4_placement_stock="dense_destination", m4_pick_actor=ACTORS["pick"],
                              m4_place_actor=ACTORS["place"], scan_offset=None, scan_frames=24)
    args = SimpleNamespace(scene=Path(case["qualification"]["scene"]), grip_routes=route, overview_catalog=None,
                           hold_seconds=0.5, envs=1, render_scale=1, max_velocity_iterations=None)
    bind_launch(args, options, case, schedule)
    assert options.m4_side_light == "low" and args.overview_catalog.is_file()
    options.m4_pick_actor = ACTORS["place"]
    with pytest.raises(ValueError, match="both actors"):
        bind_launch(args, options, case, schedule)
    with pytest.raises(ValueError, match="binding differs"):
        check_binding(case | {"load": "sparse"}, records)
    with pytest.raises(ValueError, match="original native"):
        verify_results(schedule, [], [{"case_id": case["case_id"]}], "test")


def test_additional_stock_starts_preserve_partition_and_controls(records):
    pytest.importorskip("pxr.Usd")
    setups = _json(DEV / "chain_neighbor_fixture_set.gwa12Y/checked_setups.json")
    binding = setups["chain/starts"][0]
    table = recipe_table([binding], "development")
    with pytest.raises(ValueError, match="split"):
        recipe_table([binding], "sealed")
    with pytest.raises(ValueError, match="differ physically"):
        recipe_table([binding, binding], "development")
    args = {"seed": 3, "repeats": 1, "split": "development", "checked_setups": setups}
    original = chain_cases({"cases": evaluation_cases(records, **args)})
    extended = chain_cases({"cases": evaluation_cases(records, **args, chain_recipes=table)})
    assert extended[:-2] == original
    assert _sealed_receipt(extended) == _sealed_receipt(original)
    relabeled = [row | {"qualification": {"evidence": "new folder"}} for row in original]
    assert _sealed_receipt(relabeled) == _sealed_receipt(original)
    assert extended[-1]["chain_recipe"] == extended[-2]["chain_recipe"] == binding


def test_repeated_resets_cannot_establish_paired_improvement(records):
    rows = [c for c in evaluation_cases(records, seed=1, repeats=2, split="development")
            if c["panel"] == "chain" and c["load"] == "authored"]
    results = [{"case_id": c["case_id"], "success": c["controller"] == "policy",
                "initial_state_sha256": "same", "reset_count": 1} for c in rows]
    summary = summarize(rows, results)["chain"]["authored"]
    assert summary["pairs"] == 1 and not summary["complete"]
    assert summary["repeated_physical_start_pairs"] == ["authored/1"]
    assert _paired([False] * 5, [True] * 5)["exact_mcnemar_p"] == 0.0625
    assert _paired([False] * 6, [True] * 6)["exact_mcnemar_p"] == 0.03125


def test_blocked_schedule_and_review_cannot_claim_a_seal(tmp_path):
    plan = tmp_path / "plan"
    main(["plan-eval", "--seed", "12", "--repeats", "1", "--split", "sealed",
          "--pick-actor", str(ACTORS["pick"]), "--place-actor", str(ACTORS["place"]),
          "--output", str(plan)])
    schedule = plan / "schedule.json"
    assert read_schedule(schedule)["counts"]["blocked"]
    args = SimpleNamespace(pick_actor=ACTORS["pick"], place_actor=ACTORS["place"],
                           sealed_schedule=schedule, output=tmp_path / "frozen")
    with pytest.raises(ValueError, match="blocked"):
        freeze(args)
    assert not args.output.exists()
    (tmp_path / "manifest.json").write_text('{"schema":"m4_development_review_v1"}')
    with pytest.raises(ValueError, match="Only a frozen"):
        verified_bundle(tmp_path)
