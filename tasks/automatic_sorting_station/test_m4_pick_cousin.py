"""Reproduce translated wrist corrections and enforce their stock-specific bindings."""

import json

import pytest
from m2_layout import PROJECT
from m4_curriculum import digest
from m4_pick_cousin import translated_routes


@pytest.mark.parametrize("layout,adjusted", [
    ("x_minus_5mm", {"A/B7", "A/B8"}),
    ("x_plus_5mm", {"B/B8", "B/E1"}),
    ("y_plus_5mm", {"A/B7", "A/B8", "B/B8", "B/E1"}),
    ("y_minus_5mm", set()),
])
def test_translated_wrist_recovery(layout, adjusted):
    root = PROJECT / "MyResults/M4"
    archive = root / "xy_pickup_geometry/with_wrist_adjustments.4ibwna64" / layout
    if adjusted:
        archive = root / "development/edge_pickup_access_20261212/bind.hHZ4Ak" / layout / "geometry"
    controls = {"A/F5", "A/A1"}
    expected = {f"{r['rack']}/{r['slot']}": r for r in json.loads((archive / "routes.json").read_bytes())}
    routes, report = translated_routes(layout, adjusted | controls)
    assert report["physical_admission"] is False
    assert report["counts"] == {"geometry_verified": len(adjusted) + 1, "unqualified_nominal_route": 1}
    assert {f"{r['rack']}/{r['slot']}" for r in routes} == adjusted | {"A/F5"}
    for route in routes:
        address = f"{route['rack']}/{route['slot']}"
        assert route["fine_replay"]["passed"] and route["pick_lift_path"]
        assert route["m4_cousin"]["qualification"] == "geometry_only"
        assert ("pose_adjustment" in route["m4_cousin"]) == (address in adjusted)
        assert digest(route) == digest(expected[address])


def test_isolated_grips_use_only_sparse_stock():
    from m4_campaign import translated_grid_route

    study = PROJECT / "MyResults/M4/development/sparse_y_grasp_20261212/pads"
    hints = json.loads((study / "hints.json").read_bytes())
    routes, report = translated_routes("y_plus_5mm", {"A/B1", "A/K3", "A/F5"},
                                       isolated_hints={a: hints[a] for a in ("A/B1", "A/K3")})
    census = {row["address"]: row for row in report["rows"]}
    parents = {f"{r['rack']}/{r['slot']}": r for r in routes}
    archive = json.loads((study / "screened/report.json").read_bytes())
    expected = {r["address"]: r for r in archive["rows"]}
    for address in ("A/B1", "A/K3", "A/F5"):
        dense = translated_grid_route(parents, census, address, "dense")
        sparse = translated_grid_route(parents, census, address, "sparse")
        assert dense is parents[address]
        assert digest(expected[address]) == digest(census[address])
        if address == "A/F5":
            assert sparse is dense
        else:
            assert sparse["m4_cousin"]["parent_sha256"] == digest(dense)
            assert sparse["m4_cousin"]["qualification"] == "isolated_geometry_only"
            assert sparse["fine_replay"]["passed"] and sparse["pick_lift_path"]
            assert sparse.get("pickup_effort_limit_n") == dense.get("pickup_effort_limit_n")


def test_isolated_grip_cannot_be_reused_for_dense_or_authored_stock(tmp_path):
    from types import SimpleNamespace
    from m4_campaign import read_schedule
    from m4_sort_route import build_neighbor_sort_route
    from m4_train import pickup_batch, pickup_case

    test = PROJECT / "MyResults/M4/development/sparse_y_grasp_20261212/pads"
    path = test / "policy/schedule.json"
    schedule = read_schedule(path)
    geometry = schedule["translated_pickup_geometry"]
    cases = {c["load"]: c for c in schedule["cases"] if c["source"] == "A/B1" and c["light"] == "high"}
    args = SimpleNamespace(scene=PROJECT / geometry["scene"], overview_catalog=None, envs=2)
    options = SimpleNamespace(case_file=path, case_id=[cases[k]["case_id"] for k in ("sparse", "dense")],
                              probe_actions=2, empirical_camera_age=False)
    sparse, dense = pickup_batch(args, options)
    assert sparse[2]["m4_cousin"]["parent_sha256"] == digest(dense[2])
    with pytest.raises(ValueError, match="scheduled single-vial"):
        pickup_case(args, cases["dense"], sparse[2])

    args.contact_rack, args.contact_slot = "A", "B1"
    args.grip_routes, args.hold_seconds = tmp_path / "isolated.json", sparse[3]
    args.grip_routes.write_text(json.dumps([sparse[2]]))
    with pytest.raises(ValueError, match="scheduled single-vial"):
        pickup_case(args, None)
    with pytest.raises(ValueError, match="differs from the registered source or scene"):
        build_neighbor_sort_route(args.scene, source="A/B1", cousin_route=args.grip_routes,
                                  cousin_probe=test / "probe_B1/report.json")

    cases["dense"]["translated_pickup"] = cases["sparse"]["translated_pickup"]
    schedule["schedule_sha256"] = digest(schedule["cases"])
    options.case_file = tmp_path / "swapped.json"
    options.case_file.write_text(json.dumps(schedule))
    with pytest.raises(ValueError, match="translated geometry"):
        pickup_batch(args, options)
