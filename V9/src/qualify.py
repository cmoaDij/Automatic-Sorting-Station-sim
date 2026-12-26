"""Cross-check sanitized V9 route, region, perturbation and optical summaries."""

import json
from collections import Counter
from itertools import product
from math import cos, pi, sin
from statistics import fmean, median

from audit import OUT, A, B, check_design, loaded, read, region

PHASES = ("grasp", "lift", "transport", "insert", "retain", "press", "order")
BASE = [(a, B[(37 * i + 17) % 100]) for i, a in enumerate(A)]
BACK = [(b, a) for a, b in BASE]
SOURCES = [r + s for r in "AB" for s in ("A1", "A10", "K1", "K10", "J10", "E5", "G4")]


def passed(seq, last):
    for row in seq:
        assert row[last] in {"0", "1"} and bool(row["failure"]) == (row[last] == "0")
        assert int(row["warnings"]) >= 0
        if last in PHASES:
            steps = [int(row[k]) for k in PHASES[: PHASES.index(last) + 1]]
            assert steps == sorted(steps, reverse=True) and set(steps) <= {0, 1}
    return sum(int(r[last]) for r in seq)


def routes(name, left, right, first):
    records = read(OUT / (name + ".csv"))
    pairs = [(r["source"], r["destination"]) for r in records]
    assert Counter(pairs) == Counter(product(left, right)) and pairs[:100] == first
    complete = passed(records, "order")
    for r in records:
        if r["order"] == "1":
            assert r["phase"] == "dwell" and 0.075 <= float(r["peak_press_N"]) <= 1.0
            assert 0 <= float(r["max_grip_drift_mm"]) <= 0.4
            assert float(r["above_xy_mm"]) >= 0

    print(
        name,
        "lift",
        sum(int(r["lift"]) for r in records),
        "complete",
        complete,
        "/",
        len(records),
    )
    return records[:100]


def paired_routes(summary, regular):
    modes = {
        "regular": regular,
        "staged": read(OUT / "staged_transfer.csv"),
        "zero": read(OUT / "zero_transfer.csv"),
    }
    for mode, records in modes.items():
        result = summary["independent_routes"][mode]
        assert Counter((r["source"], r["destination"]) for r in records) == Counter(
            BASE + BACK
        )
        assert result["n"] == len(records) == 200
        assert result["outcome"] == Counter(r["failure"] or "pass" for r in records)
        for k in ("max_grip_drift_mm", "above_xy_mm", "peak_press_N"):
            # The reference here is the paired, same-platform release check.
            assert result["exact"][k] == len(records)
            assert result["max_abs_delta"][k] == 0
    print("Paired hold comparisons", len(modes) * len(regular))


def regions(start, back):
    spans = read(OUT / "carry.csv")
    by_suite = {"loaded": read(OUT / "loaded.csv"), "forward": start, "reverse": back}
    assert len(spans) == 600
    for test in ("physical", "drift", "replicate"):
        group = [s for s in spans if s["group"] == test]
        assert Counter((s["source"], s["destination"]) for s in group) == Counter(
            BASE + BACK
        )
        print(test, "carry", passed(group, "transport"), "/", len(group))
        by_suite[test] = group
    checks = read(OUT / "regions.csv")
    assert (
        len(checks) == len({(q["group"], q["rack"], q["zone"]) for q in checks}) == 30
    )
    for q in checks:
        key, rack, zone = q["group"], q["rack"], q["zone"]
        seq = [
            r
            for r in by_suite[key]
            if r["source"][0] == rack and region(r["source"]) == zone
        ]
        assert (
            len(seq)
            == int(q["sources"])
            == int(q["n"])
            == {"corner": 4, "edge": 32, "middle": 64}[zone]
        )
        assert sum(int(r["warnings"]) for r in seq) == int(q["warnings"])
        last = (
            "success"
            if key == "loaded"
            else ("order" if key in ("forward", "reverse") else "transport")
        )
        assert passed(seq, last) == int(q["success"])
        if key != "loaded":
            for k in PHASES[: PHASES.index(last) + 1]:
                assert sum(int(r[k]) for r in seq) == int(q[k])


def geometry(doc):
    offsets = read(OUT / "offsets.csv")
    assert Counter(r["source"] for r in offsets) == Counter(dict.fromkeys(SOURCES, 20))
    assert len({(r["source"], r["group"]) for r in offsets}) == 280
    for code, stats in doc["offsets"].items():
        subset = [r for r in offsets if r["group"].split("_")[0] == code]
        assert (
            len(subset) == stats["n"] and passed(subset, "success") == stats["passed"]
        )
    original = {
        (r["source"], r["group"]): r["success"]
        for r in offsets
        if r["group"].startswith("xy")
    }
    full = read(OUT / "lateral.csv")
    assert len(full) == 4800
    reused = {(r["source"], r["group"]): r["success"] for r in full if int(r["reused"])}
    assert reused == original and sum(int(r["reused"]) for r in full) == 224
    for code, radius in (("xy1475", 0.1475), ("xy18", 0.18), ("xy28", 0.28)):
        selected = [r for r in full if float(r["radius_mm"]) == radius]
        score = doc["lateral"][code]
        assert Counter((r["source"], int(r["angle"])) for r in selected) == Counter(
            product(A + B, range(0, 360, 45))
        )
        assert (
            len(selected) == score["n"]
            and passed(selected, "success") == score["passed"]
        )
        assert score["all_eight"] == 200 - len(
            {r["source"] for r in selected if r["success"] == "0"}
        )
        assert sum(int(r["warnings"]) for r in selected) == score["warnings"]
        for r in selected:
            angle = int(r["angle"])
            assert r["group"] == f"{code}_{angle}"
            expected = [round(radius * f(angle * pi / 180), 9) for f in (cos, sin)]
            assert [float(r["x"]), float(r["y"])] == expected
        for kind, field in (("zones", "source"), ("directions", "angle")):
            for k, metric in score[kind].items():
                group = [
                    r
                    for r in selected
                    if (region(r[field]) if field == "source" else r[field]) == k
                ]
                assert (
                    len(group) == metric["n"]
                    and passed(group, "success") == metric["passed"]
                )
                assert sum(int(r["warnings"]) for r in group) == metric["warnings"]
                assert (
                    Counter(r["failure"] for r in group if r["failure"])
                    == metric["failures"]
                )
        print(
            "XY radius",
            radius,
            score["passed"],
            "/",
            len(selected),
            "all eight at",
            score["all_eight"],
            "/200",
        )
    paired = read(OUT / "entry_trial.csv")
    assert {(r["source"], r["group"]): r["original"] for r in paired} == original
    assert len(original) == len(paired) == 224
    assert all(
        float(r["target_mm"]) == 5.4 and round(float(r["entry_mm"]), 3) == 6.891
        for r in paired
    )
    for key in ("xy18", "xy28"):
        seq = [r for r in paired if r["group"].startswith(key)]
        stats = doc["entry_trial"][key]
        assert (
            stats["n"] == len(seq) == 112
            and passed(seq, "success") == stats["alternative"]
        )
        pairs = Counter((r["original"], r["success"]) for r in seq)
        assert stats["gained"] == pairs["0", "1"] and stats["lost"] == pairs["1", "0"]
        assert stats["reference"] == doc["offsets"][key]["passed"]
        assert (
            stats["alternative"] == stats["reference"] + stats["gained"] - stats["lost"]
        )
        assert stats["warnings"] == sum(int(r["warnings"]) for r in seq)
        print(
            "Entry opening",
            key,
            stats["reference"],
            "->",
            stats["alternative"],
            "/",
            len(seq),
        )
    depth = read(OUT / "depth.csv")
    assert [r["source"] for r in depth] == A + B
    high = read(OUT / "shallow.csv")
    assert [r["source"] for r in high] == A + B and all(
        float(r["z_mm"]) == 2.20 for r in high
    )
    print("Shallow approach", passed(high, "success"), "/", len(high))
    edges = read(OUT / "extremes.csv")
    labels = ["xyz" + "".join(s) for s in product("pm", repeat=3)]
    assert Counter((r["source"], r["group"]) for r in edges) == Counter(
        product(A + B, labels)
    )
    for key, stats in doc["extremes"].items():
        seq = [
            r
            for r in edges
            if key in ("all", r["source"][0] + "_" + region(r["source"]))
        ]
        assert len(seq) == stats["n"] and passed(seq, "success") == stats["success"]
        assert (
            len({r["source"] for r in seq if r["success"] == "0"})
            == stats["slots"] - stats["all_eight"]
        )
    print("Residual extremes", passed(edges, "success"), "/", len(edges))
    high_edges = read(OUT / "high_extremes.csv")
    stats = doc["high_extremes"]
    assert Counter((r["source"], r["group"]) for r in high_edges) == Counter(
        product(A + B, labels)
    )
    assert (
        len(high_edges) == stats["n"]
        and passed(high_edges, "success") == stats["success"]
    )
    assert (
        len({r["source"] for r in high_edges if r["success"] == "0"})
        == stats["slots"] - stats["all_eight"]
    )
    assert sum(int(r["warnings"]) for r in high_edges) == stats["warnings"]
    ref = {(r["source"], r["group"]): int(r["success"]) for r in edges}
    pair = Counter(
        (ref[r["source"], r["group"]], int(r["success"])) for r in high_edges
    )
    assert stats["paired"] == {
        "both": pair[1, 1],
        "neither": pair[0, 0],
        "only_low": pair[1, 0],
        "only_high": pair[0, 1],
    }
    print("Raised residual extremes", stats["success"], "/", len(high_edges))
    zero = read(OUT / "zero_extremes.csv")
    stats = doc["zero_extremes"]
    assert Counter((r["source"], r["group"]) for r in zero) == Counter(
        product(A + B, labels)
    )
    assert stats["n"] == len(zero) and stats["success"] == passed(zero, "success")
    assert stats["warnings"] == sum(int(r["warnings"]) for r in zero)
    assert stats["all_eight"] == len(A + B) - len(
        {r["source"] for r in zero if r["success"] == "0"}
    )
    assert stats["reasons"] == dict(
        Counter(r["failure"] for r in zero if r["success"] == "0")
    )
    print("Zero-target residual extremes", stats["success"], "/", len(zero))

    heavy = read(OUT / "shallow_heavy.csv")
    stats = doc["shallow_heavy"]
    assert Counter((r["source"], r["group"]) for r in heavy) == Counter(
        product(A + B, labels)
    )
    assert stats["n"] == len(heavy) and stats["success"] == passed(heavy, "success")
    assert stats["warnings"] == sum(int(r["warnings"]) for r in heavy)
    assert stats["outcomes"] == dict(Counter(r["failure"] or "pass" for r in heavy))
    assert stats["all_eight"] == len(A + B) - len(
        {r["source"] for r in heavy if r["success"] == "0"}
    )
    for r in heavy:
        x, y, z = (1 if c == "p" else -1 for c in r["group"][3:])
        assert [float(r[key]) for key in ("x", "y", "z")] == [
            0.09 * x,
            0.09 * y,
            5.2 + 0.11 * z,
        ]
        assert float(r["target_mm"]) == 0.0 and float(r["mu"]) == 0.2
        assert round(float(r["mass_g"]), 2) == 14.0
    for k in ("slide_mm", "max_grip_drift_mm", "lift_mm"):
        values = [float(r[k]) for r in heavy if r["success"] == "1"]
        if values:
            assert stats[k] == {"low": min(values), "high": max(values)}
    flex = read(OUT / "shallow_elastic.csv")
    assert Counter(
        (
            float(r["refine"]),
            int(r["jaw"]),
            int(r["E_MPa"]),
            round(float(r["z_mm"]), 2),
            float(r["target_mm"]),
        )
        for r in flex
    ) == Counter(
        product(
            [1.0, 1.4], [1, 2], [1500, 2000, 2500, 3000], [5.09, 5.20, 5.31], [0.0, 5.4]
        )
    )
    print("Raised, 14 g, zero-target residuals", stats["success"], "/", len(heavy))


def zero_target(doc):
    samples = read(OUT / "zero.csv")
    assert len(samples) == 600
    for group, z in (("nominal", 0.0), ("high", 2.2), ("extension", 5.2)):
        rows = [r for r in samples if r["group"] == group]
        assert [r["source"] for r in rows] == A + B
        stats = doc["zero"][group]
        assert passed(rows, "success") == stats["passed"] and len(rows) == stats["n"]
        assert all(float(r["target_mm"]) == 0.0 and float(r["z_mm"]) == z for r in rows)
        widths = [float(r["slide_mm"]) for r in rows if r["success"] == "1"]
        if group == "extension":
            reached = [float(r["slide_mm"]) for r in rows if r["slide_mm"]]
            assert len(reached) == stats["closed"]
            assert (
                min(reached, default=None) == stats["min_mm"]
                and max(reached, default=None) == stats["max_mm"]
            )
        else:
            assert (
                min(widths) == stats["slide_min_mm"]
                and max(widths) == stats["slide_max_mm"]
            )
        assert sum(int(r["warnings"]) for r in rows) == stats["warnings"]
        print("Zero setpoint", group, len(widths), "/", len(rows))
    routes = read(OUT / "zero_transfer.csv")
    assert [(r["source"], r["destination"]) for r in routes] == BASE + BACK
    assert all(
        float(r["target_mm"]) == 0 and r["success"] == r["order"] for r in routes
    )
    assert passed(routes, "order") == doc["zero_transfer"]["passed"]
    print(
        "Zero setpoint complete cycles",
        doc["zero_transfer"]["passed"],
        "/",
        len(routes),
    )
    staged = read(OUT / "staged_transfer.csv")
    summary = doc["staged_transfer"]
    assert len(staged) == summary["n"] == 200
    assert passed(staged, "order") == summary["passed"]
    pairs = Counter()
    for same, modified in zip(routes, staged, strict=True):
        for key in ("source", "destination", "group"):
            assert same[key] == modified[key]
        assert same["slide_mm"] == modified["actual_mm"]
        assert (
            float(modified["close_mm"]) == 0 and float(modified["hold_end_mm"]) == 5.4
        )
        assert same["order"] == modified["old_passed"]
        assert modified["order"] == modified["success"]
        pairs[same["order"], modified["order"]] += 1
    assert pairs["0", "1"] == summary["gained"] and pairs["1", "0"] == summary["lost"]
    assert sum(int(r["warnings"]) for r in staged) == summary["warnings"]
    for k in (
        "old_xy_mm",
        "above_xy_mm",
        "centre_mm",
        "tube_wrist_xy_mm",
        "peak_pad_n",
        "max_grip_drift_mm",
    ):
        values = [abs(float(r[k])) for r in staged if r[k]]
        assert summary[k]["n"] == len(values)
        assert min(values) == summary[k]["low"] and max(values) == summary[k]["high"]
    samples = read(OUT / "centre_brake.csv")
    preview = BASE[:3] + BACK[:3]
    assert [(r["source"], r["destination"], r["mode"]) for r in samples] == [
        (a, b, m) for a, b in preview for m in ("regular", "zero", "staged")
    ]
    for group, expected in (("zero", routes), ("staged", staged)):
        by_id = {r["source"]: r for r in expected}
        for trial in samples:
            if trial["mode"] == group:
                original = by_id[trial["source"]]
                assert (
                    original["order"] == trial["passed"]
                    and original["failure"] == trial["failure"]
                )
    print(
        "Zero clamp with a return to nominal hold", summary["passed"], "/", len(staged)
    )
    loads = read(OUT / "contact_zones.csv")
    assert Counter((r["source"], r["group"], r["phase"]) for r in loads) == Counter(
        product(A + B, ("nominal", "zero", "zero_high"), ("close", "hold"))
    )
    for r in loads:
        assert int(r["both_regions"]) == (
            int(r["both_on_cap"]) & int(r["both_on_body"])
        )
        assert int(r["observed"]) >= int(r["success"])
        if r["centre_mm"]:
            shares = [float(r[k]) for k in ("cap_share", "neck_share", "body_share")]
            assert min(shares) >= 0 and abs(sum(shares) - 1.0) < 1e-12
    for group, phase in product(("nominal", "zero", "zero_high"), ("close", "hold")):
        sub = [r for r in loads if r["group"] == group and r["phase"] == phase]
        stats = doc["contact_zones"][group + "_" + phase]
        for key in (
            "observed",
            "success",
            "both_on_cap",
            "both_on_body",
            "both_regions",
        ):
            assert sum(int(r[key]) for r in sub) == stats[key]
        for k in ("cap_share", "neck_share", "body_share", "centre_mm"):
            group_values = [float(r[k]) for r in sub if r[k]]
            if group_values:
                x = stats[k]
                assert (
                    len(group_values) == x["n"]
                    and min(group_values) == x["low"]
                    and max(group_values) == x["high"]
                )
                assert abs(fmean(group_values) - x["mean"]) < 1e-12
        print(
            "Cap and body on both sides",
            group,
            phase,
            stats["both_regions"],
            "/",
            len(sub),
        )


def registered(doc):
    key = ("block", "source", "mode")
    optical = {tuple(r[k] for k in key): r for r in read(OUT / "midline.csv")}
    assert len(optical) == 1400
    controls = read(OUT / "registered.csv")
    assert len(controls) == 2800

    def check(seq, values):
        assert len(seq) == values["n"] and passed(seq, "success") == values["passed"]
        assert sum(int(r["warnings"]) for r in seq) == values["warnings"]
        assert Counter(r["failure"] for r in seq if r["failure"]) == values["stops"]
        assert (
            max(
                (float(r["max_grip_drift_mm"]) for r in seq if r["success"] == "1"),
                default=None,
            )
            == values["max_drift_mm"]
        )

    for setting in ("regular", "zero"):
        rows = [r for r in controls if r["setting"] == setting]
        assert Counter(tuple(r[k] for k in key) for r in rows) == Counter(
            optical.keys()
        )
        for r in rows:
            assert r["visual"] == optical[tuple(r[k] for k in key)]["original"]
            assert region(r["source"]) == r["zone"]
            if r["success"] == "1":
                assert r["phase"] == "hold" and float(r["max_grip_drift_mm"]) <= 0.4
        stats = doc["registered"][setting]
        check(rows, stats["all"])
        check([r for r in rows if r["visual"] == "0"], stats["visual_stops"])
        for block in ("protocol", "fresh", "confirm"):
            check([r for r in rows if r["block"] == block], stats[block])
        for zone in ("corner", "edge", "middle"):
            check(
                [r for r in rows if r["zone"] == zone and r["mode"] == "mixed"],
                stats["mixed"][zone],
            )
        print("Pose reference", setting, stats["all"]["passed"], "/", len(rows))


def audit_rows(rows, ref):
    assert len(rows) == ref["n"] and passed(rows, "success") == ref["passed"]
    assert sum(int(r["previous"]) for r in rows) == ref["previous"]
    assert sum(r["previous"] < r["success"] for r in rows) == ref["gained"]
    assert sum(r["previous"] > r["success"] for r in rows) == ref["lost"]
    assert sum(int(r["warnings"]) for r in rows) == ref["warnings"]
    assert sum(int(r["collision"]) for r in rows) == ref["collisions"]
    assert Counter(r["failure"] for r in rows if r["failure"]) == ref["reasons"]
    assert ref["expert"] == 0


def renderer(doc):
    key = ("block", "source", "mode")
    earlier = {
        tuple(r[k] for k in key): r["original"] for r in read(OUT / "midline.csv")
    }
    current = read(OUT / "rgb_replay.csv")
    assert len(earlier) == len(current) == 1400
    assert Counter(tuple(r[k] for k in key) for r in current) == Counter(earlier.keys())
    for r in current:
        assert r["previous"] == earlier[tuple(r[k] for k in key)]
        assert r["zone"] == region(r["source"])
        assert r["expert_steps"] == "0" and int(r["observations"]) > 0
        if r["success"] == "1":
            assert r["phase"] == "hold" and r["collision"] == "0"

    table = doc["rgb_replay"]
    audit_rows(current, table["all"])
    for name in ("protocol", "fresh", "confirm"):
        audit_rows([r for r in current if r["block"] == name], table[name])
    audit_rows([r for r in current if r["mode"] == "nominal"], table["nominal"])
    for area in ("corner", "edge", "middle"):
        audit_rows(
            [r for r in current if r["mode"] == "mixed" and r["zone"] == area],
            table["mixed"][area],
        )
    print("CPU optical replay", table["all"]["passed"], "/", len(current))


def mounting(doc):
    stats = doc["mount_pairs"]
    fields = ("block", "source", "mode")

    def index(r):
        return tuple(r[k] for k in fields)

    before = {
        index(r): r
        for r in read(OUT / "rgb_replay.csv")
        if r["mode"] in {"camera", "mixed"}
    }
    failed = {k for k, r in before.items() if r["success"] == "0"}
    assert len(before) == 700 and len(failed) == 18
    trials = read(OUT / "mount_pairs.csv")
    assert Counter(r["reset"] for r in trials) == {
        "both": 700,
        "repeat": 18,
        "wrist": 18,
        "side": 18,
    }
    for r in trials:
        x = before[index(r)]
        assert r["previous"] == x["success"] and r["previous_reason"] == x["failure"]
        assert r["zone"] == region(r["source"]) and int(r["observations"]) > 0
        assert r["expert_steps"] == "0" and r["same_actions"] in {"0", "1"}
        if r["success"] == "1":
            assert r["phase"] == "hold" and r["collision"] == "0"
    for tag in ("repeat", "wrist", "side", "both"):
        part = [r for r in trials if r["reset"] == tag]
        assert {index(r) for r in part} == (set(before) if tag == "both" else failed)
        audit_rows(part, stats[tag])
        assert sum(int(r["same_actions"]) for r in part) == stats[tag]["same_actions"]
    both = [r for r in trials if r["reset"] == "both"]
    for mode in ("camera", "mixed"):
        rows = [r for r in both if r["mode"] == mode]
        audit_rows(rows, stats[mode])
        if mode == "mixed":
            for field, values in [
                ("zone", ("corner", "edge", "middle")),
                ("block", ("protocol", "fresh", "confirm")),
            ]:
                for key in values:
                    audit_rows([r for r in rows if r[field] == key], stats[key])
    print("Camera extrinsics, affected cases", stats["both"]["passed"], "/", len(both))


def prealign(doc):
    from statistics import median

    def key(r):
        return r["block"], r["source"], r["mode"]

    raw = read(OUT / "rgb_replay.csv")
    reset = read(OUT / "mount_pairs.csv")
    base = {("repeat", key(r)): r for r in raw}
    base.update({("both", key(r)): r for r in reset if r["reset"] == "both"})
    for study in ("prealign", "two_moves"):
        data = read(OUT / (study + ".csv"))
        assert len(base) == len(data) == 2100
        assert {(r["reset"], key(r)) for r in data} == set(base)
        for r in data:
            before = base[r["reset"], key(r)]
            assert r["zone"] == region(r["source"])
            assert (
                r["previous"] == before["success"]
                and r["previous_reason"] == before["failure"]
            )
            if study == "two_moves":
                assert before["seconds"] == r["prior_seconds"]
                assert before["collision"] == r["previous_collision"]
                assert before["warnings"] == r["previous_warnings"]
                if r["success"] == "1":
                    assert int(r["horizontal_moves"]) > 0
            assert r["initial_actions_identical"] == "1"
            assert r["expert_steps"] == "0" and int(r["observations"]) > 0
            if r["success"] == "1":
                assert r["phase"] == "hold" and r["collision"] == "0"
        for mode in ("repeat", "both"):
            trials = [
                r
                for r in data
                if r["reset"] == mode or r["mode"] not in ("mixed", "camera")
            ]
            assert len(trials) == 1400 and {key(r) for r in trials} == {
                key(r) for r in raw
            }
            stats = doc[study][mode]
            audit_rows(trials, stats)
            assert stats["sources"] == len({r["source"] for r in trials}) == 200
            dt = [
                float(r["seconds"]) - float(r["prior_seconds"])
                for r in trials
                if r["success"] == r["previous"] == "1"
            ]
            assert (
                len(dt) == stats["joint_passes"]
                and median(dt) == stats["median_extra_s_on_joint_pass"]
            )
            audit_rows([r for r in trials if r["mode"] == "nominal"], stats["nominal"])
            audit_rows(
                [r for r in trials if r["block"] == "protocol"], stats["protocol"]
            )
            mixed = [r for r in trials if r["mode"] == "mixed"]
            audit_rows(mixed, stats["mixed"])
            for k in ("corner", "edge", "middle"):
                audit_rows([r for r in mixed if r["zone"] == k], stats["by_zone"][k])
            for k in ("protocol", "fresh", "confirm"):
                audit_rows([r for r in mixed if r["block"] == k], stats["by_block"][k])
            print(study, mode, stats["passed"], "/", len(trials))
        if study == "prealign":
            single = data
            base = {(r["reset"], key(r)): r for r in single}

    extra = read(OUT / "holdout.csv")
    assert Counter(r["source"] for r in extra) == Counter(A + B)
    for r in extra:
        assert (r["block"], r["mode"], r["reset"]) == ("holdout", "mixed", "both")
        assert r["zone"] == region(r["source"])
        assert r["previous"] in ("0", "1") and bool(r["previous_reason"]) == (
            r["previous"] == "0"
        )
        assert r["initial_actions_identical"] == "1" and r["expert_steps"] == "0"
        if r["success"] == "1":
            assert (
                r["phase"] == "hold"
                and r["collision"] == "0"
                and int(r["horizontal_moves"]) > 0
            )
    stats = doc["two_moves"]["holdout"]
    audit_rows(extra, stats)
    for k in ("corner", "edge", "middle"):
        audit_rows([r for r in extra if r["zone"] == k], stats["by_zone"][k])
    assert sum(int(r["previous_warnings"]) for r in extra) == stats["previous_warnings"]
    assert (
        sum(int(r["previous_collision"]) for r in extra) == stats["previous_collisions"]
    )
    assert (
        Counter(r["previous_reason"] for r in extra if r["previous_reason"])
        == stats["previous_reasons"]
    )
    print("New pairs", stats["previous"], "to", stats["passed"], "out of", len(extra))
    controls = read(OUT / "holdout_registered.csv")
    reference = {r["source"]: r for r in extra}
    assert Counter(r["source"] for r in controls) == Counter(A + B)
    for r in controls:
        assert r["zone"] == region(r["source"])
        assert (r["block"], r["mode"], r["setting"]) == ("holdout", "mixed", "regular")
        assert r["visual"] == reference[r["source"]]["success"]
        if r["success"] == "1":
            assert r["phase"] == "hold" and 0 <= float(r["max_grip_drift_mm"]) <= 0.4
    sections = {
        "all": controls,
        "visual_stops": [r for r in controls if r["visual"] == "0"],
    }
    sections.update(
        {
            k: [r for r in controls if r["zone"] == k]
            for k in ("corner", "edge", "middle")
        }
    )
    for name, part in sections.items():
        s = doc["holdout_registered"][name]
        assert len(part) == s["n"] and passed(part, "success") == s["passed"]
        assert sum(int(r["warnings"]) for r in part) == s["warnings"]
        assert Counter(r["failure"] for r in part if r["failure"]) == s["stops"]
        assert (
            max(
                (float(r["max_grip_drift_mm"]) for r in part if r["success"] == "1"),
                default=None,
            )
            == s["max_drift_mm"]
        )
    print(
        "New physical control",
        doc["holdout_registered"]["all"]["passed"],
        "/",
        len(controls),
    )
    data = single
    a = read(OUT / "pass_wall_diagonal.csv")
    b = read(OUT / "pass_wall_lateral.csv")
    for seq in (a, b):
        assert float(seq[0]["t_s"]) == 0
        assert all(float(r["t_s"]) < float(s["t_s"]) for r, s in zip(seq, seq[1:]))
    assert (
        a[0]["height_mm"] == b[0]["height_mm"]
        and a[0]["outward_mm"] == b[0]["outward_mm"]
    )
    assert float(a[-1]["distance_mm"]) < 0 < min(float(r["distance_mm"]) for r in b)
    (sample,) = [
        r
        for r in data
        if r["reset"] == "both" and key(r) == ("confirm", "AA10", "mixed")
    ]
    assert sample["previous_reason"] == "robot_contact" and sample["success"] == "1"


def verify_ak10(rows):
    (pair,) = [r for r in rows if r["source"] == "AK10" and r["study"] == "matched"]
    assert pair["previous"] == "1" and pair["success"] == "0"
    assert pair["phase"] == "clamp" and pair["failure"] == "negative_separation"
    for name in ("double", "waypoint"):
        trace = read(OUT / f"ak10_{name}.csv")
        assert all(float(r["clamp_s"]) == i / 1920 for i, r in enumerate(trace, 1))
        for r in trace:
            assert all(
                float(r[f"{zone}_J{jaw}_N"]) >= 0
                for zone in ("cap", "body")
                for jaw in (1, 2)
            )
        assert not any(float(r["wall_um"]) < 0 for r in trace[:-1] if r["wall_um"])
        if name == "double":
            assert len(trace) == 960 and all(
                float(trace[-1][f"body_J{j}_N"]) > 0 for j in (1, 2)
            )
        else:
            assert (
                len(trace) < 960
                and float(trace[-1]["wall_um"]) == float(pair["worst_um"]) < 0
            )
            assert min(float(trace[-1][f"cap_J{j}_N"]) for j in (1, 2)) > 0
            assert all(float(r[f"body_J{j}_N"]) == 0 for r in trace for j in (1, 2))


def verify_bk9(rows):
    profiles = {r["case"]: r for r in read(OUT / "bk9_summary.csv")}
    assert set(profiles) == {
        "diagonal",
        "double",
        "waypoint",
        "reg",
        "drift",
        "approach",
    }
    (hold,) = [r for r in read(OUT / "holdout.csv") if r["source"] == "BK9"]
    (after,) = [r for r in rows if r["source"] == "BK9" and r["study"] == "matched"]
    for name, passed in (
        ("diagonal", hold["previous"]),
        ("double", hold["success"]),
        ("waypoint", after["success"]),
    ):
        info = profiles[name]
        assert info["passed"] == passed and info["source"] == "BK9"
        path = read(OUT / f"bk9_{name}.csv")
        assert len(path) == int(info["n"]) and all(
            float(r["t_s"]) == i / 1920 for i, r in enumerate(path)
        )
        assert min(float(r["distance_mm"]) for r in path) == float(
            info["min_distance_mm"]
        )
        last = path[-1]
        assert (
            last["height_mm"] == info["last_height_mm"]
            and last["t_s"] == info["last_time_s"]
        )
        assert all(r["reported_pairs"] == "0" for r in path[:-1])
        assert last["reported_pairs"] == info["contacts"]
        if passed == "0":
            assert int(last["reported_pairs"]) > 0 and info["phase"] == "descent"
            assert float(last["contact_distance_mm"]) <= float(
                last["contact_margin_mm"]
            )
            assert last["contact_distance_mm"] == info["contact_distance_mm"]
            assert last["contact_margin_mm"] == info["contact_margin_mm"]
        else:
            assert info["phase"] == "hold" and last["reported_pairs"] == "0"


def overhead(doc):
    def key(r):
        return r["reset"], r["block"], r["mode"], r["source"]

    old = read(OUT / "two_moves.csv") + read(OUT / "holdout.csv")
    ref = {key(r): r for r in old}
    rows = read(OUT / "overhead.csv")
    assert len(ref) == 2300 and len({key(r) for r in rows}) == len(rows) == 2500
    assert Counter(r["study"] for r in rows) == {
        "reference": 1400,
        "shifted": 700,
        "matched": 200,
        "fresh": 200,
    }
    assert {key(r) for r in rows if r["study"] != "fresh"} == set(ref)
    for r in rows:
        assert r["zone"] == region(r["source"]) and int(r["added_ticks"]) > 0
        assert r["previous"] in {"0", "1"} and bool(r["previous_reason"]) == (
            r["previous"] == "0"
        )
        assert r["expert_steps"] == "0" and int(r["observations"]) > 0
        if r["success"] == "1":
            assert r["phase"] == "hold" and r["collision"] == "0"
        if r["study"] == "fresh":
            assert key(r)[:3] == ("both", "replication", "mixed")
            continue
        before = ref[key(r)]
        for col, value in (
            ("previous", "success"),
            ("previous_reason", "failure"),
            ("prior_seconds", "seconds"),
            ("previous_warnings", "warnings"),
            ("previous_collision", "collision"),
        ):
            assert r[col] == before[value]
        expected = "reference"
        if r["block"] == "holdout":
            expected = "matched"
        elif r["mode"] in ("camera", "mixed") and r["reset"] == "repeat":
            expected = "shifted"
        assert r["study"] == expected
    verify_bk9(rows)
    verify_ak10(rows)
    known = [r for r in rows if r["study"] in ("reference", "shifted")]
    for block in ("matched", "fresh", "both", "repeat"):
        if block in ("matched", "fresh"):
            seq = [r for r in rows if r["study"] == block]
            assert Counter(r["source"] for r in seq) == Counter(A + B)
        else:
            seq = [
                r
                for r in known
                if r["reset"] == block or r["mode"] not in ("mixed", "camera")
            ]
            assert len(seq) == 1400
        stats = doc["overhead"][block]
        audit_rows(seq, stats)
        assert stats["sources"] == len({r["source"] for r in seq}) == 200
        assert stats["previous_warnings"] == sum(
            int(r["previous_warnings"]) for r in seq
        )
        assert stats["previous_collision"] == sum(
            int(r["previous_collision"]) for r in seq
        )
        assert stats["failed_addresses"] == Counter(
            r["source"] for r in seq if r["success"] == "0"
        )
        mixed = [r for r in seq if r["mode"] == "mixed"]
        audit_rows(mixed, stats["mixed"])
        for kind in ("corner", "edge", "middle"):
            audit_rows([r for r in seq if r["zone"] == kind], stats["details"][kind])
            audit_rows([r for r in mixed if r["zone"] == kind], stats["by_zone"][kind])
        times = [
            float(r["seconds"]) - float(r["prior_seconds"])
            for r in seq
            if r["success"] == r["previous"] == "1"
        ]
        assert stats["joint_passes"] == len(times) and stats[
            "median_extra_s_on_joint_pass"
        ] == median(times)
        assert (
            stats["median_first_move_s"]
            == median(int(r["added_ticks"]) for r in seq) / 1920
        )
        print(
            "Before imaging",
            block,
            stats["previous"],
            "to",
            stats["passed"],
            "/",
            len(seq),
        )


def terminal():
    rows = read(OUT / "terminal.csv")
    assert Counter(r["mode"] for r in rows) == {"regular": 20, "staged": 1}
    for mode, matrix in (("regular", "returns"), ("staged", "staged_matrix")):
        (route,) = [
            r
            for r in read(OUT / (matrix + ".csv"))
            if r["source"] == "BK2" and r["destination"] == "AA10"
        ]
        seq = [r for r in rows if r["mode"] == mode]
        for i, row in enumerate(seq, 1):
            for k in (
                "source",
                "destination",
                "phase",
                "order",
                "warnings",
                "above_xy_mm",
                "peak_press_N",
            ):
                assert row[k] == route[k]
            assert row["reason"] == route["failure"] and int(row["sample"]) == i
            assert float(row["floor_force_N"]) > 0 and float(row["axis_z"]) > 0
            assert (
                0 <= float(row["gap_um"]) <= 47.5
                and float(row["z_above_floor_mm"]) <= 0.0475
            )
            assert (float(row["wall_margin_mm"]) >= 0) == (mode == "regular")
            assert (
                row["geometry"]
                == row["support"]
                == row["order"]
                == str(int(mode == "regular"))
            )
    print("BK2 to AA10: 20/20 supported in regular, staged stopped on sample 1")


def full_staged(doc):
    rows = read(OUT / "staged_matrix.csv")
    assert len(rows) == 20000
    pairs = [(r["source"], r["destination"]) for r in rows]
    assert Counter(pairs) == Counter(product(A, B)) + Counter(product(B, A))
    original = read(OUT / "staged_transfer.csv")
    sample = {(r["source"], r["destination"]): r for r in original}
    assert len(sample) == len(original) == 200
    for key, row in zip(pairs, rows):
        assert row["reused"] == str(int(key in sample))
        if key in sample:
            for field in (*PHASES, "warnings", "failure", "above_xy_mm", "centre_mm"):
                assert row[field] == sample[key][field], (key, field)
            assert row["drift_mm"] == sample[key]["max_grip_drift_mm"]
        if row["order"] == "1":
            assert row["phase"] == "dwell"
            assert 0.075 <= float(row["peak_press_N"]) <= 1.0
            assert 0.0 <= float(row["drift_mm"]) <= 0.4

    def check(seq, stats):
        assert len(seq) == stats["n"] and passed(seq, "order") == stats["passed"]
        assert sum(int(r["lift"]) for r in seq) == stats["lifted"]
        assert sum(int(r["warnings"]) for r in seq) == stats["warnings"]
        assert Counter(r["failure"] for r in seq if r["failure"]) == stats["reasons"]
        for name in ("above_xy_mm", "drift_mm"):
            assert (
                max((float(r[name]) for r in seq if r[name]), default=None)
                == stats["max_" + name]
            )

    report = doc["staged_matrix"]
    check(rows, report)
    for rack in "AB":
        check([r for r in rows if r["source"][0] == rack], report["directions"][rack])
    for slot, by in (("source", "source_zone"), ("destination", "target_zone")):
        for group in ("corner", "edge", "middle"):
            check([r for r in rows if region(r[slot]) == group], report[by][group])
    compare = doc["independent"]
    assert compare["orders"] == 200 and compare["passed"] == sum(
        int(r["success"]) for r in read(OUT / "loaded.csv")
    )
    assert (
        compare["maximum_absolute_error"]
        and max(compare["maximum_absolute_error"].values()) <= 1.0e-8
    )
    print(
        "Staged",
        report["passed"],
        "/",
        len(rows),
        "incl.",
        len(original),
        "matched cases",
    )


def weight(doc):
    trials = read(OUT / "weight.csv")
    assert len(trials) == 600 and set(doc["weight"]) == {"1", "2", "4"}
    for scale, stats in doc["weight"].items():
        seq = [r for r in trials if r["scale"] == scale]
        assert Counter(r["source"] for r in seq) == Counter(A + B)
        assert abs(float(scale) * 3.5 - stats["mass_g"]) < 1e-5
        assert all(
            float(r["mass_g"]) == stats["mass_g"] and float(r["mu"]) == 0.2 for r in seq
        )
        assert passed(seq, "success") == stats["success"] and stats["n"] == len(seq)
        assert sum(int(r["warnings"]) for r in seq) == stats["warnings"]
        assert (
            dict(Counter(r["failure"] for r in seq if r["failure"]))
            == stats["failures"]
        )
        drift = [float(r["max_grip_drift_mm"]) for r in seq if r["success"] == "1"]
        assert max(drift, default=None) == stats["max_drift_mm"]
        print(scale, "x nominal tube mass", stats["success"], "/", stats["n"])


def vision(doc):
    data = read(OUT / "vision.csv")
    trials = read(OUT / "vision_trials.csv")
    assert len(trials) == 2400
    by_test = {(r["block"], r["mode"], r["source"], r["method"]): r for r in trials}
    assert len(by_test) == 2400
    optical = read(OUT / "optical_edge.csv")
    central = read(OUT / "midline.csv")
    assert (
        len(central)
        == len({(r["block"], r["mode"], r["source"]) for r in central})
        == 1400
    )
    for block, n in (("protocol", 1000), ("fresh", 200), ("confirm", 200)):
        cases = [r for r in central if r["block"] == block]
        stats = doc["midline"][block]
        assert len(cases) == n == stats["n"] and {r["source"] for r in cases} == set(
            A + B
        )
        for r in cases:
            for method in ("original", "midline"):
                assert r[method] in ("1", "0")
                assert bool(r[method + "_failure"]) == (r[method] == "0")
            if block == "confirm":
                assert r["mode"] == "mixed"
            else:
                base = by_test[block, r["mode"], r["source"], "rims"]
                for name in ("success", "failure", "warnings", "collision"):
                    col = "original" if name == "success" else "original_" + name
                    assert base[name] == r[col]
        for key in (
            "original",
            "midline",
            "original_warnings",
            "midline_warnings",
            "original_collision",
            "midline_collision",
        ):
            assert stats[key] == sum(int(r[key]) for r in cases)
        pair = Counter((r["original"], r["midline"]) for r in cases)
        assert pair["0", "1"] == stats["gained"] and pair["1", "0"] == stats["lost"]
        assert pair["0", "0"] == stats["neither"]
        print(block, "central arcs", stats["original"], "->", stats["midline"], "/", n)
    repeat = json.loads((OUT / "optical_repeat.json").read_bytes())
    assert 0 <= repeat["across_batches"] <= repeat["affected"] <= 200
    for method in ("rims", "address"):
        for block in ("protocol", "fresh"):
            key = method + "_" + block
            old, rerun = repeat["original"][key], repeat["repeated"][key]
            assert rerun["n"] <= old["total"]
            assert rerun["before"] + rerun["gained"] - rerun["lost"] == rerun["after"]
            if method == "rims":
                current = doc["visual"][block][method]
                count, success = current["total"], current["success"]
            else:
                subset = [
                    r
                    for r in optical
                    if (r["group"] == "additional") == (block == "fresh")
                ]
                count = len(subset)
                success = sum(int(r["all_windows"]) for r in subset)
            assert count == old["total"]
            assert success == old["success"] + rerun["gained"] - rerun["lost"]
    print("Optical repeats", repeat["affected"], "addresses")

    assert (
        len(optical)
        == len({(r["group"], r["mode"], r["source"]) for r in optical})
        == 240
    )
    assert len({r["source"] for r in optical}) == 40
    for k, n in (("discovery", 80), ("individual", 120), ("additional", 40)):
        block = "fresh" if k == "additional" else "protocol"
        current = [r for r in optical if r["group"] == k]
        s = doc["optical_edge"][k]
        assert len(current) == s["n"] == n
        for r in current:
            assert r["source"][2:] in ("9", "10")
            assert (r["mode"] in ("nominal", "mixed")) == (k != "individual")
            first = by_test[block, r["mode"], r["source"], "rims"]
            assert (
                first["success"] == r["masked"]
                and first["failure"] == r["masked_failure"]
            )
            assert first["collision"] == r["masked_collision"]
            assert r["all_windows"] in ("1", "0") and bool(r["other_failure"]) == (
                r["all_windows"] == "0"
            )
        counts = Counter((r["masked"], r["all_windows"]) for r in current)
        assert s["both"] == counts["1", "1"] and s["neither"] == counts["0", "0"]
        assert s["gained"] == counts["0", "1"] and s["lost"] == counts["1", "0"]
        for field in (
            "masked",
            "all_windows",
            "masked_warnings",
            "other_warnings",
            "masked_collision",
            "other_collision",
        ):
            key = field + "s" if field.endswith("collision") else field
            assert s[key] == sum(int(r[field]) for r in current)
        print("End columns", k, s["masked"], "->", s["all_windows"], "/", n)
    keys = ("block", "method", "rack", "mode", "region")
    assert len(data) == len({tuple(r[k] for k in keys) for r in data}) == 96
    for block, n in (("protocol", 1000), ("fresh", 200)):
        pair = doc["visual"][block]["paired"]
        changes = Counter()
        for r in trials:
            if r["block"] != block or r["method"] != "stock":
                continue
            other = by_test[block, r["mode"], r["source"], "rims"]
            changes[r["success"], other["success"]] += 1
        assert sum(pair.values()) == n and pair == {
            "both": changes["1", "1"],
            "gained": changes["0", "1"],
            "lost": changes["1", "0"],
            "neither": changes["0", "0"],
        }
        for method, recovered in (("stock", "lost"), ("rims", "gained")):
            stats = doc["visual"][block][method]
            subset = [r for r in data if r["block"] == block and r["method"] == method]
            complete = [r for r in subset if r["region"] == "all"]
            assert len(complete) == n // 100
            for row in complete:
                for_run = [
                    by_test[block, row["mode"], a, method]
                    for a in (A if row["rack"] == "A" else B)
                ]
                assert passed(for_run, "success") == int(row["success"])
                assert sum(int(r["warnings"]) for r in for_run) == int(row["warnings"])
                assert sum(int(r["collision"]) for r in for_run) == int(
                    row["collisions"]
                )
                assert (
                    sorted(r["source"] for r in for_run if r["failure"])
                    == row["failed_slots"].split()
                )
                assert dict(
                    Counter(r["failure"] for r in for_run if r["failure"])
                ) == json.loads(row["failures"])
                cells = [
                    r
                    for r in subset
                    if r["region"] != "all"
                    and r["mode"] == row["mode"]
                    and r["rack"] == row["rack"]
                ]
                assert sorted(int(t["total"]) for t in cells) == [4, 32, 64]
                for k in ("total", "success", "warnings", "collisions", "expert_steps"):
                    assert sum(int(t[k]) for t in cells) == int(row[k])
                assert len(row["failed_slots"].split()) == int(row["total"]) - int(
                    row["success"]
                )
            for k in ("total", "success", "warnings", "collisions", "expert_steps"):
                assert sum(int(t[k]) for t in complete) == stats[k]
            assert stats["expert_steps"] == 0 and stats["total"] == n
            assert stats["success"] == pair["both"] + pair[recovered]
            print(block, method, stats["success"], "/", n)


if __name__ == "__main__":
    check_design()
    loaded(False)
    summary = json.loads((OUT / "validation.json").read_bytes())
    assert summary["simulation"] and not summary["hardware"]
    forward = routes("orders", A, B, BASE)
    backward = routes("returns", B, A, BACK)
    regions(forward, backward)
    paired_routes(summary, forward + backward)
    geometry(summary)
    zero_target(summary)
    registered(summary)
    renderer(summary)
    mounting(summary)
    prealign(summary)
    overhead(summary)
    full_staged(summary)
    terminal()
    weight(summary)
    vision(summary)
