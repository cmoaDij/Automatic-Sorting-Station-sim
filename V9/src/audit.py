"""Verify the release files, all source slots and optionally a fresh pickup replay."""

import argparse
from collections import Counter
import csv
import json
from math import isclose

from common import ROOT, sha

OUT = ROOT / "results"
SLOTS = [a + str(i) for a in "ABCDEFGHJK" for i in range(1, 11)]
A = ["A" + q for q in SLOTS]
B = ["B" + q for q in SLOTS]


def read(name):
    with name.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def region(s):
    return ("middle", "edge", "corner")[int(s[1] in "AK") + int(s[2:] in ("1", "10"))]


def check_design():
    files = json.loads((OUT / "design_sha256.json").read_bytes())
    for key, digest in files.items():
        assert sha(ROOT / key) == digest, key
    assert set(files) >= {
        p.relative_to(ROOT).as_posix() for p in (ROOT / "parts").rglob("*.*")
    }
    spec = json.loads((ROOT / "design.json").read_bytes())
    assert (spec["components"], spec["material"]) == (2, "PLA")
    assert isclose(spec["tip_below_cap_mm"] - spec["extension_mm"], 9.15)
    assert isclose(spec["above_divider_mm"] + spec["tip_below_cap_mm"], 15.0)
    assert isclose(spec["entry_mm"], spec["datum_mm"] + 2 * spec["inset_mm"])
    assert isclose(spec["entry_mm"] - spec["close_mm"], 1.40)
    assert (
        spec["working_range_mm"][1] > spec["shaft_depth_mm"] > spec["red_end_depth_mm"]
    )
    assert isclose(spec["assembly"][-1]["min_gap_mm"], 0.30)
    gauge = {
        (float(x["slide_mm"]), float(x["depth_mm"])): x
        for x in read(OUT / "aperture.csv")
    }
    assert isclose(float(gauge[0.07, 8.0]["empty_stop_mm"]), 0.37)
    assert float(gauge[0.07, 8.0]["centered_diameter_mm"]) < float(
        gauge[4.4, 8.0]["centered_diameter_mm"]
    )
    assert float(gauge[4.4, 12.1]["centered_diameter_mm"]) < 12.10
    assert min(float(x["whole_path_mm"]) for x in read(OUT / "entry_offsets.csv")) > 0
    for j in (1, 2):
        for refine in (1.0, 1.4):
            study = json.loads((OUT / f"fea/fea_J{j}_{refine}.json").read_bytes())
            assert study["step"] == files[f"parts/hard/V9_J{j}.step"]
    print(len(files), "release files verified")


def loaded(replay):
    rows = read(OUT / "loaded.csv")
    assert [r["source"] for r in rows] == A + B
    assert Counter(r["zone"] for r in rows) == {"corner": 8, "edge": 64, "middle": 128}
    for row in rows:
        assert row["zone"] == region(row["source"])
        if row["success"] == "1":
            assert row["phase"] == "hold" and not row["failure"]
            assert 0.0 <= float(row["max_grip_drift_mm"]) <= 0.40
            assert float(row["min_load_N"]) >= 0.028
        else:
            assert row["success"] == "0" and row["failure"]
    print("Held", sum(int(row["success"]) for row in rows), "/", len(rows))
    if replay:
        observed = read(ROOT / "work/loaded.csv")
        assert len(observed) == len(rows)
        for a, b in zip(rows, observed):
            assert (a["source"], a["success"] == "1") == (
                b["source"],
                b["success"] == "True",
            )
            assert a["warnings"] == b["warning_count"] and a["phase"] == b["stage"]
            if a["success"] == "1":
                assert int(b["initial_supported"]) == 200
                for x, y in (
                    ("lift_mm", "lift_mm"),
                    ("max_grip_drift_mm", "max_drift_mm"),
                    ("min_load_N", "min_jaw_N"),
                ):
                    assert isclose(float(a[x]), float(b[y]), abs_tol=1e-8, rel_tol=0), (
                        a["source"],
                        x,
                    )
        print("Independent replay matches all", len(rows), "records")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--replay",
        action="store_true",
        help="Also compare work/loaded.csv from pickup.py --all.",
    )
    args = p.parse_args()
    check_design()
    loaded(args.replay)
