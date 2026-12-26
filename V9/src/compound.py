"""Replay the combined fourfold load, zero command, raised pose and residuals."""

import argparse
import csv
import json
from collections import Counter
from math import isclose

from common import ROOT, sha
from offsets import FullRacks, cases, experiment
from pickup import mj, np


def replay(full, verify):
    folder = ROOT / "work/pose/shallow_heavy"
    header = folder / "inputs.json"
    pins = {
        p: sha(ROOT / p)
        for p in (
            "src/cell.py",
            "src/pickup.py",
            "src/offsets.py",
            "src/compound.py",
            "check/compiled/model.json",
            "check/compiled/model.npz",
        )
    }
    if full and not header.exists():
        folder.mkdir(parents=True, exist_ok=True)
        header.write_text(json.dumps(pins, indent=2), encoding="utf8")
    if full or verify:
        assert json.loads(header.read_bytes()) == pins
    if not verify:
        cell = FullRacks()
        m = cell.model
        ids = np.array([m.body(f"vial_{i}").id for i in range(200)])
        assert len(set(ids)) == 200 and np.allclose(m.body_mass[ids], 0.0035)
        m.body_mass[ids] *= 4
        m.body_inertia[ids] *= 4
        m.geom_friction[cell.contacts.pad > 0, 0] = 0.2
        mj.mj_setConst(m, cell.data)
        assert np.allclose(m.body_subtreemass[ids], 0.014)
    results = {}
    counts = Counter()
    for a, key, (x, y, z) in cases("zero_extremes"):
        pose = [x, y, 5.2 + z]
        path = folder / (a + "_" + key + ".json")
        if not (full or verify):
            if a == "AA1":
                print(experiment(cell, "zero_extremes", a, key, pose))
            continue
        if not verify and not path.exists():
            row = experiment(cell, "zero_extremes", a, key, pose)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(row, allow_nan=False), encoding="utf8")
            tmp.replace(path)
        r = json.loads(path.read_bytes())
        assert (r["source"], r["group"], r["xyz_mm"]) == (a, key, pose)
        results[a, key] = r
        counts[r["failure"] or "pass"] += 1
        if full and (len(results) == 1 or len(results) % 20 == 0):
            print(len(results), a, key, dict(counts), flush=True)
    if not (full or verify):
        return
    assert len(results) == len(list(folder.glob("*_*.json"))) == 1600
    if verify:
        with (ROOT / "results/shallow_heavy.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len({(r["source"], r["group"]) for r in rows}) == 1600
        for row in rows:
            item = results[row["source"], row["group"]]
            assert item["xyz_mm"] == [float(row[c]) for c in ("x", "y", "z")]
            for k in ("success", "failure", "warnings"):
                assert str(item[k]) == row[k]
            if item["success"]:
                assert isclose(
                    item["drift_mm"],
                    float(row["max_grip_drift_mm"]),
                    rel_tol=0.0,
                    abs_tol=1.0e-8,
                )
        print("Matched all 1600 combined cases, including held-vial drift.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = p.parse_args()
    replay(args.all, args.verify)
