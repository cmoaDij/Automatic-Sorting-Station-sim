"""Independent offline replays of pose perturbations. Keep the stop checks active."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import cos, pi, sin
from multiprocessing import get_context
from time import perf_counter

from common import ROOT, sha
from pickup import ADDRESSES, FullRacks, Pick

SUITES = ("offsets", "lateral", "extremes", "high_extremes", "zero_extremes")
PROBES = [r + a for r in "AB" for a in ("A1", "A10", "K1", "K10", "J10", "E5", "G4")]


def cases(suite):
    if suite in ("offsets", "lateral"):
        radii = {"xy18": 0.18, "xy28": 0.28}
        if suite == "lateral":
            radii = {"xy1475": 0.1475, **radii}
        sources = PROBES if suite == "offsets" else ADDRESSES
        for (key, radius), i in product(radii.items(), range(8)):
            theta = pi * i / 4
            xy = [round(radius * v, 9) for v in (cos(theta), sin(theta))]
            for a in sources:
                yield a, f"{key}_{i * 45}", [*xy, 0.0]
        if suite == "offsets":
            for z, a in product((-0.34, 0.34, 1.1, 2.2), PROBES):
                yield a, f"z{z:+.2f}", [0.0, 0.0, z]
        return
    for x, y, z in product((-1, 1), repeat=3):
        code = "xyz" + "".join("p" if n > 0 else "m" for n in (x, y, z))
        dz = z * 0.11 + (2.2 if suite == "high_extremes" else 0.0)
        for a in ADDRESSES:
            yield a, code, [0.09 * x, 0.09 * y, dz]


def experiment(cell, suite, a, code, displacement):
    cell.bias_xy_mm = displacement[:2]
    cell.bias_mm = displacement[2]
    test = Pick(cell)
    if suite == "zero_extremes":
        test.target_mm = 0.0
    peer = ("A" if a.startswith("B") else "B") + a[1:]
    r = test.run(a, peer, until="pickup")
    assert len(cell.order) == 200 and cell.order[0] == a
    if r["success"]:
        assert r["phase"] == "hold" and r["initial_supported"] == 200
        assert r["max_grip_drift_mm"] <= 0.4 and min(r["min_pad_n"]) >= 0.028
        assert abs(test.ctrl_mm - test.target_mm) < 1.0e-9
        if suite not in ("offsets", "lateral"):
            c = cell.data.contact
            active = (cell.contacts.pad[c.geom] > 0).any(axis=1)
            assert set(c.friction[active, 0]) == {0.2}
    return {
        "source": a,
        "group": code,
        "xyz_mm": displacement,
        "success": int(r["success"]),
        "failure": r.get("failure", "").split(":")[0],
        "warnings": int(sum(r["warnings"])),
        "drift_mm": r.get("max_grip_drift_mm"),
    }


def init(suite):
    global cell, name
    name = suite
    cell = FullRacks()
    if suite not in ("offsets", "lateral"):
        cell.model.geom_friction[cell.contacts.pad > 0, 0] = 0.2


def simulate(case):
    return experiment(cell, name, *case)


def run(suite, full, verify, workers):
    folder = ROOT / "work/pose" / suite
    header = folder / "inputs.json"
    pins = {
        p: sha(ROOT / p)
        for p in (
            "src/cell.py",
            "src/pickup.py",
            "src/offsets.py",
            "check/compiled/model.json",
            "check/compiled/model.npz",
        )
    }
    spec = {"suite": suite, "files": pins}
    if not (full or verify):
        init(suite)
        for case in cases(suite):
            if case[0] == "AA1":
                print(simulate(case))
        return
    if full and not header.exists():
        folder.mkdir(exist_ok=True, parents=True)
        header.write_text(json.dumps(spec, indent=2), encoding="utf8")
    assert json.loads(header.read_bytes()) == spec
    planned = list(cases(suite))

    def path(a, key):
        return folder / f"{a}_{key}.json"

    todo = [case for case in planned if not path(*case[:2]).exists()]
    if full and todo:
        start = perf_counter()
        with ProcessPoolExecutor(
            workers,
            mp_context=get_context("spawn"),
            initializer=init,
            initargs=(suite,),
        ) as pool:
            for i, row in enumerate(pool.map(simulate, todo), 1):
                f = path(row["source"], row["group"])
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(row, allow_nan=False), encoding="utf8")
                tmp.replace(f)
                if i == 1 or i % 20 == 0:
                    print(
                        suite,
                        i,
                        "/",
                        len(todo),
                        round(perf_counter() - start, 1),
                        "s",
                        flush=True,
                    )
    results = {}
    for a, key, xyz in planned:
        r = json.loads(path(a, key).read_bytes())
        assert (r["source"], r["group"], r["xyz_mm"]) == (a, key, xyz)
        results[a, key] = r
    n = {"offsets": 280, "lateral": 4800}.get(suite, 1600)
    assert len(results) == len(list(folder.glob("*_*.json"))) == n
    print(suite, Counter(r["failure"] or "pass" for r in results.values()))
    if verify:
        with (ROOT / "results" / (suite + ".csv")).open(encoding="utf8") as f:
            expected = list(csv.DictReader(f))
        assert (
            len(expected)
            == len(results)
            == len({(r["source"], r["group"]) for r in expected})
        )
        for row in expected:
            item = results[row["source"], row["group"]]
            for col in ("success", "warnings", "failure"):
                assert str(item[col]) == row[col], (suite, row, item)
            if suite == "lateral":
                assert item["xyz_mm"] == [float(row["x"]), float(row["y"]), 0.0]
            if suite == "offsets":
                assert item["xyz_mm"] == [float(row[col]) for col in ("x", "y", "z")]
        print("All", len(expected), "checks matched, including stop categories.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=SUITES)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--all", action="store_true", help="Run or resume the complete suite."
    )
    mode.add_argument(
        "--verify", action="store_true", help="Compare all records with results."
    )
    parser.add_argument("--workers", type=int, default=1)
    opt = parser.parse_args()
    run(opt.suite, opt.all, opt.verify, opt.workers)
