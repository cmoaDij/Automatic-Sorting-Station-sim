"""Independent replay of zero-target pickup on two fully occupied racks. Simulation only."""

import argparse
import csv
from math import isclose

from pickup import Pick, FullRacks, ADDRESSES, ROOT


def replay(full):
    cell = FullRacks()
    out = ROOT / "work/zero.csv"
    out.parent.mkdir(exist_ok=True)
    rows = []
    for group, z in (("nominal", 0.0), ("high", 2.2), ("extension", 5.2)):
        cell.bias_mm = z
        # FullRacks.plan_for solves the current height for every trial.
        for a in ADDRESSES if full else ("AA1", "AJ10", "BF5"):
            test = Pick(cell)
            test.target_mm = 0.0
            result = test.run(a, ("B" if a[0] == "A" else "A") + a[1:], until="pickup")
            assert len(cell.order) == 200
            if result["success"]:
                assert abs(test.ctrl_mm) < 1.0e-9
                assert result["phase"] == "hold" and result["initial_supported"] == 200
            rows.append(
                dict(
                    group=group,
                    source=a,
                    success=int(result["success"]),
                    warnings=sum(result["warnings"]),
                    slide_mm=getattr(test, "slide_mm", None),
                    failure=result.get("failure", "").split(":")[0],
                )
            )
            if len(rows) % 20 == 0 or not full:
                print(len(rows), rows[-1], flush=True)
    if full:
        with out.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    print(sum(r["success"] for r in rows), "/", len(rows), "held")


def audit():
    def read(f):
        with (ROOT / f).open(encoding="utf8") as h:
            return list(csv.DictReader(h))

    ref = read("results/zero.csv")
    again = read("work/zero.csv")
    assert len(ref) == len(again) == 600
    for p, q in zip(ref, again):
        for k in ("source", "group", "success", "warnings", "failure"):
            assert p[k] == q[k], (p["source"], k)
        assert bool(p["slide_mm"]) == bool(q["slide_mm"])
        if p["slide_mm"]:
            assert isclose(
                float(p["slide_mm"]), float(q["slide_mm"]), abs_tol=1.0e-8, rel_tol=0.0
            )
    print("600 zero-target records matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        audit()
    else:
        replay(args.all)
