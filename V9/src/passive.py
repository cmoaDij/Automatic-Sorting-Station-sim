"""Force-limited screen with the exposed material above each cap land included."""

from itertools import product
import csv
import json

from common import ROOT
from structural import condense
from static_stop import system


def check():
    folder = ROOT / "work/fea"
    folder.mkdir(exist_ok=True, parents=True)
    spec = json.loads((ROOT / "design.json").read_bytes())
    rows = []
    for refine, step in ((1.0, 0.5), (1.4, 0.35)):
        for j in (1, 2):
            path = ROOT / "parts/hard" / f"V9_J{j}.step"
            doc = condense(path, j, spec, refine, step, include_upper=True)
            for e, z in product((1500, 2000, 2500, 3000), (0.0, 1.10, 2.20)):
                solve = system(doc, e, z)
                for target in (spec["close_mm"], 0.0):
                    r = solve(spec["entry_mm"], target, [0.0] * 6)
                    rows.append(
                        dict(
                            refine=refine, jaw=j, E_MPa=e, z_mm=z, target_mm=target, **r
                        )
                    )
            group = [
                r
                for r in rows
                if r["refine"] == refine
                and r["jaw"] == j
                and not r["z_mm"]
                and not r["target_mm"]
            ]
            print(
                path.name,
                refine,
                j,
                [
                    (round(r["center_mm"], 3), round(r["upper_solid_N"], 3))
                    for r in group
                ],
                flush=True,
            )
    assert len(rows) == 96
    with (folder / "upper.csv").open("w", newline="", encoding="utf8") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    check()
