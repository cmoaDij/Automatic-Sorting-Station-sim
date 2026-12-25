"""Force-limited static equilibrium of each PLA jaw against a fixed centred vial.

The compliance matrices are generated from each released STEP. Solve the
unilateral normal problem first with the slide spring. If it exceeds the
measured model limit, find the effective travel at which the limit holds.
This is a static sensitivity study, independent of the dynamic controller.
"""

import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import brentq, nnls

K = 18.0  # N/mm for one simulated slide
LIMIT = 6.0  # N per slide


def system(doc, modulus, z):
    index, height, intercept, slope, _ = np.array(doc["sections"]).T
    depth = 3.70 - height - z
    red = np.interp(
        depth,
        [0, 0.65, 0.95, 4.4, 5.2, 11.6, 12.1, 12.75, 13.1],
        [4.5, 4.86, 4.872, 5.01, 5.78, 6.05, 6.05, 5.93, 5.56],
        left=0.0,
        right=0.0,
    )
    body = np.interp(depth, [12.5, 13.15], [5.55, 5.90], left=0.0)
    rad = np.maximum(red, body)
    scale = np.hypot(1.0, slope)
    a = 1.0 / np.sqrt(2.0) / scale
    solid = np.asarray(doc["compliance_mm_N"]) * 2000.0 / modulus
    elastic = solid + np.outer(a, a) / K
    l = cholesky(elastic, lower=True)
    direction = solve_triangular(l, a, lower=True)

    def solve(entry, target, errors):
        gap = (intercept + np.asarray(errors)[index.astype(int)] - rad) / scale
        travel = (entry - target) / 2
        y = solve_triangular(l, gap, lower=True)

        def reaction(u):
            return nnls(l.T, u * direction - y)[0]

        f = reaction(travel)
        limited = f @ a > LIMIT
        if limited:
            root = brentq(lambda u: reaction(u) @ a - LIMIT, 0.0, travel, xtol=1e-12)
            f = reaction(root)
            assert abs(f @ a - LIMIT) < 1.0e-8
        else:
            root = travel
        actual = root - (f @ a) / K
        residual = solid @ f + gap - actual * a
        assert np.min(residual) > -1.0e-8 and np.max(abs(residual * f)) < 1.0e-8
        assert abs(min(LIMIT, (travel - actual) * K) - f @ a) < 1.0e-8
        force = f.sum()
        return dict(
            limited=int(limited),
            half_open_mm=entry / 2 - actual,
            normal_N=force,
            slide_N=f @ a,
            center_mm=f @ depth / force,
            cap_N=f[depth <= 13.10].sum(),
            body_N=f[depth >= 13.15].sum(),
            low_N=f[(index < 4) & (index % 2 == 1)].sum(),
            upper_solid_N=f[index >= 4].sum(),
            axial_N=f @ ((0.20 - slope) / scale),
        )

    return solve


def run(folder, output, spec):
    rows = []
    for refine, step in ((1.0, 0.5), (1.4, 0.35)):
        tag = f"strip_{refine}_{step}"
        with (folder / (tag + ".csv")).open(encoding="utf8") as h:
            baseline = {
                (int(r["jaw"]), int(r["E_MPa"]), float(r["z_mm"])): r
                for r in csv.DictReader(h)
                if float(r["radial_mm"]) == 0.0
            }
        for j in (1, 2):
            doc = json.loads((folder / f"{tag}_J{j}.json").read_bytes())
            assert doc["j"] == j
            for e, z in product((1500, 2000, 2500, 3000), (0.0, 1.1, 2.2)):
                solve = system(doc, e, z)
                for target in (spec["close_mm"], 0.07, 0.0):
                    r = solve(spec["entry_mm"], target, [0.0] * 4)
                    if target == spec["close_mm"]:
                        ref = baseline[j, e, z]
                        for k, q in (
                            ("axial_N", "vertical"),
                            ("slide_N", "servo"),
                            ("normal_N", "normal"),
                            ("center_mm", "center"),
                            ("low_N", "low"),
                        ):
                            assert abs(float(ref[q + "_min"]) - r[k]) < 1.0e-8
                    rows.append(
                        dict(
                            refine=refine, jaw=j, E_MPa=e, z_mm=z, target_mm=target, **r
                        )
                    )
    with output.open("w", newline="", encoding="utf8") as h:
        w = csv.DictWriter(h, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    assert len(rows) == 144
    for z in (0.0, 1.1, 2.2):
        for target in (spec["close_mm"], 0.07, 0.0):
            q = [
                r
                for r in rows
                if r["refine"] == 1.4 and r["z_mm"] == z and r["target_mm"] == target
            ]
            span = [
                sum(r["half_open_mm"] for r in q if r["E_MPa"] == e)
                for e in (1500, 2000, 2500, 3000)
            ]
            print(
                z,
                target,
                "slide mm",
                np.round(span, 4),
                "at limit",
                sum(r["limited"] for r in q),
                "on shaft",
                sum(r["body_N"] > 0 for r in q),
                "of",
                len(q),
            )


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    run(
        base / "work/fea",
        base / "work/static_stop.csv",
        json.loads((base / "design.json").read_bytes()),
    )
