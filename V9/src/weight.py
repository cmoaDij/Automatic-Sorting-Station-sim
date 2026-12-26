"""Independent full-rack replay, with the mass and inertia of every vial scaled together."""

import argparse
import csv
from math import isclose

import pickup
from pickup import ADDRESSES, ROOT, mj, np

SCALES = (1, 2, 4)
MU = 0.2
OUTPUT = ROOT / "work/weight.csv"


def replay(slots):
    pickup.init()
    s = pickup.env
    m = s.model
    # Both racks are also free bodies, so select just the 200 named vials.
    ids = np.array([m.body(f"vial_{i}").id for i in range(200)])
    mass, inertia = m.body_mass[ids], m.body_inertia[ids]
    assert len(set(ids)) == 200 and np.allclose(mass, 0.0035)
    m.geom_friction[s.contacts.pad > 0, 0] = MU
    for scale in SCALES:
        m.body_mass[ids], m.body_inertia[ids] = mass * scale, inertia * scale
        mj.mj_setConst(m, s.data)
        assert np.allclose(m.body_subtreemass[ids], mass * scale)
        for address in slots:
            r = pickup.run(address)
            if r["success"]:
                contacts = s.data.contact
                mask = (s.contacts.pad[contacts.geom] > 0).any(axis=1)
                assert set(contacts.friction[mask, 0]) == {MU}
            yield {
                "source": address,
                "scale": scale,
                "mass_g": 1000 * m.body_mass[s.target],
                "mu": MU,
                "success": int(r["success"]),
                "failure": r["failure"].split(":")[0],
                "warnings": r["warning_count"],
                "lift_mm": r["lift_mm"],
                "max_grip_drift_mm": r["max_drift_mm"],
            }


def verify():
    def rows(path):
        with path.open(encoding="utf8", newline="") as f:
            entries = list(csv.DictReader(f))
        by_case = {(int(r["scale"]), r["source"]): r for r in entries}
        assert len(entries) == len(by_case) == 600
        return by_case

    baseline, reproduced = rows(ROOT / "results/weight.csv"), rows(OUTPUT)
    for k in SCALES:
        for source in ADDRESSES:
            x, y = baseline[k, source], reproduced[k, source]
            assert x.keys() == y.keys()
            for field in x:
                if (
                    field in ("mass_g", "mu", "lift_mm", "max_grip_drift_mm")
                    and x[field]
                ):
                    assert isclose(
                        float(x[field]), float(y[field]), rel_tol=0, abs_tol=1e-8
                    ), (k, source, field)
                else:
                    assert x[field] == y[field], (k, source, field)
    print("All 600 weight cases matched the published results.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--all", action="store_true", help="Recompute all 600 cases into work."
    )
    group.add_argument(
        "--verify", action="store_true", help="Compare an existing run with results."
    )
    opt = p.parse_args()
    if opt.verify:
        verify()
    elif opt.all:
        OUTPUT.parent.mkdir(exist_ok=True)
        with OUTPUT.open("w", encoding="utf8", newline="") as f:
            success = 0
            for i, row in enumerate(replay(ADDRESSES), 1):
                if i == 1:
                    writer = csv.DictWriter(f, row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                success += row["success"]
                if i % 20 == 0:
                    f.flush()
                    print(i, "of 600 cases,", success, "held", flush=True)
    else:
        for row in replay(["AA1"]):
            print(row)
