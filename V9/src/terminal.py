"""Record every actual terminal support check in the BK2 to AA10 comparison."""

import argparse
import csv
from unittest.mock import patch
from pathlib import Path

from routes import OrderCell, Order, ROOT

# isort: split
from vial_task.checks import Checks
from m2_contact_motion import in_seating_band, supported


def run(mode):
    case = Order(OrderCell(), mode)
    s = case.s
    rows = []
    current = Checks.target

    def collect(checks):
        status = current(checks)
        if case.phase == "dwell":
            depth = 1000 * checks.depth
            rows.append(
                dict(
                    mode=mode,
                    source=s.src,
                    destination=s.dst,
                    sample=len(rows) + 1,
                    x_mm=status["tube_base_in_slot_mm"][0],
                    y_mm=status["tube_base_in_slot_mm"][1],
                    z_above_floor_mm=status["tube_base_in_slot_mm"][2] + depth,
                    axis_z=status["tube_axis_in_slot"][2],
                    floor_force_N=status["floor_normal_N"],
                    gap_um=status["gap_um"],
                    wall_margin_mm=status["immersed_wall_clearance_mm"],
                    geometry=int(in_seating_band(status, depth)),
                    support=int(supported(status, depth)),
                )
            )
        return status

    with patch.object(Checks, "target", collect):
        result = case.run("BK2", "AA10")
    for row in rows:
        row.update(
            phase=result["phase"],
            reason=result.get("failure", "").split(":")[0],
            order=case.flags["order"],
            warnings=sum(result["warnings"]),
            steps=result["steps"],
            above_xy_mm=case.xy_mm,
            peak_press_N=float(case.peak),
        )
    assert rows and case.flags["press"] == 1
    print(mode, len(rows), rows[-1])
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["regular", "staged"], required=True)
    p.add_argument("--verify", action="store_true")
    opt = p.parse_args()
    path = Path(ROOT) / "work" / f"support-{opt.mode}.csv"
    if opt.verify:
        with (ROOT / "results/terminal.csv").open(encoding="utf8") as f:
            expected = [r for r in csv.DictReader(f) if r["mode"] == opt.mode]
        with path.open(encoding="utf8") as f:
            assert expected and list(csv.DictReader(f)) == expected
        print(opt.mode, len(expected), "terminal samples match")
    else:
        rows = run(opt.mode)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
