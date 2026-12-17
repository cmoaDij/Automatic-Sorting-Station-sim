"""Run one relocated stock-gripper order from a fixed survey pose."""
import argparse
from pathlib import Path

from vial_stock_center_v1.__main__ import execute
from vial_stock_center_v1.station import central_order
from vial_task.transfer import STAGES
from .station import Center, Transfer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tips", choices=["stock"], required=True)
    p.add_argument("--source", default="A/F5")
    p.add_argument("--destination", default="B/F6")
    p.add_argument("--until", choices=STAGES, default="place")
    p.add_argument("--record", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    src,dst = central_order(args.source,args.destination)
    result = execute(Transfer(Center()),src,dst,args.out,args.until,args.record)
    raise SystemExit(int(not result["success"]))


if __name__ == "__main__":
    main()
