"""Nested distinct-order timing controls, disjoint from the I3 target set."""

import argparse
import random
from pathlib import Path

from orders import reference, save


def controls():
    rows = "BCDEFGHJ"
    first = ("A/F5", "B/F6")
    options = []
    excluded = reference()
    for i, row in enumerate(rows):
        for col in range(2, 10):
            for di, dj in ((0, 1), (0, -1), (-1, 0), (1, 0)):
                if 0 <= i + di < 8 and 2 <= col + dj <= 9:
                    order = (f"A/{row}{col}", f"B/{rows[i + di]}{col + dj}")
                    if order not in excluded and order != first:
                        options.append(order)
    random.Random(0).shuffle(options)
    return [case for pair in (first, *options) for case in (pair, pair[::-1])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("counts", type=int, nargs="+")
    args = parser.parse_args()
    cases = controls()
    for count in args.counts:
        if not 1 <= count <= len(cases):
            parser.error(f"Use at most {len(cases)} distinct controls")
        save(args.folder / f"rate{count}.csv", cases[:count])
