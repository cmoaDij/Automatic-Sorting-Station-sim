"""Split adjacent-slot controls without repeating any directed order within a wave."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

OUT = Path("outputs/isaac_stock_center_v2")
HERE = OUT / "intake/placement_v2"


def orders(path):
    with path.open() as fp:
        return [(r["source"], r["destination"]) for r in csv.DictReader(fp)]


def parts(data, width, devices):
    if width % 2 or devices * width * 2 > len(data):
        raise ValueError("Choose a balanced width within the control list")
    if devices == 1:
        # Match the full single-process wave, keeping direction pairs together.
        for block in (data[:width], data[width : 2 * width]):
            start = next(i for i, (_, d) in enumerate(block) if d == "B/F6")
            yield block[start:] + block[:start]
    else:
        # The same template vacancy must head each group. Use all four
        # inward neighbors of B/F6, then prefer the as-yet unmeasured tail.
        anchors = [r for r in data[::2] if r[1] == "B/F6"]
        rest = [r for r in reversed(data[::2]) if r[1] != "B/F6"]
        n = width // 2 - 1
        for i, anchor in enumerate(anchors):
            forward = [anchor, *rest[i * n : (i + 1) * n]]
            yield [r for pair in forward for r in (pair, pair[::-1])]


def prepare(width, devices):
    all_cases = orders(HERE / "rate448.csv")
    development = set(orders(OUT / "orders/development.csv"))
    groups = list(parts(all_cases, width, devices))
    flat = {p for group in groups for p in group}
    if len(groups) != devices * 2 or len(flat) != width * len(groups) or flat & development:
        raise ValueError("Check partitions")
    if devices == 1 and flat != set(all_cases[: 2 * width]):
        raise ValueError("Changed fixed work")
    directory = HERE / f"{devices}gpu_{width}"
    directory.mkdir()
    files = [HERE / "allocate.py", HERE / "launch.py", HERE / "rate448.csv"]
    for i, block in enumerate(groups):
        path = directory / f"rate{width}_{i}.csv"
        with path.open("x", newline="") as fp:
            writer = csv.writer(fp, lineterminator="\n")
            writer.writerow(("source", "destination"))
            writer.writerows(block)
        files.append(path)
        print(path, len(block), "orders starting with", block[0])
    with (directory / "inputs.sha256").open("x") as hashes:
        for path in files:
            print(sha256(path.read_bytes()).hexdigest(), path, sep="  ", file=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int)
    parser.add_argument("devices", type=int, choices=[1, 2])
    args = parser.parse_args()
    prepare(args.width, args.devices)
