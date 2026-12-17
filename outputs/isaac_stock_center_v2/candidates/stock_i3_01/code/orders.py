"""I3 development orders. Bind the directed list to the checked-in MuJoCo reference."""

import csv
import json
from pathlib import Path

import station


def addr(label):
    return label[0] + "/" + label[1:]


def key(order):
    return "_".join(order).replace("/", "")


def reference():
    with (station.HERE / "reference/transfers.csv").open() as fp:
        ref = {(addr(row["source"]), addr(row["destination"])): row for row in csv.DictReader(fp)}
    expected = {(a, ("B" if a[0] == "A" else "A") + a[1:]) for a in station.INTERIOR}
    matching = {pair for pair in ref if pair[0][2:] == pair[1][2:]}
    if len(ref) != 140 or expected != matching or {p[::-1] for p in ref} != set(ref):
        raise ValueError("Expected 128 matching transfers and six reversible mixed pairs")
    for pair in ref:
        validate(*pair)
    return ref


def validate(src, dst):
    station.order(src, dst)
    if src[0] == dst[0]:
        raise ValueError("I3 tests cross-rack orders only")


def load(path):
    with Path(path).open() as fp:
        pairs = [(row["source"], row["destination"]) for row in csv.DictReader(fp)]
    if not pairs or len(set(pairs)) != len(pairs):
        raise ValueError("A batch must contain distinct directed transfers")
    for pair in pairs:
        validate(*pair)
    return pairs


def save(path, pairs):
    with path.open("x", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["source", "destination"])
        writer.writerows(pairs)
    if load(path) != pairs:
        raise ValueError(path)


def shards():
    """Keep a physical path and its reverse on separate workers with equal direction counts."""
    pairs = reference()
    forward = [(a, b) for a, b in pairs if a.startswith("A/")]
    mixed = [(a, b) for a, b in forward if a[2:] != b[2:]]
    matching = [(a, b) for a, b in forward if a[2:] == b[2:]]
    # Use the same long corner route as the four-station pilot for both templates.
    mixed.sort(key=lambda p: p != ("A/B2", "B/J9"))
    first = [pair if i % 2 == 0 else pair[::-1] for i, pair in enumerate(mixed + matching)]
    second = [pair[::-1] for pair in first]
    if len(first) != 70 or len(second) != 70 or set(first + second) != set(pairs):
        raise ValueError("The two workers must cover the registered development set exactly once")
    return first, second


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    pairs = list(reference())
    save(args.output / "development.csv", pairs)
    save(args.output / "interior.csv", [p for p in pairs if p[0][2:] == p[1][2:]])
    save(args.output / "mixed.csv", [p for p in pairs if p[0][2:] != p[1][2:]])
    for i, shard in enumerate(shards()):
        save(args.output / f"worker{i}.csv", shard)
    print(
        json.dumps(
            {
                "orders": len(pairs),
                "addresses": len(station.INTERIOR),
                "mixed": [key(p) for p in pairs if p[0][2:] != p[1][2:]],
            },
            indent=2,
        )
    )
