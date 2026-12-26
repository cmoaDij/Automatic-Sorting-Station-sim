"""Compare the four remeshed cases and pressure calculations with release data."""

import argparse
import csv
import json
from math import isclose

from common import ROOT


def fields(ref, got, path):
    if isinstance(ref, dict):
        assert ref.keys() == got.keys(), (path, ref.keys() ^ got.keys())
        for key, value in ref.items():
            yield from fields(value, got[key], f"{path}/{key}")
    elif isinstance(ref, list):
        for i, (a, b) in enumerate(zip(ref, got, strict=True)):
            yield from fields(a, b, f"{path}/{i}")
    elif isinstance(ref, float):
        assert isclose(ref, got, rel_tol=1.0e-7, abs_tol=1.0e-8), (path, ref, got)
        yield abs(ref - got)
    else:
        assert ref == got, (path, ref, got)


def read(path):
    if path.suffix == ".json":
        return json.loads(path.read_bytes())
    with path.open(encoding="utf8") as f:
        return [
            {k: float(v) if v else None for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reference",
        choices=("windows", "linux"),
        default="windows",
        help="Gmsh builds differ on the coarse mesh. The fine mesh uses one shared reference.",
    )
    reference = parser.parse_args().reference
    results = ROOT / "results"
    files = sorted((results / "fea").glob("fea_J*.json")) + sorted(
        (results / "fea").glob("strip_*.csv")
    )
    assert len(files) == 6
    for path in files + [results / "static_stop.csv", results / "upper.csv"]:
        local = (
            ROOT
            / "work"
            / ("" if path.name == "static_stop.csv" else "fea")
            / path.name
        )
        if reference == "linux" and "1.4" not in path.name:
            path = results / "fea_linux" / path.name
        diff = list(fields(read(path), read(local), path.name))
        print(path.name, len(diff), "compared, max absolute difference", max(diff))


if __name__ == "__main__":
    main()
