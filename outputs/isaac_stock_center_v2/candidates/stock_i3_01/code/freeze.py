"""Freeze executable code, shared assets and both ordered I3 partitions before a full test."""

import argparse
import json
import shutil
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from bundle import ROOT, inputs
from orders import key, load, shards

HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs/isaac_stock_center_v2"


def freeze(name):
    candidate = OUT / "candidates" / name
    candidate.mkdir(parents=True)
    snapshot = candidate / "code"
    snapshot.mkdir()
    for path in HERE.iterdir():
        if path.suffix in {".py", ".sh"}:
            shutil.copy2(path, snapshot / path.name)
    shared = {p for p in inputs() if not (ROOT / p).is_relative_to(HERE)}
    shared.update(p.relative_to(ROOT) for p in snapshot.iterdir())
    workers = []
    for i, expected in enumerate(shards()):
        orders = OUT / "orders" / f"worker{i}.csv"
        if load(orders) != expected:
            raise ValueError(f"Incorrect ordering in {orders}")
        scene = OUT / "scenes" / (key(expected[0]) + ".usda")
        paths = [p.relative_to(ROOT) for p in [orders, scene, scene.with_suffix(".usdc")]]
        shared.update(paths)
        workers.append({"orders": str(paths[0]), "scene": str(paths[1]), "count": len(expected)})
    manifest = candidate / "manifest.sha256"
    with manifest.open("x") as fp:
        for path in sorted(shared):
            fp.write(f"{sha256((ROOT / path).read_bytes()).hexdigest()}  {path}\n")
    meta = {
        "name": name,
        "created": datetime.now(UTC).isoformat(),
        "sha256": sha256(manifest.read_bytes()).hexdigest(),
        "controller": "Privileged IK and centered contact control",
        "seed": 0,
        "start": "survey",
        "until": "place",
        "workers": workers,
    }
    text = json.dumps(meta, indent=2) + "\n"
    (candidate / "candidate.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    freeze(p.parse_args().name)
