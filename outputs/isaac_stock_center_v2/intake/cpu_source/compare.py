"""Compare every solved row, ignoring only permutations of simultaneous contact points."""

import argparse
import json
from pathlib import Path

import orjson


def canonical(groups):
    def group(c):
        fields = (c["force_N"], c["normal"], c["world"], c["separation_um"])
        if "on_pad" in c:
            fields = (*fields, c["on_pad"])
        return c["filter"], sorted(zip(*fields, strict=True))

    return sorted(map(group, groups))


def compare(left, right):
    exact = ordered = reordered = 0
    max_gap_delta = 0.0
    for name in ("ticks.jsonl", "inventory.jsonl"):
        if not (left / "data" / name).exists() and not (right / "data" / name).exists():
            continue
        with (left / "data" / name).open("rb") as a, (right / "data" / name).open("rb") as b:
            for x, y in zip(a, b, strict=True):
                r, t = orjson.loads(x), orjson.loads(y)
                if name == "inventory.jsonl":
                    if r != t:
                        raise ValueError(f"Different inventories at {r['step']}")
                    exact += 1
                    continue
                ca, cb = r.pop("contacts"), t.pop("contacts")
                if ca == cb:
                    ordered += 1
                elif canonical(ca) == canonical(cb):
                    reordered += 1
                else:
                    raise ValueError(f"Different physical contacts at {r['step']}")
                u, v = r.pop("min_neighbor_gap_um"), t.pop("min_neighbor_gap_um")
                if (u < 0) != (v < 0):
                    raise ValueError(f"Different crossing decision at {r['step']}")
                max_gap_delta = max(max_gap_delta, abs(u - v))
                if r != t:
                    raise ValueError((r["step"], {k for k in r if r[k] != t[k]}))
    if ordered + reordered == 0:
        raise ValueError("Empty comparison")
    return dict(
        left=left.name,
        right=right.name,
        motion_rows=ordered + reordered,
        contact_reorders=reordered,
        identical_inventory_rows=exact,
        max_neighbor_gap_delta_um=max_gap_delta,
        sign_changes=0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.left, args.right), indent=2))
