"""Compare every solved row, ignoring only permutations of simultaneous contact points."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import orjson
from m2_retention import MIN_FINGER_NORMAL_N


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
    sums = []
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
                # The same contact tuple multiset may arrive in a different
                # order. Require an exact reconstruction of both reductions,
                # the same compensated sum and the same strict grip decision.
                if r["pad_N"] != t["pad_N"]:
                    for i, (a_pad, b_pad) in enumerate(zip(r["pad_N"], t["pad_N"], strict=True)):
                        if a_pad == b_pad:
                            continue
                        points = [
                            [
                                abs(f)
                                for c in contacts
                                if c["filter"] == i
                                for f, pad in zip(c["force_N"], c["on_pad"], strict=True)
                                if pad
                            ]
                            for contacts in (ca, cb)
                        ]
                        observed = [np.array(p, dtype=np.float32).sum(dtype=np.float64) for p in points]
                        if (
                            observed != [a_pad, b_pad]
                            or math.fsum(points[0]) != math.fsum(points[1])
                            or (a_pad < MIN_FINGER_NORMAL_N) != (b_pad < MIN_FINGER_NORMAL_N)
                        ):
                            raise ValueError(f"Different grip at {r['step']}")
                        sums.append(
                            {
                                "step": r["step"],
                                "lane": r["lane"],
                                "pad": i,
                                "left_N": a_pad,
                                "right_N": b_pad,
                                "delta_N": abs(a_pad - b_pad),
                            }
                        )
                    del r["pad_N"], t["pad_N"]
                u, v = r.pop("min_neighbor_gap_um"), t.pop("min_neighbor_gap_um")
                if (u < 0) != (v < 0):
                    raise ValueError(f"Different crossing decision at {r['step']}")
                max_gap_delta = max(max_gap_delta, abs(u - v))
                if r != t:
                    raise ValueError((r["step"], {k for k in r if r[k] != t[k]}))
    if ordered + reordered == 0:
        raise ValueError("Empty comparison")
    return {
        "left": left.name,
        "right": right.name,
        "motion_rows": ordered + reordered,
        "contact_reorders": reordered,
        "pad_reduction_order": sums,
        "identical_inventory_rows": exact,
        "max_neighbor_gap_delta_um": max_gap_delta,
        "sign_changes": 0,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.left, args.right), indent=2))
