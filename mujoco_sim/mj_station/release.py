"""Two M2 checkerboard gravity-release controls. No robot or grasp credit."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import time

import mujoco as mj
import numpy as np

from .run import save
from .station import Station, seat, seat_reasons


def wave(model, parity, substeps):
    s = Station(model, sleep=False)
    m, d = s.model, s.data
    m.opt.timestep /= substeps
    s.hz *= substeps
    grid = np.arange(200)
    active = np.flatnonzero((grid//10 + grid%10) % 2 == parity)
    # All 200 remain free. Start the active wave 2 mm above the mouth.
    d.qpos[s.zero:].reshape(-1, 7)[active, 2] = s.centers[active, 2]+.002
    boxes = np.array([m.body("Box_"+a[0]).id for a in s.slots])
    floors = np.array([m.geom("Box_"+a[0]+"_SlotFloor").id for a in s.slots])
    depth = np.array([s.info["depths"][a[0]] for a in s.slots])
    origin = np.einsum("ij,ijk->ik", s.centers-d.xpos[boxes], d.xmat[boxes].reshape(-1,3,3))
    low = np.full((200, 6), np.inf)
    high = -low
    supported = np.ones(200, bool)
    margins = np.full(200, np.inf)
    min_gap = np.full(200, np.inf)
    max_gap = -min_gap
    worst = np.zeros(200)
    for k in range(round(.85*s.hz)):
        mj.mj_step(m, d)
        if d.warning.number.any():
            raise RuntimeError(f"Solver warning in wave {parity} at {d.time}")
        c = d.contact
        a, b = c.geom.T
        floor_load = np.zeros(200, bool)
        for u, v in ((a,b),(b,a)):
            tube = m.geom_bodyid[u]-s.target
            mask = tube >= 0
            np.minimum.at(worst, tube[mask], c.dist[mask])
            if k >= s.hz//4-1:
                z = np.flatnonzero(mask)
                z = z[(v[z] == floors[tube[z]]) & (c.efc_address[z] >= 0)]
                floor_load[tube[z[d.efc_force[c.efc_address[z]] > 0]]] = True
        if k < s.hz//4-1:
            continue
        rot = d.xmat[boxes].reshape(-1, 3, 3)
        rel = np.einsum("ij,ijk->ik", d.xpos[s.tubes]-d.xpos[boxes], rot) - origin
        axis = np.einsum("ij,ijk->ik", d.xmat[s.tubes, 2::3], rot)
        margin, gap = seat(rel, axis, s.info["radius"], depth, s.half)
        both = np.column_stack((rel, rel + s.info["height"]*axis))
        supported &= floor_load
        low, high = np.minimum(low, both), np.maximum(high, both)
        margins = np.minimum(margins, margin)
        min_gap, max_gap = np.minimum(min_gap, gap), np.maximum(max_gap, gap)
    spans = np.linalg.norm((high-low).reshape(-1,2,3),axis=-1).max(axis=1)
    rows = []
    for i in active:
        gap = min_gap[i] if min_gap[i]<0 else max_gap[i]
        reasons = seat_reasons(margins[i], gap, supported[i], spans[i], worst[i])
        rows.append(dict(address=s.slots[i], wave=parity, passed=not reasons,
                         reasons="|".join(reasons), floor_loaded=supported[i], margin_um=margins[i]*1e6,
                         gap_um=gap*1e6, span_um=spans[i]*1e6, worst_um=worst[i]*1e6))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    parser.add_argument("--substeps", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=2) as pool:
        data = sum(pool.map(wave, [args.model]*2, [0,1], [args.substeps]*2), [])
    with (args.out / "release.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    save(args.out/"summary.json", dict(model=args.model, substeps=args.substeps, count=len(data),
         passed=sum(r["passed"] for r in data), floor_loaded=sum(r["floor_loaded"] for r in data),
         failures=Counter(r["reasons"] for r in data if not r["passed"]),
         seconds=time.monotonic()-start))
