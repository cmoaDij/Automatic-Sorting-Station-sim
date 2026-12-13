"""Independently replay the commanded joint segments with the unmodified station collisions."""

import itertools
import json

import numpy as np
from m2_layout import ROOT, SLOTS, positions


def verify_return(model, collision, plan):
    """Replay a measured insertion and the unloaded withdrawal with full stock."""
    from motion import MotionError, PredictedContact

    returning = np.array(plan["return_path"])
    withdrawal = np.array(plan["withdrawal"])
    if not (
        np.allclose(returning[0], plan["lift_joints"])
        and np.allclose(returning[-1], withdrawal[0])
        and np.allclose(withdrawal[-1], plan["pregrasp_joints"])
    ):
        raise ValueError(
            "Insertion, release and withdrawal do not share their endpoints"
        )
    held = np.asarray(
        plan.get("measured_held_at_commanded_flange", plan["measured_held_in_flange"])
    )
    closed = model.opening(plan["closed_gap_m"])
    opened = model.opening(plan["entry_gap_m"])
    segments = []
    start = 0
    for view in plan.get("observation_moves", []):
        stop = view["stop"]
        if not start < stop < len(returning):
            raise ValueError("A reobservation stop is outside the ordered return path")
        segments.append(
            (
                returning[start : stop + 1],
                closed,
                np.asarray(view["held_at_commanded_flange"]),
            )
        )
        start = stop
    segments.extend(((returning[start:], closed, held), (withdrawal, opened, None)))
    count = 0
    for path, width, payload in segments:
        for a, b in itertools.pairwise(path):
            if np.max(abs(b - a)) > 0.35:
                raise MotionError("Discontinuous insertion or withdrawal")
            for q in np.linspace(a, b, 5):
                if (
                    np.linalg.cond(
                        np.vstack(model.point_jacobians(q, model.flange(q)[:3, 3]))
                    )
                    > 30
                ):
                    raise MotionError("Ill-conditioned insertion or withdrawal")
                try:
                    collision.require_clear(q, width, holding=payload)
                except PredictedContact as error:
                    frame = model.flange(q)
                    point = frame if payload is None else frame @ payload
                    phase = "withdrawal" if payload is None else "held return"
                    error.add_note(
                        f"{phase} check {count}, position in m {point[:3, 3].tolist()}, joints {q.tolist()}"
                    )
                    raise
                count += 1
    for width in np.linspace(closed, opened, 9):
        collision.require_clear(returning[-1], width, holding=held)
        count += 1
    return count


def replay(model, collision, cell, plan):
    from motion import MotionError

    if model.padded_jaw:
        model.padded_jaw.check_route(plan)
    descent = np.array(plan["descent"])
    lift = np.array(plan["lift"])
    if not np.allclose(descent[-1], lift[0]):
        raise ValueError("Lift does not begin at the end of the approach")
    start = model.flange(lift[0])
    tube = np.eye(4)
    tube[:3, 3] = cell - [0, 0, collision.seated_depth_m]
    held = np.linalg.inv(start) @ tube
    entry = model.opening(plan["entry_gap_m"])
    closed = model.opening(plan["closed_gap_m"])
    phase = "approach"
    checked = 0
    widths = (
        np.array([model.opening(g) for g in plan["descent_widths_m"]])
        if "descent_widths_m" in plan
        else None
    )
    try:
        for path, gap, payload in ((descent, entry, None), (lift, closed, held)):
            if payload is not None:
                phase = "closure"
                for g in np.linspace(
                    entry if widths is None else closed,
                    closed,
                    1 + int(np.ceil(abs(entry - closed) / 0.00025))
                    if widths is None
                    else 1,
                ):
                    collision.require_clear(lift[0], g, fingers_touch=True)
                    checked += 1
                bodies = model.bodies(lift[0], closed)
                contacting = {
                    s.owner
                    for s in collision.moving
                    if s.owner in model.fingers
                    and (not model.padded_jaw or "/InnerPad_" in s.name)
                    and any(
                        collision.intersects(
                            collision.placed(s, bodies[s.owner]),
                            collision.placed(t, tube),
                            collision.fit_request,
                        )
                        for t in collision.payload
                    )
                }
                if contacting != model.fingers:
                    raise MotionError("Missing opposed target contact")
                phase = "lift"
            collision.require_clear(path[0], gap, holding=payload)
            for k, (a, b) in enumerate(itertools.pairwise(path)):
                for fraction in (0.25, 0.5, 0.75, 1):
                    q = a + fraction * (b - a)
                    if payload is None and widths is not None:
                        gap = widths[k] + fraction * (widths[k + 1] - widths[k])
                        collision.require_clear(q, gap, fingers_touch=gap < entry)
                    else:
                        collision.require_clear(q, gap, holding=payload)
                    checked += 1
        if "return_path" in plan:
            phase = "insertion and withdrawal"
            checked += verify_return(model, collision, plan)
        delta = ((model.flange(lift[-1]) @ held)[:3, 3] - tube[:3, 3]) * 1000
        return {
            "passed": True,
            "configuration_checks": checked,
            "payload_displacement_mm": delta.tolist(),
        }
    except MotionError as exc:
        return {
            "passed": False,
            "configuration_checks": checked,
            "phase": phase,
            "reason": str(exc),
        }


def run(scene, plans, output, shard, shards):
    from m2_pick import dense_scene
    from motion import Piper
    from pxr import Usd

    stage = Usd.Stage.Open(str(scene.resolve()))
    model = Piper(stage)
    cells = positions(stage)
    collision, _, dense = dense_scene(
        stage, model, cells, "/World/Tubes/Rack_A_R01_C01"
    )
    lookup = {(r["rack"], r["slot"]): r for r in json.loads(plans.read_text())}
    out = []
    for i, (rack, _, _, slot) in enumerate(SLOTS):
        if i % shards != shard:
            continue
        dense(i)
        collision.target_box = ROOT + "/Box_" + rack
        plan = lookup[rack, slot]
        result = (
            replay(model, collision, cells[i], plan)
            if plan["pick_lift_path"]
            else {"passed": False, "phase": "no plan"}
        )
        out.append(dict(rack=rack, slot=slot, **result))
    with output.open("x") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("scene", "plans", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    run(a.scene, a.plans, a.output, a.shard, a.shards)
