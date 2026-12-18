"""Streaming I3 replay audit of completed transfers, without running Kit or altering data."""

import argparse
import json
from pathlib import Path

import numpy as np
import orjson
import station
from m2_contact_motion import supported, terminal_result
from m2_retention import MIN_FINGER_NORMAL_N
from m2_slot_faces import box_local_bounds
from orders import load
from recorded_config import COUNT, EMPTY
from pxr import Usd, UsdGeom

PHASES = [
    "survey",
    "approach",
    "settle",
    "descent",
    "pause",
    "clamp",
    "close",
    "lift",
    "hold",
    "rise",
    "travel",
    "brake",
    "entry",
    "align",
    "insert",
    "fine",
    "seat",
    "support",
    "opening",
    "withdraw",
    "settle_out",
    "dwell",
]
LOADED = set(PHASES[7:18])
DESTINATION = set(PHASES[10:])
AFTER_RELEASE = set(PHASES[19:])


def records(path):
    with path.open("rb") as f:
        for line in f:
            yield orjson.loads(line)


def expect(condition, diagnostic):
    if not condition:
        raise ValueError(diagnostic)


def initial(data, runtime, orders, stage, model):
    n = len(orders)
    expect(runtime["active_bodies"] == (COUNT + 4) * n, "Wrong number of monitored actors")
    expect(len(np.unique(runtime["arm_indices"])) == 2 * n, "Articulation alias")
    expect(
        runtime["gpu_dynamics"]
        and runtime["solver"] == "PGS"
        and runtime["broadphase"] == "GPU"
        and runtime["physics_hz"] == 480
        and runtime["partitions"] == 32
        and runtime["min_position_iterations"] == 192,
        "Physics profile",
    )
    masses = np.array(runtime["masses"])[:, :COUNT, 0]
    np.testing.assert_allclose(masses, model["mass"], rtol=np.finfo(np.float32).eps, atol=0)
    cache = UsdGeom.XformCache()
    slots = {
        a: list(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p)).ExtractTranslation())
        for a, p, _ in station.addresses()
    }
    target_paths, positions = [], []
    for i, (inv, (src, dst)) in enumerate(zip(runtime["inventory"], orders, strict=True)):
        names, paths = inv["labels"], inv["paths"]
        expect(
            (inv["src"], inv["dst"]) == (src, dst)
            and names[0] == src
            and set(names) == slots.keys() - EMPTY and dst in EMPTY
            and len(set(paths)) == len(names) == COUNT,
            f"Inventory mismatch in lane {i}",
        )
        expect(
            runtime["robot_filters"][i][0] == paths[0]
            and set(runtime["target_filters"][i][4:COUNT+3]) == set(paths[1:]),
            f"Filter mismatch in lane {i}",
        )
        target_paths.append(runtime["prefixes"][i] + paths[0].removeprefix("/World"))
        positions.append([slots[name][:2] for name in names])
    half = model["geometry"]["rack"]["clear_width_m"] / 2
    startup_gap = np.full(n, np.inf)
    support = np.full(n, COUNT)
    offset_mm = np.zeros(n)
    for i, row in enumerate(records(data / "startup.jsonl"), 1):
        expect(row["step"] == i, f"Missing startup step {i}")
        gap = np.array(row["foot_um"])
        expect(gap.shape == (n, COUNT) and (gap >= 0).all(), f"Invalid startup gap at {i}")
        np.minimum(startup_gap, gap.min(axis=1), out=startup_gap)
        offsets = np.asarray(row["vials"])[..., :2] - positions
        expect((np.abs(offsets) < half).all(), f"Wrong live slot at startup step {i}")
        np.maximum(offset_mm, 1000 * np.linalg.norm(offsets, axis=2).max(axis=1), out=offset_mm)
        if i > 1:
            counts = (np.array(row["floor_N"]) > 0).sum(axis=1)
            np.minimum(support, counts, out=support)
    expect(i == runtime["settled"]["step"] == 50 and (counts == COUNT).all(), "Incomplete settled stock")
    return target_paths, slots, startup_gap, support, offset_mm


def measured_orders(runtime, result, slots):
    """Read addresses directly from solved world XY without using order labels or actor names."""
    names = np.array(list(slots))
    centers = np.array(list(slots.values()))[:, :2]
    origin = np.array(runtime["origins"])[:, :2]
    first = np.array(runtime["settled"]["target"])[:, :2] - origin
    last = np.array([r["xyz_xyzw"][:2] for r in result["events"]["dwell"]["samples"]]) - origin

    def nearest(points):
        distances = np.linalg.norm(points[:, None] - centers, axis=2)
        return names[distances.argmin(axis=1)].tolist()

    return list(zip(nearest(first), nearest(last), strict=True)), np.linalg.norm(last - first, axis=1) * 1000


class Audit:
    def __init__(self, pair, target, hand, model, bounds):
        self.src, self.dst = pair
        self.target = target
        self.depth_mm = 1000 * model["depths"][self.dst[0]]
        self.half_mm = model["geometry"]["rack"]["clear_width_m"] * 500
        self.model, self.bounds = model, bounds
        self.stats = {
            "source": self.src,
            "destination": self.dst,
            "target_prim": target,
            "divider_ticks": 0,
            "loaded_divider_ticks": 0,
            "peak_divider_N": 0.0,
            "loaded_ticks": 0,
            "hold_ticks": 0,
            "support_ticks": 0,
            "after_release_touch_ticks": 0,
            "neighbor_max_mm": 0.0,
            "peak_tilt_deg": 0.0,
            "loaded_forces_outside_pad": 0,
        }
        self.prev = hand
        self.tip_ends = []
        self.min_pad = np.full(2, np.inf)
        self.min_inward = np.full(2, np.inf)
        self.samples = []

    def update(self, s, phase):
        step = s["step"]
        dest = phase in DESTINATION
        addr = self.dst if dest else self.src
        expect(s["phase"] == phase and s["slot"] == addr, (step, self.src, "phase or slot"))
        expect(
            s["neighbors_in_cells"]
            and not (
                s["unexpected_pairs"]
                or s["unexpected_target"]
                or s["target_nonfinger_points"]
                or s["neighbor_points"]
            ),
            (step, self.src, "contact or stock"),
        )
        t = self.stats
        for key in (
            "gap_um",
            "min_neighbor_gap_um",
            "immersed_wall_clearance_mm",
            "prism_mm",
            "nonfinger_separation_um",
            "pad_separation_um",
        ):
            v = s[key]
            if v is not None:
                if key != "pad_separation_um":
                    expect(v >= 0, (step, self.src, key, v))
                name = key if key.startswith("min_") else "min_" + key
                t[name] = min(t.get(name, v), v)
        t["divider_ticks"] += int(s["divider_points"] > 0)
        t["loaded_divider_ticks"] += int(s["divider_N"] > 0)
        t["peak_divider_N"] = max(t["peak_divider_N"], s["divider_N"])
        t["neighbor_max_mm"] = max(t["neighbor_max_mm"], s["neighbor_max_mm"])
        pad = s["pad_N"]
        base_z = s["tube_base_in_slot_mm"][2]
        if phase == "close":
            self.close = base_z
        elif phase in LOADED:
            t["loaded_ticks"] += 1
            t["peak_tilt_deg"] = max(t["peak_tilt_deg"], s["tilt_deg"])
            forces = [0.0, 0.0]
            inward = [0.0, 0.0]
            for c in s["contacts"]:
                i = c["filter"]
                if i >= 2:
                    continue
                z = [axis[2] for axis in self.prev[i][:3]]
                for f, normal, on_pad in zip(c["force_N"], c["normal"], c["on_pad"], strict=True):
                    if on_pad:
                        forces[i] += abs(f)
                        inward[i] -= f * (z[0] * normal[0] + z[1] * normal[1] + z[2] * normal[2])
                    elif f:
                        t["loaded_forces_outside_pad"] += 1
            expect(
                min(forces) >= MIN_FINGER_NORMAL_N and min(pad) >= MIN_FINGER_NORMAL_N,
                (step, self.src, "opposed grip", forces, pad),
            )
            self.min_pad = np.minimum(self.min_pad, forces)
            self.min_inward = np.minimum(self.min_inward, inward)
            self.tip_ends.append(s["ends_in_jaw_mm"])
            if phase == "hold":
                if not t["hold_ticks"]:
                    self.ref = s["ends_in_jaw_mm"]
                expect(base_z > 0 and not any(s["foot_N"]), (step, self.src, "loaded floor in hold"))
                t["hold_ticks"] += 1
                t["lift_mm"] = base_z - self.close
            elif phase == "support":
                t["support_ticks"] += int(s["floor_normal_N"] > 0)
                self.preopen = s
        elif phase == "opening":
            expect(
                s["floor_normal_N"] > 0 or min(pad) >= MIN_FINGER_NORMAL_N,
                (step, self.src, "unsupported release"),
            )
        elif phase in AFTER_RELEASE:
            t["after_release_touch_ticks"] += int(s["finger_points"] > 0)
            expect(not s["finger_points"] and supported(s, self.depth_mm), (step, self.src, "release"))
            if phase == "dwell" and step % 16 == self.last_step % 16:
                self.samples.append(s)
        self.prev = s["fingers"]

    def finish(self, inventory):
        t = self.stats
        expect(t["hold_ticks"] == 240 and supported(self.preopen, self.depth_mm), f"{self.src} grasp/support")
        t["preopen_N"] = self.preopen["floor_normal_N"]
        t["min_pad_N"] = self.min_pad.min()
        t["min_inward_N"] = self.min_inward.min()
        drift = np.linalg.norm(np.asarray(self.tip_ends) - self.ref, axis=-1).max()
        expect(drift <= self.model["jaw"]["pad_thickness_mm"], f"{self.src} slip")
        t["max_grip_drift_mm"] = drift
        res = terminal_result(
            self.samples, self.model["height"] * 1000, self.model["radius"], self.bounds, self.depth_mm
        )
        expect(
            res["passed"] and len(inventory) == 20 and inventory[-1]["step"] == self.last_step,
            f"{self.src} terminal",
        )
        for tick, inv in zip(self.samples, inventory, strict=True):
            expect(
                tick["step"] == inv["step"] and inv["source_empty"] and inv["target_prim"] == self.target,
                (self.src, inv["step"], "terminal identity"),
            )
            delta = np.array(inv["slot_delta_mm"])
            expect(
                delta.shape == (COUNT, 3)
                and (np.abs(delta[:, :2]) < self.half_mm).all()
                and (delta[:, 2] < 0).all(),
                f"{self.src} terminal cells",
            )
        loads = np.array([inv["load_N"] for inv in inventory])
        expect(loads.shape == (20, COUNT) and (loads > 0).all(), f"{self.src} actual floor loads")
        t.update(
            final_supported=COUNT,
            terminal_samples=20,
            source_empty=True,
            terminal_min_N=loads.min(),
            terminal_motion_mm=res["motion_mm"],
            destination_xy_error_mm=np.linalg.norm(self.samples[-1]["tube_base_in_slot_mm"][:2]),
        )
        return t


def verify(folder):
    data = folder / "data"
    runtime = orjson.loads((data / "runtime.json").read_bytes())
    result = orjson.loads((data / "result.json").read_bytes())
    orders = load(data / "orders.csv")
    n = len(orders)
    expect(
        result["success"]
        and result["transfer_complete"]
        and result["status"] == "completed"
        and result["until"] == "place"
        and result["start"] == "survey"
        and list(result["events"]) == PHASES
        and result["envs"] == n
        and result["orders"] == [list(p) for p in orders],
        "Incomplete continuous transfer",
    )
    expect(all(b["peak"] < b["capacity"] for b in result["buffers"].values()), "Contact capacity")
    model, _ = station.read_source()
    stage = Usd.Stage.Open(runtime["scene"])
    targets, slots, gap, support, offset = initial(data, runtime, orders, stage, model)
    observed, displacement = measured_orders(runtime, result, slots)
    expect(observed == orders, "Solved target positions disagree with assigned addresses")
    rack = model["geometry"]["rack"]
    lanes = []
    for i, (src, dst) in enumerate(orders):
        bounds = box_local_bounds(
            stage,
            station.ROOT + "/Box_" + dst[0],
            np.array(slots[dst]),
            rack["clear_width_m"],
            rack["pitch_m"],
        )
        a = Audit((src, dst), targets[i], runtime["settled"]["fingers"][i], model, bounds)
        a.last_step = result["step"]
        a.stats.update(
            lane=i,
            observed_source=observed[i][0],
            observed_destination=observed[i][1],
            measured_xy_travel_mm=displacement[i],
            startup_min_gap_um=gap[i],
            startup_min_supported=support[i],
            startup_max_xy_mm=offset[i],
            steps=result["step"] - 50,
        )
        lanes.append(a)
    ticks = records(data / "ticks.jsonl")
    step = 50
    for name, event in result["events"].items():
        expect(event["first_step"] == step + 1 and event["step"] > step, f"Discontinuous {name}")
        for step in range(event["first_step"], event["step"] + 1):
            for i, a in enumerate(lanes):
                row = next(ticks)
                expect((row["step"], row["lane"]) == (step, i), f"Missing trace at {step}/{i}")
                a.update(row, name)
    expect(
        step == result["step"] == result["control_commands"] * 4 + 50 and next(ticks, None) is None,
        "Clock or length mismatch",
    )
    inventory = [[] for _ in lanes]
    for r in records(data / "inventory.jsonl"):
        inventory[r["lane"]].append(r)
    scores = [a.finish(rows) for a, rows in zip(lanes, inventory, strict=True)]
    for t, live in zip(scores, result["lanes"], strict=True):
        expect(
            live["terminal"]["passed"] and live["source_empty"] and live["final_supported"] == COUNT,
            f"Live result {t['source']}",
        )
        for key in (
            "target_prim",
            "source",
            "destination",
            "loaded_ticks",
            "hold_ticks",
            "divider_ticks",
            "loaded_divider_ticks",
            "peak_divider_N",
            "neighbor_max_mm",
            "lift_mm",
            "destination_xy_error_mm",
        ):
            expect(t[key] == live[key], (t["source"], key, "disagreement with live judge"))
    return {
        "run": folder.name,
        "passed": n,
        "motion_records": (step - 50) * n,
        "inventories": n * 20,
        "lanes": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(
        json.dumps(
            verify(parser.parse_args().folder), indent=2, allow_nan=False, default=lambda x: x.tolist()
        )
    )
