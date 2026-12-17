"""Independent contact and motion evidence in moving frames. All quantities use SI unless marked."""

import json
from pathlib import Path

import numpy as np
from m2_contact_motion import supported, terminal_result
from m2_retention import MIN_FINGER_NORMAL_N
from m2_shaft_clearance import ShaftPrism
from m2_slot_faces import box_local_bounds, vial_profile
from m2_startup import BOXES, floor_heights
from motion import apply, pose
from pxr import UsdGeom
from rig import DT, host, matrices, path_at
from scipy.spatial import ConvexHull

LOADED = {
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
}

DESTINATION = {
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
}


class Reject(RuntimeError):
    """A strict task stop. Preserve the step and do not advance beyond it."""


def json_text(value):
    return json.dumps(value, allow_nan=False, default=lambda x: x.tolist())


def json_file(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=lambda x: x.tolist()))


def pad_faces(stage, fingers, tube):
    def offset(path):
        return stage.GetPrimAtPath(path).GetAttribute("physxCollision:contactOffset").Get()

    pads = []
    for finger in fingers:
        faces = []
        inverse = np.linalg.inv(pose(stage, finger))
        for part in stage.GetPrimAtPath(finger + "/FingerCAD").GetChildren():
            if part.GetName().startswith("InnerPad_"):
                vertices = np.asarray(UsdGeom.Mesh(part).GetPointsAttr().Get())
                local = apply(inverse @ pose(stage, part.GetPath()), vertices)
                hull = ConvexHull(local).equations
                hull[:, 3] -= offset(tube + "/Body") + offset(part.GetPath())
                faces.append(hull)
        if len(faces) != 8:
            raise ValueError(f"Stock pad layout missing on {finger}")
        # Reduce all planes of each convex pad separately. An admissible
        # point must still lie inside at least one complete pad hull.
        starts = np.cumsum([0, *(len(f) for f in faces[:-1])])
        pads.append((np.vstack(faces), starts))
    return pads


def contact_data(rig):
    """Read all filtered pairs once across lanes. Keep raw contact signs for review."""
    raw = [host(a) for a in rig.contacts.get_contact_data(dt=DT)]
    if raw[4].sum() >= len(raw[0]):
        raise Reject("target_contact_capacity")
    # PhysX reserves unused contact storage. Check only the returned ranges.
    valid = raw[4] > 0
    sizes = raw[4][valid].astype(int)
    indices = np.repeat(raw[5][valid] + sizes - sizes.cumsum(), sizes) + np.arange(sizes.sum())
    if not all(np.isfinite(field[indices]).all() for field in raw[:4]):
        raise Reject("nonfinite_contact")
    # Subtracting two float32 force sums can spuriously trip on the last bit.
    # Instead reject individual non-target pairs, including zero-force contacts.
    robot_raw = rig.robot.get_contact_data(dt=DT)
    counts = host(robot_raw[4])[rig.robot_idx]
    if counts.sum() >= len(robot_raw[0]):
        raise Reject("robot_contact_capacity")
    return raw, counts


class Measurements:
    """Share frame transforms and one contiguous neighbor pass across stations."""

    def __init__(self, rig, contacts, guides, phase):
        self.contacts = contacts
        self.boxes = matrices(rig.boxes)
        self.previous = matrices(rig.previous_box)
        self.target = matrices(rig.vials[:, 0])
        self.dest = phase in DESTINATION
        self.base, self.orientation, self.margin, self.prism = guides.measure(
            self.target, self.boxes, self.dest
        )
        self.simulation_s = rig.world.current_time
        vials = rig.vials[:, 1:]
        ref = (rig.lane_id[:, None], rig.rack[:, 1:])
        frames = self.boxes[ref]
        self.neighbors = np.einsum("nvi,nvij->nvj", vials[..., :3] - frames[..., :3, 3], frames[..., :3, :3])
        self.gaps = rig.gaps[:, 1:]


class Judge:
    def __init__(self, rig, reference, lane):
        self.rig, self.plan, self.lane = rig, rig.plan, lane
        p = self.plan
        self.stock = stock = rig.stock[lane]
        self.src, self.dst = stock.src, stock.dst
        self.depth = p.info["depths"]
        self.height, self.radius = p.info["height"], p.info["radius"]
        self.max_drift = p.info["jaw"]["pad_thickness_mm"]
        rack = p.info["geometry"]["rack"]
        width, pitch = rack["clear_width_m"], rack["pitch_m"]
        self.half = width / 2
        self.local = {}
        self.bounds = {}
        self.owner = {a: int(a.startswith("B")) for a in p.slot}
        for a, xyz in p.slot.items():
            r = self.owner[a]
            box = rig.baselines[r]
            self.local[a] = (xyz - box[:3, 3]) @ box[:3, :3]
            if a in (self.src, self.dst):
                self.bounds[a] = box_local_bounds(reference, BOXES[r], xyz, width, pitch)
        self.floors = floor_heights(reference)
        self.prism = ShaftPrism.from_stage(rig.world.stage, path_at(rig.prefixes[lane], stock.paths[0]))
        self.profile = vial_profile(reference, reference.GetPrimAtPath(stock.paths[0]))
        self.pads = pad_faces(reference, rig.hand, stock.paths[0])
        self.other = np.array([self.local[a] for a in stock.labels[1:]])
        self.initial = self.positions(matrices(rig.boxes[lane]))
        self.lift_ends = []
        self.ref = None
        self.terminal = []
        self.summary = {
            "source": self.src,
            "destination": self.dst,
            "target_prim": path_at(rig.prefixes[lane], stock.paths[0]),
            "loaded_ticks": 0,
            "hold_ticks": 0,
            "divider_ticks": 0,
            "loaded_divider_ticks": 0,
            "peak_divider_N": 0.0,
            "neighbor_max_mm": 0.0,
            "max_grip_drift_mm": 0.0,
            "min_loaded_pad_N": None,
            "min_gap_um": None,
            "min_wall_mm": None,
            "min_prism_mm": None,
            "peak_loaded_tilt_deg": 0.0,
            "robot_unexpected_points": 0,
            "peak_pad_N": [0.0, 0.0],
            "min_pad_separation_um": None,
            "min_neighbor_gap_um": None,
        }
        self.other_hand = np.array([p not in rig.hand for p in rig.arm_links])

    def positions(self, boxes):
        b = boxes[self.rig.rack[self.lane, 1:]]
        return np.einsum("ni,nij->nj", self.rig.vials[self.lane, 1:, :3] - b[:, :3, 3], b[:, :3, :3])

    def mouth(self, a):
        tf = matrices(self.rig.boxes[self.lane])[self.owner[a]]
        return tf[:3, 3] + tf[:3, :3] @ self.local[a], tf[:3, :3]

    def contact(self, measurements):
        rig, lane = self.rig, self.lane
        raw, robot = measurements.contacts
        force, point, normal, distance, counts, starts = raw
        idx = rig.target_idx[lane]
        pads = np.zeros(2)
        floor = np.zeros(2)
        touch, divider = 0, 0
        divider_load = 0.0
        world = measurements.previous[lane]
        pad_seps = []
        other_seps = []
        contact_rows = []
        for group in np.flatnonzero(counts[idx]):
            start = starts[idx, group]
            sl = slice(start, start + counts[idx, group])
            n, f, x, d = normal[sl], force[sl, 0], point[sl], distance[sl, 0] * 1e6
            contact_rows.append(
                {
                    "filter": int(group),
                    "force_N": f,
                    "world": x,
                    "normal": n,
                    "separation_um": d,
                }
            )
            if group < 2:
                touch += len(d)
                hand = rig.previous_hand[lane, group]
                local = (x - hand[:3, 3]) @ hand[:3, :3]
                planes, offsets = self.pads[group]
                inside = local @ planes[:, :3].T + planes[:, 3] <= 0
                on_pad = np.logical_and.reduceat(inside, offsets, axis=1).any(axis=1)
                pads[group] = np.abs(f[on_pad]).sum(dtype=np.float64)
                pad_seps.extend(d.tolist())
                contact_rows[-1]["on_pad"] = on_pad
            elif group < 4:
                r = group - 2
                up = world[r, :3, 2]
                z = (x - world[r, :3, 3]) @ up
                ok = np.abs(z - self.floors[r]) <= rig.bands[lane, 0]
                loads = f * (n @ up)
                floor[r] = loads[ok & (loads > 0)].sum()
                divider += int((~ok).sum())
                divider_load += np.abs(f[~ok]).sum()
                other_seps.extend(d.tolist())
        return {
            "contacts": contact_rows,
            "pad_N": pads,
            "foot_N": floor,
            "divider_points": divider,
            "divider_N": divider_load,
            "finger_points": touch,
            "neighbor_points": counts[idx, 4 : rig.fixture_start].sum(),
            "unexpected_target": [
                rig.target_filters[lane][k + rig.fixture_start]
                for k in np.flatnonzero(counts[idx, rig.fixture_start :])
            ],
            "pad_separation_um": min(pad_seps, default=None),
            "nonfinger_separation_um": min(other_seps, default=None),
            "unexpected_pairs": [
                (rig.arm_links[i], rig.filters[lane][k + 1], robot[lane, i, k + 1])
                for i, k in np.argwhere(robot[lane, :, 1:])
            ],
            "target_nonfinger_points": robot[lane, self.other_hand, 0].sum(),
        }

    def measure(self, phase, measurements, command):
        rig, lane = self.rig, self.lane
        vial = measurements.target[lane]
        hand = rig.fingers[lane]
        finger_center = hand[:, :3, 3].mean(axis=0)
        world_ends = np.array([vial[:3, 3], vial[:3, 3] + self.height * vial[:3, 2]])
        ends = (world_ends - finger_center) @ hand[0, :3, :3]
        other = measurements.neighbors[lane]
        delta = other - self.other
        neighbor = np.linalg.norm(other - self.initial, axis=1)
        # The shaft is clear of both mouths in transit. Use the destination
        # frame from travel onward, including the entire entry and withdrawal.
        a = self.dst if measurements.dest else self.src
        r = self.owner[a]
        base = measurements.base[lane]
        rot = measurements.orientation[lane]
        axis = rot[:, 2]
        depth = self.depth[a[0]]
        wall, prism = measurements.margin[lane], measurements.prism[lane]
        gap = 1e6 * (base[2] + depth + (rig.verts @ rot[2, :]).min())
        other_gaps = measurements.gaps[lane]
        c = self.contact(measurements)
        return dict(
            step=rig.step,
            simulation_s=measurements.simulation_s,
            lane=lane,
            phase=phase,
            q=rig.q[lane, 0],
            command=command,
            xyz_xyzw=rig.vials[lane, 0],
            flange=rig.flange[lane],
            fingers=hand,
            ends_in_jaw_mm=ends * 1000,
            slot=a,
            tube_base_in_slot_mm=base * 1000,
            tube_axis_in_slot=axis,
            gap_um=gap,
            immersed_wall_clearance_mm=None if wall == np.inf else 1000 * wall,
            prism_mm=None if prism == np.inf else 1000 * prism,
            tilt_deg=np.degrees(np.arctan2(np.linalg.norm(axis[:2]), axis[2])),
            neighbor_max_mm=neighbor.max() * 1000,
            neighbor_name=self.stock.labels[1 + neighbor.argmax()],
            min_neighbor_gap_um=other_gaps.min(),
            lowest_neighbor=self.stock.labels[1 + other_gaps.argmin()],
            neighbors_in_cells=((abs(delta[:, :2]) < self.half).all() and (delta[:, 2] < 0).all()),
            floor_normal_N=c["foot_N"][r],
            **c,
        )

    def check(self, row):
        phase = row["phase"]
        summary = self.summary
        summary["divider_ticks"] += int(row["divider_points"] > 0)
        summary["loaded_divider_ticks"] += int(row["divider_N"] > 0)
        summary["peak_divider_N"] = max(summary["peak_divider_N"], row["divider_N"])
        for key in (
            "gap_um",
            "prism_mm",
            "pad_separation_um",
            "wall_mm",
            "neighbor_gap_um",
        ):
            source = {
                "wall_mm": "immersed_wall_clearance_mm",
                "neighbor_gap_um": "min_neighbor_gap_um",
            }.get(key, key)
            value = row[source]
            if value is not None:
                m = "min_" + key
                summary[m] = value if summary[m] is None else min(summary[m], value)
        summary["peak_pad_N"] = np.maximum(summary["peak_pad_N"], row["pad_N"])
        summary["neighbor_max_mm"] = max(summary["neighbor_max_mm"], row["neighbor_max_mm"])
        summary["robot_unexpected_points"] += sum(pair[2] for pair in row["unexpected_pairs"])
        if row["unexpected_pairs"]:
            raise Reject("unexpected_robot_contact")
        if row["target_nonfinger_points"] > 0:
            raise Reject("unexpected_grip")
        if row["unexpected_target"]:
            raise Reject("unexpected_target_contact")
        if row["neighbor_points"]:
            raise Reject("neighbor_contact")
        if not row["neighbors_in_cells"]:
            raise Reject("neighbor_left_cell")
        if row["min_neighbor_gap_um"] < 0:
            raise Reject("neighbor_floor_crossing")
        if row["gap_um"] < 0:
            raise Reject("foot_below_floor")
        if row["nonfinger_separation_um"] is not None and row["nonfinger_separation_um"] < 0:
            raise Reject("negative_separation")
        wall = row["immersed_wall_clearance_mm"]
        if wall is not None and wall < 0:
            raise Reject("immersed_wall_crossing")
        if phase in LOADED:
            summary["loaded_ticks"] += 1
            summary["peak_loaded_tilt_deg"] = max(summary["peak_loaded_tilt_deg"], row["tilt_deg"])
            if summary["min_loaded_pad_N"] is None:
                summary["min_loaded_pad_N"] = row["pad_N"]
            summary["min_loaded_pad_N"] = np.minimum(summary["min_loaded_pad_N"], row["pad_N"])
            if row["pad_N"].min() < MIN_FINGER_NORMAL_N:
                raise Reject("lost_opposed_pad_load")
            ends = row["ends_in_jaw_mm"]
            if phase == "lift":
                self.lift_ends.append(ends)
                return
            if phase == "hold":
                summary["hold_ticks"] += 1
                if row["tube_base_in_slot_mm"][2] <= 0:
                    raise Reject("bottom_below_dividers")
            if self.ref is None:
                self.ref = ends
                ends = np.array(self.lift_ends)
            motion = np.linalg.norm(ends - self.ref, axis=-1).max()
            summary["max_grip_drift_mm"] = max(summary["max_grip_drift_mm"], motion)
            if motion > self.max_drift:
                raise Reject("grip_slip")
        if phase == "opening" and row["floor_normal_N"] <= 0 and row["pad_N"].min() < MIN_FINGER_NORMAL_N:
            raise Reject("unsupported_opening")
        if phase in {"withdraw", "settle_out", "dwell"}:
            self.release(row)

    def support(self, row):
        if (
            row["slot"] != self.dst
            or row["immersed_wall_clearance_mm"] is None
            or not supported(row, self.depth[self.dst[0]] * 1000)
        ):
            raise Reject("target_not_supported")

    def release(self, row):
        if row["finger_points"]:
            raise Reject("finger_still_touching")
        self.support(row)

    def terminal_result(self):
        return terminal_result(
            self.terminal,
            self.height * 1000,
            self.radius,
            self.bounds[self.dst],
            self.depth[self.dst[0]] * 1000,
        )

    def inventory(self, row, loads):
        """Validate identities, cell containment and independent upward reactions."""
        boxes = matrices(self.rig.boxes[self.lane])
        vials = self.rig.vials[self.lane, :, :3]
        local = np.vstack((self.local[self.dst], self.other))
        b = boxes[np.r_[self.owner[self.dst], self.rig.rack[self.lane, 1:]]]
        delta = np.einsum("ni,nij->nj", vials - b[:, :3, 3], b[:, :3, :3]) - local
        if (np.abs(delta[:, :2]) >= self.half).any() or (delta[:, 2] >= 0).any():
            raise Reject("inventory_slot_mismatch")
        original = boxes[self.owner[self.src]]
        source = (vials - original[:3, 3]) @ original[:3, :3] - self.local[self.src]
        if (np.abs(source[:, :2]).max(axis=1) < self.half).any():
            raise Reject("source_occupied")
        forces = np.r_[row["floor_normal_N"], loads]
        if not (forces > 0).all():
            raise Reject("inventory_missing_floor_load")
        entries = {
            k: row[k]
            for k in (
                "step",
                "tube_base_in_slot_mm",
                "tube_axis_in_slot",
                "gap_um",
                "immersed_wall_clearance_mm",
                "floor_normal_N",
            )
        }
        self.terminal.append(entries)
        return {
            "lane": self.lane,
            "step": row["step"],
            "load_N": forces,
            "slot_delta_mm": delta * 1000,
            "source_empty": True,
            "target_prim": self.summary["target_prim"],
        }

    def finish(self):
        result = self.terminal_result()
        self.summary["terminal"] = result
        if not result["passed"]:
            raise Reject("unstable_placement")
        self.summary.update(
            final_supported=len(self.stock.labels),
            source_empty=True,
            destination_xy_error_mm=np.linalg.norm(self.terminal[-1]["tube_base_in_slot_mm"][:2]),
            terminal_samples=self.terminal,
        )
