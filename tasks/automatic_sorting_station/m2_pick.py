"""Collision-checked local pickup with the moving tube anchored to its observed seat."""

from dataclasses import replace

import numpy as np
from m2_layout import (
    CURRENT_SCENE,
    RESTING_GAP_M,
    ROOT,
    SLOTS,
    support_depths,
    vision_geometry,
)


def dense_scene(stage, model, cells, probe, *, full_stock=True):
    import hppfcl as fcl
    from motion import CollisionScene, pose

    class FitCollisionScene(CollisionScene):
        # During mating test actual tube-to-target intersections. The 120-micron
        # free-space buffer can exceed the available clearance inside the slot.
        target_box = ""
        finger_fit_warnings = None

        def update_tubes(self, world_poses):
            super().update_tubes(world_poses)
            self.index_stock()

        def index_stock(self):
            # A scanned vial has 147 colliders. Query rigid-body bounds before
            # testing their constituent shapes, in the original obstacle order.
            owners = [part[0].owner for part in self.obstacles]
            self.starts = np.array(
                [0, *(i for i in range(1, len(owners)) if owners[i] != owners[i - 1])]
            )
            self.stops = np.r_[self.starts[1:], len(owners)]
            self.group_lo = np.minimum.reduceat(self.bounds_min, self.starts, axis=0)
            self.group_hi = np.maximum.reduceat(self.bounds_max, self.starts, axis=0)

        def obstacle_candidates(self, lo, hi):
            groups = np.flatnonzero(
                np.all((self.group_lo <= hi) & (self.group_hi >= lo), axis=1)
            )
            for group in groups:
                begin, end = self.starts[group], self.stops[group]
                inside = np.all(
                    (self.bounds_min[begin:end] <= hi)
                    & (self.bounds_max[begin:end] >= lo),
                    axis=1,
                )
                yield from begin + np.flatnonzero(inside)

        def intersects(self, a, b, request=None):
            if a[0].owner == self.source and b[0].name.startswith(
                self.target_box + "/"
            ):
                request = self.fit_request
            hit = super().intersects(a, b, request)
            # Optional development check during a measured, loaded return.
            # Only the clearance reserve between a finger and a neighboring
            # cap or target rail may be consumed. Keep actual intersections.
            if (
                hit
                and self.finger_fit_warnings is not None
                and a[0].owner in self.robot.fingers
                and (
                    b[0].name.startswith(self.target_box + "/HandlingCollisions/")
                    or (
                        b[0].owner.startswith("/World/Tubes/")
                        and b[0].owner != self.source
                        and "/Cap/" in b[0].name
                    )
                )
            ):
                if super().intersects(a, b, self.fit_request):
                    return True
                self.finger_fit_warnings.add((a[0].name, b[0].name))
                return False
            return hit

    collision = FitCollisionScene(stage, model, probe, "")
    collision.fit_request = fcl.CollisionRequest()
    collision.fit_request.security_margin = 0.0
    stock = {
        str(p.GetPath()): pose(stage, p.GetPath())
        for p in stage.GetPrimAtPath("/World/Tubes").GetChildren()
    }
    # The M1 CCD resting centerline starts 17 micrometres above the slot floor.
    depths = support_depths(stage)
    collision.cap_over_cell_m = vision_geometry(stage)["rack"]["tube_top_m"]
    skin = RESTING_GAP_M if full_stock else 0.0
    if full_stock:
        for j, (box, row, col, _) in enumerate(SLOTS):
            name = f"/World/Tubes/Rack_{box}_R{row + 1:02d}_C{col + 1:02d}"
            if name in stock:
                stock[name] = np.eye(4)
                stock[name][:3, 3] = cells[j] - [0, 0, depths[box] - skin]

    def dense(i):
        rack, r, c, _ = SLOTS[i]
        collision.seated_depth_m = depths[rack] - skin
        local = stock.copy()
        dest = f"/World/Tubes/Rack_{rack}_R{r + 1:02d}_C{c + 1:02d}"
        if dest in local and dest != probe:
            local[dest] = local[dest].copy()
            local[dest][2, 3] = -3
        local[probe] = np.eye(4)
        local[probe][:3, 3] = cells[i] - [0, 0, collision.seated_depth_m]
        collision.update_tubes(local)
        extra = []
        for j, (k, y, x, _) in enumerate(SLOTS):
            if j == i or (
                not full_stock and (k != rack or max(abs(y - r), abs(x - c)) != 1)
            ):
                continue
            leaf = f"/World/Tubes/Rack_{k}_R{y + 1:02d}_C{x + 1:02d}"
            if leaf in local and leaf != probe:
                continue
            tf = np.eye(4)
            tf[:3, 3] = cells[j] - [0, 0, depths[k] - skin]
            for shape in collision.payload:
                extra.append(
                    collision.placed(
                        replace(
                            shape,
                            owner=leaf + "_dense",
                            name=leaf + "_dense/" + shape.name.split("/")[-1],
                        ),
                        tf,
                    )
                )
        if extra:
            collision.obstacles += extra
            collision.bounds_min = np.array([v[2] for v in collision.obstacles])
            collision.bounds_max = np.array([v[3] for v in collision.obstacles])
            collision.index_stock()

    return collision, stock, dense


def mirrored_grasps(plans, rack, slot, cells):
    """Transfer local tool poses between square-rack edges, then solve the target's own IK."""
    from scipy.spatial.transform import Rotation

    addresses = {(box, name): (row, col) for box, row, col, name in SLOTS}
    row, col = addresses[rack, slot]

    # Encode which sides have no neighboring tube. Near a corner both signs matter.
    def sides(row, col):
        return np.array([(col == 0) - (col == 9), (row == 0) - (row == 9)])

    boundary = sides(row, col)
    base = 0 if rack == "A" else 100
    basis = np.column_stack(
        (cells[base + 1] - cells[base], cells[base + 10] - cells[base], [0.0, 0.0, 1.0])
    )
    basis /= np.linalg.norm(basis, axis=0)
    down = np.diag([1.0, -1.0, -1.0])
    yielded = set()
    sources = sorted(plans.values(), key=lambda r: (r["rack"] != rack, -r["depth_m"]))
    for src in sources:
        edge = sides(*addresses[src["rack"], src["slot"]])
        original = (
            Rotation.from_euler(
                "zyx",
                [src["yaw_deg"], src["tilt_deg"], src.get("roll_deg", 0.0)],
                degrees=True,
            ).as_matrix()
            @ down
        )
        for swap in (False, True):
            permutation = np.eye(2)[::-1] if swap else np.eye(2)
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                reflection = np.eye(3)
                reflection[:2, :2] = np.diag([sx, sy]) @ permutation
                if not np.array_equal(reflection[:2, :2] @ edge, boundary):
                    continue
                world = basis @ reflection @ basis.T
                for finger in (1, -1):
                    local = np.diag([finger, finger * np.linalg.det(reflection), 1.0])
                    yaw, tilt, roll = Rotation.from_matrix(
                        world @ original @ local @ down
                    ).as_euler("zyx", degrees=True)
                    offset = local[:2, :2] @ src["offset_tool_mm"]
                    key = tuple(
                        np.round(
                            [
                                yaw,
                                tilt,
                                roll,
                                *offset,
                                src["depth_m"],
                                src["entry_gap_m"],
                            ],
                            8,
                        )
                    )
                    if key in yielded:
                        continue
                    yielded.add(key)
                    yield dict(
                        src,
                        yaw_deg=yaw,
                        tilt_deg=tilt,
                        roll_deg=roll,
                        offset_tool_mm=offset.tolist(),
                    )


def pickup(
    model,
    collision,
    cell,
    seed,
    *,
    edge_search=False,
    corner_search=False,
    hints=(),
    hints_only=False,
):
    """Check contact-free entry, closing sweep and upright payload motion in the dense rack."""
    from collections import Counter

    from motion import MotionError
    from scipy.spatial.transform import Rotation

    down = Rotation.from_euler("x", 180, degrees=True).as_matrix()
    top = cell + [0, 0, collision.cap_over_cell_m]
    floor_pose = np.eye(4)
    floor_pose[:3, 3] = cell - [0, 0, collision.seated_depth_m]
    failures = Counter()
    last = ""
    target = [collision.placed(sh, floor_pose) for sh in collision.payload]
    fingers = [sh for sh in collision.moving if sh.owner in model.fingers]

    if model.padded_jaw:
        fingers = [sh for sh in fingers if "/InnerPad_" in sh.name]
    close_widths = (
        (model.padded_jaw.width_m,) if model.padded_jaw else (0.0059, 0.003, 0.0)
    )

    def reaches_both(q, gap):
        bodies = model.bodies(q, model.opening(gap))
        contacts = {
            finger.owner
            for finger in fingers
            if any(
                collision.intersects(
                    collision.placed(finger, bodies[finger.owner]),
                    obj,
                    collision.fit_request,
                )
                for obj in target
            )
        }
        return contacts == model.fingers

    # Descend from above the cap. The seated tube stays vertical even for a tilted wrist.
    offsets = [
        (0, 0),
        (0, 2),
        (0, -2),
        (2, 0),
        (-2, 0),
        (0, 4),
        (0, -4),
        (2, 2),
        (-2, -2),
        (2, -2),
        (-2, 2),
    ]
    headings = (
        0,
        90,
        180,
        -90,
        45,
        -45,
        135,
        -135,
        22.5,
        -22.5,
        67.5,
        -67.5,
        112.5,
        -112.5,
        157.5,
        -157.5,
    )
    if edge_search:
        # Tilt away from the open lid, including roll about the orthogonal station axis.
        angles = (
            (roll, pitch, yaw)
            for roll in (12, -12, 24, -24, 36, -36, 6, -6, 45, -45, 0)
            for pitch in (0, 12, -12, 24, -24)
            for yaw in headings
        )
        offsets = [
            (0, 0),
            (0, -2),
            (0, 2),
            (-2, 0),
            (2, 0),
            (0, 4),
            (0, -4),
            (-1, -1),
            (1, 1),
            (-1, 1),
            (1, -1),
        ]
    else:
        angles = ((0, t, y) for t in (0, 12, -12, 24, -24) for y in headings)

    def candidates():
        for hint in hints:
            yield (
                hint.get("roll_deg", 0.0),
                hint["tilt_deg"],
                hint["yaw_deg"],
                *hint["offset_tool_mm"],
                hint["depth_m"],
                hint["entry_gap_m"],
            )
        if hints_only:
            return
        if corner_search:
            # With only 0.617 mm of cap above the two walls, sample a shallow pinch and
            # move the tool's low prongs towards the exposed part of the cap.
            from scipy.stats import qmc

            for hint in hints:
                anchor = np.array(
                    [
                        hint.get("roll_deg", 0.0),
                        hint["tilt_deg"],
                        hint["yaw_deg"],
                        *hint["offset_tool_mm"],
                        hint["depth_m"],
                        hint["entry_gap_m"],
                    ]
                )
                yield tuple(anchor)
                for jitter in qmc.Sobol(7, scramble=True, seed=3).random_base2(12):
                    yield tuple(
                        anchor + (jitter - 0.5) * [12, 12, 18, 2, 2, 0.001, 0.002]
                    )
            for u in qmc.Sobol(7, scramble=True, seed=17).random_base2(15):
                yield (
                    (u[0] - 0.5) * 100,
                    (u[1] - 0.5) * 90,
                    u[2] * 360,
                    (u[3] - 0.5) * 11,
                    (u[4] - 0.5) * 12,
                    (u[5] * 6 - 1.5) * 0.001,
                    (6 + 10 * u[6]) * 0.001,
                )
            return
        for roll, tilt, yaw in angles:
            for dx, dy in offsets:
                for depth, entry in (
                    (0.0035, 0.0078),
                    (0.002, 0.0072),
                    (0.001, 0.0072),
                    (0.0035, 0.013),
                    (0.001, 0.013),
                    (0.005, 0.013),
                ):
                    yield roll, tilt, yaw, dx, dy, depth, entry

    for roll, tilt, yaw, dx, dy, depth, entry in candidates():
        if model.padded_jaw and entry <= model.padded_jaw.width_m:
            continue
        rot = (
            Rotation.from_euler("zyx", [yaw, tilt, roll], degrees=True).as_matrix()
            @ down
        )
        at = (
            top
            - [0, 0, depth]
            - rot @ (model.grasp_in_flange + np.array([dx, dy, 0]) * 0.001)
        )
        stage = "engagement"
        try:
            solutions = model.solutions(at, rot, seed)
        except MotionError as exc:
            failures["engagement: no within-limit IK"] += 1
            last = str(exc)
            continue
        for q in solutions:
            try:
                gap = model.opening(entry)
                collision.require_clear(q, gap)
                stage = "closure"
                closed = next((g for g in close_widths if reaches_both(q, g)), None)
                if closed is None:
                    raise MotionError(
                        "both fingertips do not reach the target within the jaw stroke"
                    )
                shut = model.opening(closed)
                for g in np.linspace(gap, shut, 5):
                    collision.require_clear(q, g, fingers_touch=True)
                held = np.linalg.inv(model.flange(q)) @ floor_pose
                stage = "vertical lift"
                lift = [q]
                entry_path = [q]
                for dz in np.linspace(0.002, 0.036, 18):
                    nxt = model.solve(at + [0, 0, dz], rot, lift[-1])
                    if (
                        np.max(abs(nxt - lift[-1])) > 0.35
                        or np.linalg.cond(
                            np.vstack(
                                model.point_jacobians(nxt, model.flange(nxt)[:3, 3])
                            )
                        )
                        > 30
                    ):
                        raise MotionError("joint continuity")
                    collision.require_clear(nxt, shut, holding=held)
                    lift.append(nxt)
                    if dz <= 0.02400001:
                        collision.require_clear(nxt, gap)
                        entry_path.append(nxt)
                if (
                    np.linalg.cond(
                        np.vstack(model.point_jacobians(q, model.flange(q)[:3, 3]))
                    )
                    > 30
                ):
                    raise MotionError("joint continuity")
                plan = {
                    "pick_lift_path": True,
                    "pregrasp_joints": entry_path[-1].tolist(),
                    "grasp_joints": q.tolist(),
                    "lift_joints": lift[-1].tolist(),
                    "descent": np.array(entry_path[::-1]).tolist(),
                    "lift": np.array(lift).tolist(),
                    "entry_gap_m": entry,
                    "closed_gap_m": closed,
                    "depth_m": depth,
                    "yaw_deg": yaw,
                    "tilt_deg": tilt,
                    "roll_deg": roll,
                    "offset_tool_mm": [dx, dy],
                }
                from m2_verify_pick import replay

                audit = replay(model, collision, cell, plan)
                if not audit["passed"]:
                    raise MotionError(audit["reason"])
                plan["fine_replay"] = audit
                return plan
            except MotionError as exc:
                last = str(exc)
                failures[stage + ": " + last.split(" at [")[0]] += 1
    return {"pick_lift_path": False, "failures": dict(failures), "last_failure": last}


def review(args):
    import csv
    import json

    from m2_layout import (
        PROJECT,
        REGISTERED_FIXTURE,
        current_routes,
        fixture_directory,
        positions,
    )
    from piper_eaik import AnalyticPiper
    from pxr import Usd

    stage = Usd.Stage.Open(str(args.scene.resolve()))
    model = AnalyticPiper(stage)
    cells = positions(stage)
    collision, _, dense = dense_scene(
        stage, model, cells, "/World/Tubes/Rack_A_R01_C01"
    )
    with (PROJECT / "MyResults/Wrist_Results/frames.csv").open() as f:
        seeds = {
            (r["rack"][-1], r["address"]): np.array(json.loads(r["joints_rad"]))
            for r in csv.DictReader(f)
            if r["view"] == "wrist"
        }
    if (
        args.grip_routes is None
        and model.padded_jaw
        and model.padded_jaw.direct_finger_drives
    ):
        directory = PROJECT / "MyResults/M2/inner_grip"
        if fixture_directory(args.scene) == REGISTERED_FIXTURE:
            args.grip_routes = current_routes(args.scene)
        elif model.padded_jaw.slider_effort_limit_n is not None:
            args.grip_routes = directory / "calibrated/review/selected_paths.json"
        else:
            args.grip_routes = directory / "pick_paths.json"
    if args.warm_start_only and not args.grip_routes:
        raise ValueError("--warm-start-only requires --grip-routes")
    warm = {}
    if args.grip_routes:
        with args.grip_routes.open() as stream:
            warm = {
                (r["rack"], r["slot"]): r
                for r in json.load(stream)
                if r["pick_lift_path"]
            }
    results = []
    for i, (rack, ri, ci, slot) in enumerate(SLOTS):
        if i % args.shards != args.shard:
            continue
        if (
            args.contact_slot
            and slot != args.contact_slot
            or args.contact_rack
            and rack != args.contact_rack
        ):
            continue
        dense(i)
        collision.target_box = ROOT + "/Box_" + rack
        hints = [
            warm[k]
            for k in ((rack, slot), ("B" if rack == "A" else "A", slot))
            if k in warm
        ]
        anchors = hints
        if model.padded_jaw:
            # Recheck approach width and engagement depth on the curved non-slip faces.
            hints = [
                dict(
                    h,
                    entry_gap_m=h["entry_gap_m"] + widen,
                    depth_m=h["depth_m"] + depth,
                )
                for h in hints
                for depth in (0, 0.001, 0.002, -0.001, 0.003)
                for widen in (
                    0,
                    model.padded_jaw.thickness_m,
                    2 * model.padded_jaw.thickness_m,
                )
            ]
        q = seeds[rack, slot]
        result = pickup(
            model, collision, cells[i], q, hints=hints, hints_only=args.warm_start_only
        )
        # Keep a measured return when re-solving its original installation. A moved
        # rack needs its own registration and an independent native release.
        same = warm.get((rack, slot))
        if (
            same
            and args.scene.stem == "station"
            and args.grip_routes.resolve()
            == args.scene.resolve().parent / "review/selected_paths.json"
            and ("return_path" in same or "commanded_lift_height_mm" in same)
        ):
            from m2_verify_pick import replay

            audited = replay(model, collision, cells[i], same)
            if audited["passed"]:
                result = dict(same, fine_replay=audited)
        if not args.warm_start_only and not result["pick_lift_path"]:
            result = pickup(
                model,
                collision,
                cells[i],
                q,
                hints=mirrored_grasps(warm, rack, slot, cells),
                hints_only=True,
            )
        if not args.warm_start_only and not result["pick_lift_path"]:
            result = pickup(model, collision, cells[i], q, edge_search=True)
        if (
            not args.warm_start_only
            and not result["pick_lift_path"]
            and ri in (0, 9)
            and ci in (0, 9)
        ):
            result = pickup(
                model, collision, cells[i], q, corner_search=True, hints=anchors
            )
        results.append(dict(result, rack=rack, slot=slot))
    (args.output / "pick_paths.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    import sys

    if "--experience" in sys.argv:
        from m2_run import execute

        execute(review)
        sys.exit()
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--scene",
        type=Path,
        default=CURRENT_SCENE,
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--grip-routes",
        type=Path,
        help="Candidate tool poses to re-solve on this scene",
    )
    p.add_argument(
        "--warm-start-only",
        action="store_true",
        help="Only re-solve the archived pose candidates and local width/depth variants",
    )
    p.add_argument("--contact-slot")
    p.add_argument("--contact-rack", choices=("A", "B"))
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.shard < a.shards:
        p.error("Invalid shard")
    a.output.mkdir(parents=True, exist_ok=False)
    review(a)
