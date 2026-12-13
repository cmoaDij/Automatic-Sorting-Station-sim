"""Independent native GPU descent probes and one-factor geometric sensitivity probes."""

import json
import time

import numpy as np
from m2_jaw import cycle_timing
from m2_layout import ROOT, SLOTS, positions, vision_geometry
from m2_native import ParallelStation


class SlotContacts:
    def __init__(self, station, stage, floor, mouth):
        import omni.physics.tensors as tensors
        from pxr import PhysxSchema

        prefixes = [f"/World/envs/env_{e}" for e in range(station.count)]
        filters = ["Robot/gripper_link1", "Robot/gripper_link2", "Box_A", "Box_B"]
        self.simulation = tensors.create_simulation_view("torch")
        sensors = [p + "/Tubes/Rack_A_R01_C01" for p in prefixes]
        self.view = self.simulation.create_rigid_contact_view(
            sensors,
            [[p + "/Workstation/" + f for f in filters] for p in prefixes],
            max_contact_data_count=512 * station.count,
        )
        if self.view.sensor_count != station.count or self.view.filter_count != len(filters):
            raise RuntimeError("Missing lane-specific GPU contact sensors.")
        self.rows = [list(self.view.sensor_paths).index(path) for path in sensors]
        self.origins = station.origins.cpu().numpy()
        self.dt = 1 / station.hz
        self.depth = np.subtract(mouth, floor)

        def offset(path):
            return PhysxSchema.PhysxCollisionAPI(stage.GetPrimAtPath(path)).GetContactOffsetAttr().Get()

        tip = offset("/World/Tubes/Rack_A_R01_C01/Body")
        self.tolerance = [tip + offset(f"{ROOT}/Box_{rack}/SlotFloor") for rack in "AB"]

    def __call__(self, batch, frames, *, walls=False):
        forces, points, normals, _, counts, starts = (
            data.cpu().numpy() for data in self.view.get_contact_data(dt=self.dt)
        )
        result = np.zeros((len(batch), 4 if walls else 3))
        for e, ((i, _, _), (center, rotation, _)) in enumerate(zip(batch, frames, strict=True)):
            rack = int(SLOTS[i][0] == "B")
            up = rotation[:, 2]
            floor = self.origins[e] + center - up * self.depth[rack]
            row = self.rows[e]
            for j, pair in enumerate((0, 1, 2 + rack)):
                start = starts[row, pair]
                region = slice(start, start + counts[row, pair])
                load = forces[region, 0]
                if j == 2:
                    vertical = load * (normals[region] @ up)
                    at_floor = np.abs((points[region] - floor) @ up) <= self.tolerance[rack]
                    result[e, j] = vertical[at_floor & (vertical > 0)].sum()
                    if walls:
                        lateral = normals[region] @ rotation[:, :2]
                        result[e, 3] = (np.abs(load) * np.linalg.norm(lateral, axis=1)).sum()
                else:
                    result[e, j] = np.abs(load).sum()
        return result

    def finger_patches(self, feet, rotations):
        """Return contact and friction anchors in each vial frame, with forces on the vial."""
        load, point, normal, _, count, start = (
            a.cpu().numpy() for a in self.view.get_contact_data(dt=self.dt)
        )
        friction, anchor, n_anchor, first_anchor = (
            a.cpu().numpy() for a in self.view.get_friction_data(dt=self.dt)
        )
        fingers = []
        for e, row in enumerate(self.rows):
            pair = []
            foot = self.origins[e] + feet[e]
            rot = rotations[e]
            for f in (0, 1):
                i = start[row, f]
                pts = slice(i, i + count[row, f])
                i = first_anchor[row, f]
                anchors = slice(i, i + n_anchor[row, f])
                pair.append(dict(
                    points_mm=((point[pts] - foot) @ rot * 1000).tolist(),
                    normals=(normal[pts] @ rot).tolist(), signed_normal_N=load[pts, 0].tolist(),
                    friction_points_mm=((anchor[anchors] - foot) @ rot * 1000).tolist(),
                    friction_N=(friction[anchors] @ rot).tolist(),
                ))
            fingers.append(pair)
        return fingers


def screen_cases(routes, paired):
    nominal = [(i, "nominal", 0.0) for i in range(len(SLOTS))]
    if routes is None:
        sites = [
            i
            for i, (_, _, _, slot) in enumerate(SLOTS)
            if slot in ("A1", "K10", "D8", "F5")
        ]
        factors = (
            ("lateral_x_mm", (-0.08, -0.04, 0.04, 0.08)),
            ("lean_y_deg", (-1.0, -0.25, 0.25, 1.0)),
            ("neighbors", (0.0, 4.0)),
        )
    else:
        enabled = [
            i
            for i, (rack, _, _, slot) in enumerate(SLOTS)
            if "lift_joints" in routes[rack, slot]
        ]
        sites = [
            i for i in enabled if SLOTS[i][3] in ("D8", "F5", "E5", "F6")
        ] or enabled[:4]
        factors = (("pd_scale", (0.75, 1.25)), ("friction_scale", (0.75, 1.25)))
    varied = [
        (i, factor, value)
        for i in sites
        for factor, values in factors
        for value in values
    ]
    return varied if paired else nominal + varied


def run(args):
    import torch
    from isaacsim.core.prims import RigidPrim
    from pxr import Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    if args.gpu_pgs and args.paired_factor:
        raise ValueError("The registered GPU PGS sweep uses nominal contacts.")
    if args.max_velocity_iterations is not None and not args.gpu_pgs:
        raise ValueError("A velocity iteration override requires --gpu-pgs.")
    if args.empty_grip and not (args.gpu_pgs and args.grip_routes):
        raise ValueError("The empty-grip control requires GPU PGS and a grip route.")
    if args.grip_candidates and not (args.gpu_pgs and args.grip_routes):
        raise ValueError("Grip candidates require a GPU PGS sweep with reference routes.")
    begin = time.perf_counter()
    station = ParallelStation(args.scene, args.envs, local_stock=True, gpu_pgs=args.gpu_pgs,
                              max_velocity_iterations=args.max_velocity_iterations)
    s = Usd.Stage.Open(str(args.scene.resolve()))
    cells = positions(s)
    cache = UsdGeom.BBoxCache(0, ["default"])

    def height(path):
        return [
            cache.ComputeWorldBound(s.GetPrimAtPath(ROOT + "/Box_" + k + "/" + path))
            .ComputeAlignedRange()
            .GetMax()[2]
            for k in "AB"
        ]

    mouth = height("Dividers/CADGrid/Surface")
    floor = height("SlotFloor")
    # Match tensor rows to physical replica IDs, independent of the native path ordering.
    root = "/World/envs/env_.*/"
    inventory = RigidPrim(
        station.inventory_paths, name="sweep_inventory", reset_xform_properties=False
    )
    inventory.initialize()

    def env_id(path):
        return int(path.split("/")[3].split("_")[-1])

    index = [{} for _ in range(args.envs)]
    for j, path in enumerate(inventory._physics_view.prim_paths):
        index[env_id(path)][path.split("/")[-1]] = j
    groups = [
        RigidPrim(
            root + "Workstation/" + p, name="sweep_" + p, reset_xform_properties=False
        )
        for p in ("Box_A", "Box_B", "Box_ALid", "Box_BLid")
    ]
    for v in groups:
        v.initialize()
    dynamic = [(v, *v.get_world_poses()) for v in [inventory, *groups]]
    keys = sorted(index[0])
    reference = "Rack_A_R01_C01"
    rack_geometry = vision_geometry(s)["rack"]
    half_width = rack_geometry["clear_width_m"] / 2
    radius = rack_geometry["shaft_radius_m"]
    contacts = capacity = wall_bounds = None
    if args.gpu_pgs:
        from m2_physics import GpuCapacityMonitor
        from m2_slot_faces import box_local_bounds, vial_profile

        contacts = SlotContacts(station, s, floor, mouth)
        capacity = GpuCapacityMonitor(station.world.stage)
        wall_bounds = [
            box_local_bounds(s, ROOT + "/Box_" + rack, cell, 2 * half_width, rack_geometry["pitch_m"])
            for (rack, _, _, _), cell in zip(SLOTS, cells, strict=True)
        ]
        contacts.bounds = wall_bounds
        contacts.shaft_radius = radius
        contacts.radial_play_mm = 1000 * (half_width - radius)
        contacts.profile = vial_profile(s, s.GetPrimAtPath("/World/Tubes/" + reference))
        # Stepping and contact reads use Fabric; USD remains the authored reference.
        import carb.settings

        carb.settings.get_settings().set_bool("/physics/updateToUsd", False)
    base_boxes = {
        rack: np.asarray(
            UsdGeom.XformCache().GetLocalToWorldTransform(
                s.GetPrimAtPath(ROOT + "/Box_" + rack)
            )
        ).T
        for rack in "AB"
    }
    box_rows = [
        [env_id(path) for path in v._physics_view.prim_paths] for v in groups[:2]
    ]
    origins = station.origins.cpu().numpy()

    def fixture_poses():
        """Read both boxes and both independently articulated lids at the held pose."""
        result = [dict() for _ in origins]
        for view in groups:
            xyz, q = view.get_world_poses()
            orientation = Rotation.from_quat(q.cpu().numpy(), scalar_first=True).as_matrix()
            for j, path in enumerate(view._physics_view.prim_paths):
                e = env_id(path)
                tf = np.eye(4)
                tf[:3, :3] = orientation[j]
                tf[:3, 3] = xyz[j].cpu().numpy() - origins[e]
                result[e][ROOT + "/" + path.rsplit("/", 1)[1]] = tf
        return result

    def fixture_snapshot(batch):
        frames = []
        for v, lanes in zip(groups[:2], box_rows, strict=True):
            xyz, q = v.get_world_poses()
            frames.append(
                dict(
                    zip(
                        lanes,
                        zip(
                            xyz.cpu().numpy() - origins[lanes],
                            Rotation.from_quat(
                                q.cpu().numpy(), scalar_first=True
                            ).as_matrix(),
                            strict=True,
                        ),
                        strict=True,
                    )
                )
            )
        result = []
        for e, (i, _, _) in enumerate(batch):
            rack = SLOTS[i][0]
            original = base_boxes[rack]
            pos, rotation = frames[int(rack == "B")][e]
            center = pos + rotation @ original[:3, :3].T @ (cells[i] - original[:3, 3])
            delta = (center - cells[i]) @ original[:3, :3]
            result.append(
                (center, rotation, half_width - float(np.max(np.abs(delta[:2]))))
            )
        return result

    grasp = None
    candidates = json.loads(args.grip_candidates.read_text()) if args.grip_candidates else []
    if args.grip_routes:
        from m2_grip import GripProbe

        grasp = GripProbe(
            station, s, args.grip_routes, args.arm_gravity_control, args.hold_seconds, candidates
        )
    runs = screen_cases(grasp.routes if grasp else None, args.paired_factor)
    if args.gpu_pgs:
        runs = [r for r in runs if r[1] == "nominal"]
    if args.grip_candidates:
        addresses = {(rack, slot): i for i, (rack, _, _, slot) in enumerate(SLOTS)}
        runs = [(addresses[r["rack"], r["slot"]], "route", j) for j, r in enumerate(candidates)]
    selected = None
    if args.slot_list:
        selected = set(args.slot_list.read_text().split())
        bad = selected - {f"{rack}/{slot}" for rack, _, _, slot in SLOTS}
        if bad:
            raise ValueError(f"Unknown slot addresses: {', '.join(sorted(bad))}")
    if not 0 <= args.shard < args.shards:
        raise ValueError("Expected 0 <= shard < shards")
    runs = runs[args.shard :: args.shards]
    runs = [
        r for r in runs
        if args.contact_rack in (None, SLOTS[r[0]][0]) and args.contact_slot in (None, SLOTS[r[0]][3])
        and (selected is None or f"{SLOTS[r[0]][0]}/{SLOTS[r[0]][3]}" in selected)
    ]
    if args.paired_factor and len(runs) > args.envs:
        raise ValueError(
            "The matched comparison requires a fresh replica per factor and slot"
        )
    result = []
    if grasp and not args.paired_factor:
        result = [
            {
                "rack": rack,
                "slot": slot,
                "parameter": "nominal",
                "value": 0.0,
                "replica": None,
                "tip_error_mm": None,
                "endpoint_candidate": None,
                "grasp_trajectory_tested": False,
                "lift_mm": None,
                "cleared_mouth": False,
                "max_joint_tracking_error_at_lift_rad": None,
            }
            for i, _, _ in runs
            for rack, _, _, slot in [SLOTS[i]]
            if grasp.plans[i] is None and not args.grip_candidates
        ]
        runs = [r for r in runs if "lift_joints" in grasp.route(r)]
    base_pos, base_q = dynamic[0][1:]
    groups_by_timing = {}
    for test in runs:
        signature = (
            (*cycle_timing(grasp.route(test)), grasp.route(test).get("lift_time_scale", 1),
             bool(grasp.route(test).get("lift_during_close")),
             bool(grasp.route(test).get("aligned_extraction")),
             bool(grasp.route(test).get("guided_return"))) if grasp else ()
        )
        groups_by_timing.setdefault(signature, []).append(test)
    batches = [
        group[start : start + args.envs]
        for group in groups_by_timing.values()
        for start in range(0, len(group), args.envs)
    ]
    filename = args.output / ("grip_slots.json" if grasp else "gpu_slots.json")
    if args.paired_factor and len(batches) > 1:
        raise ValueError(
            "Mixed motion durations need fresh replicas. Use run_m2.sh gpu-batches for the matched comparison."
        )
    if not batches:
        filename.write_text(json.dumps(result, indent=2) + "\n")
    for tested_cases in batches:
        batch = (
            [(i, "nominal", 0.0) for i, _, _ in tested_cases]
            if args.paired_factor == "baseline"
            else tested_cases.copy()
        )
        batch += [batch[-1]] * (args.envs - len(batch))
        for view, p, q in dynamic[1:]:
            view.set_world_poses(p, q)
            view.set_velocities(torch.zeros((len(p), 6), device=p.device))
        p = base_pos.cpu().numpy().copy()
        q = base_q.cpu().numpy().copy()
        active = []
        neighbors = []
        for e, (i, dim, value) in enumerate(batch):
            rack, r, c, _ = SLOTS[i]
            k = int(rack == "B")
            near = [
                j
                for j, (rr, a, b, _) in enumerate(SLOTS)
                if not args.isolated_target and rr == rack and max(abs(a - r), abs(b - c)) == 1
                and (not args.authored_neighbors or s.GetPrimAtPath(
                    f"/World/Tubes/Rack_{rr}_R{a+1:02d}_C{b+1:02d}"))
            ]
            if dim == "neighbors":
                near = near[:int(value)]
            neighbors.append([(j, index[e][name]) for j, name in zip(near, (k for k in keys if k != reference))])
            for n, source in enumerate(name for name in keys if name != reference):
                if n >= len(near):
                    loc = np.array([1.9 + n * 0.03, 1.7, 0.10])
                else:
                    loc = cells[near[n]].copy()
                    loc[2] = floor[k] + 0.000017
                p[index[e][source]] = origins[e] + loc
                q[index[e][source]] = [1, 0, 0, 0]
            loc = cells[i].copy()
            loc[2] = floor[k] + 0.000017 if grasp else mouth[k] + 0.002
            if args.empty_grip:
                loc = np.array([1.8, 1.7, 0.10])
            if dim == "lateral_x_mm":
                loc[0] += value / 1000
            angle = value if dim == "lean_y_deg" else 0.0
            j = index[e][reference]
            p[j] = origins[e] + loc
            q[j] = Rotation.from_euler("y", angle, degrees=True).as_quat()[[3, 0, 1, 2]]
            active.append(j)
        inventory.set_world_poses(
            torch.as_tensor(p, device="cuda"), torch.as_tensor(q, device="cuda")
        )
        inventory.set_velocities(torch.zeros((len(p), 6), device="cuda"))
        initial_inventory = p
        response = (grasp.run(batch, inventory, active, fixture_snapshot, contacts,
                              trace_pickup=args.jaw_diagnostic and args.gpu_pgs, inventory_indices=index, fixture_poses=fixture_poses)
                    if grasp else None)
        floor_history = []
        if not grasp:
            if contacts:
                for _ in range(34):
                    for _ in range(station.hz // 40):
                        station.world.step(render=False)
                    floor_history.append(contacts(batch, fixture_snapshot(batch))[:, 2])
                floor_history = np.asarray(floor_history[-20:])
            else:
                for _ in range(round(0.82 * station.hz)):
                    station.world.step(render=False)
        if capacity:
            capacity.sample()
        p, q = inventory.get_world_poses(indices=torch.tensor(active, device="cuda"))
        end = p.cpu().numpy() - origins
        final = fixture_snapshot(batch)
        if contacts:
            final_stock = inventory.get_world_poses()[0].cpu().numpy()
        for e, (i, dim, value) in enumerate(batch[: len(tested_cases)]):
            rack, r, c, label = SLOTS[i]
            k = int(rack == "B")
            center, rotation, margin = final[e]
            target_world = center - rotation[:, 2] * (cells[i, 2] - floor[k])
            error = rotation.T @ (end[e] - target_world)
            axis = (
                rotation.T
                @ Rotation.from_quat(q[e].cpu().numpy()[[1, 2, 3, 0]]).as_matrix()[:, 2]
            )
            slope = axis[:2] / axis[2]
            fits = axis[2] > 0 and np.all(
                np.maximum(
                    abs(error[:2] + (mouth[k] - floor[k] - error[2]) * slope),
                    abs(error[:2] + 0.0061 * axis[:2]),
                )
                + radius * np.sqrt(1 + slope * slope)
                <= half_width
            )
            result.append(
                {
                    "rack": rack,
                    "slot": label,
                    "parameter": dim,
                    "value": value,
                    "replica": e,
                    "paired_parameter": tested_cases[e][1],
                    "paired_value": tested_cases[e][2],
                    "tip_error_mm": (error * 1000).tolist(),
                    "fixture_address_margin_at_end_mm": 1000 * margin,
                    "endpoint_candidate": bool(
                        margin > 0 and fits and 0 <= error[2] <= 0.0000475
                    ),
                }
            )
            if response is not None:
                result[-1].update(response[e])
                if dim == "route":
                    result[-1]["candidate"] = candidates[value]["candidate"]
            if wall_bounds is not None:
                row = result[-1]
                lo, hi = wall_bounds[i]
                span = np.array([error[:2] + (mouth[k] - floor[k] - error[2]) * slope,
                                 error[:2] + 0.0061 * axis[:2]])
                radial = radius * np.sqrt(1 + slope * slope)
                clearance = float(min((span.min(0) - radial - lo).min(), (hi - span.max(0) - radial).min()))
                row["cad_wall_clearance_mm"] = 1000 * clearance
                if response is None:
                    row["final_floor_support_N"] = floor_history[:, e].tolist()
                row["seated_with_floor_support"] = bool(
                    axis[2] > 0 and margin > 0 and clearance > 0
                    and min(row["final_floor_support_N"]) > 0
                )
                if response is not None:
                    occupants = neighbors[e]
                    occupied = []
                    for cell_id, body_id in occupants:
                        ref = base_boxes[rack][:3, :3].T @ (initial_inventory[body_id] - origins[e] - cells[i])
                        live = rotation.T @ (final_stock[body_id] - origins[e] - center)
                        shift = live - ref
                        occupied.append(dict(slot=SLOTS[cell_id][3], displacement_mm=(1000 * shift).tolist(),
                                             in_cell=bool(max(abs(shift[:2])) < rack_geometry["pitch_m"] / 2
                                                          and -contacts.depth[k] - contacts.tolerance[k]
                                                          <= live[2] < 0)))
                    row["neighbors_after_withdrawal"] = occupied
                    row["seated_with_floor_support"] &= all(
                        m is not None and m > 0 for m in row["final_wall_clearance_mm"]
                    )
                    row["picked_with_opposed_finger_load"] = bool(
                        row["cleared_mouth"]
                        and row["retention"]["held_at_apex"]
                    )
                    row["held_at_return_check"] = bool(row["picked_with_opposed_finger_load"]
                        and row["retention"]["held_to_release"] and row["release_commanded"])
                    row["cycle_pass"] = bool(row["held_at_return_check"] and row["seated_with_floor_support"]
                                             and all(o["in_cell"] for o in occupied))
        filename.write_text(json.dumps(result, indent=2) + "\n")
        print("GPU probes", len(result), flush=True)
    if capacity:
        metadata = dict(
            scene=str(args.scene.resolve()), backend="gpu-pgs", gpu=torch.cuda.get_device_name(),
            physics_hz=station.hz, control_hz=station.control_hz, envs=args.envs,
            max_velocity_iterations=station.max_velocity_iterations,
            routes=str(args.grip_routes.resolve()) if grasp else None,
            candidates=str(args.grip_candidates.resolve()) if args.grip_candidates else None,
            empty_grip=args.empty_grip,
            stock=("test vial only" if args.isolated_target else
                   "test vial and adjacent authored-occupied cells" if args.authored_neighbors else
                   "test vial and up to eight occupied adjacent cells"),
            test="physical lift and return to source" if grasp else "centered free release from 2 mm above divider",
            contact_source="PhysX Direct GPU body pairs and floor contact points",
            batches=len(batches), elapsed_s=time.perf_counter() - begin, gpu_buffers=capacity.buffers,
        )
        (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    from m2_run import execute

    execute(run, pgs_trials=True)
