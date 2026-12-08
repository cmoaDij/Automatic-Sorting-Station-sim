"""Independent native GPU descent probes and one-factor geometric sensitivity probes."""

import json

import numpy as np
from m2_jaw import cycle_timing
from m2_layout import ROOT, SLOTS, positions, vision_geometry
from m2_native import ParallelStation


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

    station = ParallelStation(args.scene, args.envs, local_stock=True)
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
    if args.grip_routes:
        from m2_grip import GripProbe

        grasp = GripProbe(
            station, s, args.grip_routes, args.arm_gravity_control, args.hold_seconds
        )
    runs = screen_cases(grasp.routes if grasp else None, args.paired_factor)
    if not 0 <= args.shard < args.shards:
        raise ValueError("Expected 0 <= shard < shards")
    runs = runs[args.shard :: args.shards]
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
            for i, (rack, _, _, slot) in enumerate(SLOTS)
            if grasp.plans[i] is None and i % args.shards == args.shard
        ]
        runs = [r for r in runs if grasp.plans[r[0]] is not None]
    base_pos, base_q = dynamic[0][1:]
    groups_by_timing = {}
    for test in runs:
        i = test[0]
        signature = (
            cycle_timing(grasp.routes[SLOTS[i][0], SLOTS[i][3]]) if grasp else ()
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
        for e, (i, dim, value) in enumerate(batch):
            rack, r, c, _ = SLOTS[i]
            k = int(rack == "B")
            near = [
                j
                for j, (rr, a, b, _) in enumerate(SLOTS)
                if rr == rack and max(abs(a - r), abs(b - c)) == 1
            ]
            for n, source in enumerate(name for name in keys if name != reference):
                if n >= len(near) or (dim == "neighbors" and n >= int(value)):
                    loc = np.array([1.9 + n * 0.03, 1.7, 0.10])
                else:
                    loc = cells[near[n]].copy()
                    loc[2] = floor[k] + 0.000017
                p[index[e][source]] = origins[e] + loc
                q[index[e][source]] = [1, 0, 0, 0]
            loc = cells[i].copy()
            loc[2] = floor[k] + 0.000017 if grasp else mouth[k] + 0.002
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
        response = (
            grasp.run(batch, inventory, active, fixture_snapshot) if grasp else None
        )
        if not grasp:
            for _ in range(round(0.82 * station.hz)):
                station.world.step(render=False)
        p, q = inventory.get_world_poses(indices=torch.tensor(active, device="cuda"))
        end = p.cpu().numpy() - origins
        final = fixture_snapshot(batch)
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
        filename.write_text(json.dumps(result, indent=2) + "\n")
        print("GPU probes", len(result), flush=True)


if __name__ == "__main__":
    from m2_run import execute

    execute(run)
