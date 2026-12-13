"""Test densely surrounded shaft descent at every M1 opening under calibrated CPU CCD."""

import json

import numpy as np
from m2_jaw import set_width_target
from m2_layout import LIGHTS, ROOT, SLOTS, positions, shaft_radius, vision_geometry


def apply_grip_factors(stage, pd_scale, pad_friction_scale):
    """Change one factor in the live session layer for a matched native trial."""
    from pxr import UsdPhysics

    drives = []
    for axis in range(1, 7):
        joint = stage.GetPrimAtPath(f"{ROOT}/Robot/joints/joint{axis}")
        drive = UsdPhysics.DriveAPI(joint, "angular")
        if not drive:
            raise ValueError(f"No drive gains authored for {joint.GetPath()}")
        gains = [drive.GetStiffnessAttr(), drive.GetDampingAttr()]
        if pd_scale != 1.0:
            for attr in gains:
                attr.Set(attr.Get() * pd_scale)
        drives.append([attr.Get() for attr in gains])
    pad = UsdPhysics.MaterialAPI(stage.GetPrimAtPath("/World/Materials/InnerNonSlip"))
    if pad_friction_scale != 1.0 and not pad:
        raise ValueError("This scene has no inner-pad material to perturb")
    friction = None
    if pad:
        attrs = [pad.GetStaticFrictionAttr(), pad.GetDynamicFrictionAttr()]
        if pad_friction_scale != 1.0:
            for attr in attrs:
                attr.Set(attr.Get() * pad_friction_scale)
        friction = [attr.Get() for attr in attrs]
    return {
        "pd_scale": pd_scale,
        "pad_friction_scale": pad_friction_scale,
        "angular_stiffness_damping": drives,
        "pad_static_dynamic_friction": friction,
    }


class NeighborMotion:
    """Track motion relative to the rack, including when the rack settles."""

    def __init__(self, reference, rim_z, labels):
        self.reference = reference
        self.rim_z = rim_z
        self.labels = labels
        self.max_rise = 0.0
        self.max_displacement = 0.0
        self.cleared = set()

    def record(self, relative):
        movement = relative - self.reference
        self.max_rise = max(self.max_rise, float(movement[:, 2].max()))
        self.max_displacement = max(
            self.max_displacement, float(np.linalg.norm(movement, axis=1).max())
        )
        self.cleared.update(self.labels[relative[:, 2] > self.rim_z])

    def report(self, hz):
        return {
            "neighbor_max_rise_in_rack_mm": 1000 * self.max_rise,
            "neighbor_max_displacement_in_rack_mm": 1000 * self.max_displacement,
            "neighbor_slots_cleared": sorted(self.cleared),
            "neighbor_sampling_hz": hz,
        }


def run(args):
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.prims import RigidPrim
    from isaacsim.core.utils.stage import open_stage
    from omni.physx import get_physx_simulation_interface
    from omni.physx.bindings._physx import ContactEventType
    from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    if not open_stage(str(args.scene.resolve())):
        raise OSError(args.scene)
    if args.adaptive_insertion:
        import carb.settings
        from isaacsim.core.simulation_manager import SimulationManager

        if not args.grip_routes or args.lift_only or not args.stop_on_missed_pickup:
            raise ValueError(
                "Adaptive insertion requires a grip route and --stop-on-missed-pickup"
            )
        SimulationManager.enable_fabric(True)
        carb.settings.get_settings().set_bool(
            "/physics/fabricUpdateTransformations", True
        )
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.GetPrimAtPath("/World/SDGS").SetActive(False)
    if args.grip_routes:
        factors = apply_grip_factors(stage, args.pd_scale, args.pad_friction_scale)
        (args.output / "grip_factors.json").write_text(json.dumps(factors, indent=2))
    if args.adaptive_insertion or args.light != "reference":
        from simulation.lighting import apply_light_scale

        light_profile = apply_light_scale(stage, 1, LIGHTS[args.light])
        (args.output / "illumination.json").write_text(
            json.dumps(light_profile, indent=2)
        )
    api = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
    hz = api.GetTimeStepsPerSecondAttr().Get()
    if not api.GetEnableCCDAttr().Get() or hz != 3840:
        raise ValueError("M1 CCD calibration required")
    if args.isolated_target and not (args.grip_routes and args.lift_only):
        raise ValueError(
            "An isolated target is only supported for a diagnostic grip lift"
        )
    if args.release_x_um and args.grip_routes:
        raise ValueError("--release-x-um applies to free releases")
    if args.recover_grasp and not args.adaptive_insertion:
        raise ValueError("Grasp recovery requires the live wrist contact agent")
    world = World(
        physics_dt=1 / hz,
        rendering_dt=1 / 30,
        stage_units_in_meters=1,
        physics_prim_path="/World/Physics",
        set_defaults=False,
        backend="numpy",
        device="cpu",
    )
    cells = positions(stage)
    radius = shaft_radius(stage)
    from m2_slot_faces import box_local_bounds

    authored = Usd.Stage.Open(str(args.scene.resolve()))
    geometry = vision_geometry(authored)["rack"]
    nominal_half = geometry["clear_width_m"] / 2
    inner_lo = np.full((len(SLOTS), 2), -nominal_half)
    inner_hi = -inner_lo.copy()
    for idx, (box, _, _, address) in enumerate(SLOTS):
        if args.contact_slot and (
            address != args.contact_slot or args.contact_rack not in (None, box)
        ):
            continue
        path = ROOT + "/Box_" + box
        inner_lo[idx], inner_hi[idx] = box_local_bounds(
            authored, path, cells[idx], geometry["clear_width_m"], geometry["pitch_m"]
        )
    cache = UsdGeom.BBoxCache(0, ["default"])
    heights = lambda path: np.array(
        [
            cache.ComputeWorldBound(stage.GetPrimAtPath(f"{ROOT}/Box_{k}/" + path))
            .ComputeAlignedRange()
            .GetMax()[2]
            for k in "AB"
        ]
    )
    floor = heights("SlotFloor")
    mouth = heights("Dividers/CADGrid/Surface")
    tube_parent = (
        UsdGeom.XformCache()
        .GetLocalToWorldTransform(stage.GetPrimAtPath("/World/Tubes"))
        .GetInverse()
    )
    tube_names = [
        f"/World/Tubes/Rack_{rack}_R{r + 1:02d}_C{c + 1:02d}" for rack, r, c, _ in SLOTS
    ]
    for i, leaf in enumerate(tube_names):
        prim = stage.GetPrimAtPath(leaf)
        if not prim:
            prim = stage.OverridePrim(leaf)
            prim.GetReferences().AddInternalReference(tube_names[0])
            # World.reset() takes a simulation step before the tensor reset. A
            # clone otherwise inherits A1's pose and collides with the other
            # missing-stock clones during that step.
            seed = cells[i].copy()
            seed[2] = floor[i // 100] + 0.000017
            xf = UsdGeom.Xformable(prim)
            local = xf.GetLocalTransformation()
            local.SetTranslateOnly(tube_parent.Transform(Gf.Vec3d(*seed)))
            xf.MakeMatrixXform().Set(local)
        if args.contact_slot is None or (
            SLOTS[i][3] == args.contact_slot
            and args.contact_rack in (None, SLOTS[i][0])
        ):
            PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        elif prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
            prim.RemoveAPI(PhysxSchema.PhysxContactReportAPI)
    tubes = world.scene.add(
        RigidPrim(
            "/World/Tubes/Rack_.*", name="dense_vials", reset_xform_properties=False
        )
    )
    boxes = world.scene.add(
        RigidPrim(
            [ROOT + "/Box_A", ROOT + "/Box_B"],
            name="docks",
            reset_xform_properties=False,
        )
    )
    lids = world.scene.add(
        RigidPrim(
            [ROOT + "/Box_ALid", ROOT + "/Box_BLid"],
            name="lids",
            reset_xform_properties=False,
        )
    )
    bp, bq = boxes.get_world_poses()
    lp, lq = lids.get_world_poses()
    fingers = [set() for _ in SLOTS]
    finger_ids = {}
    collider_paths = {}
    normal_load = {}
    touching = {}
    unintended = set()
    if args.grip_routes:
        if not args.contact_slot or not args.contact_rack:
            raise ValueError(
                "A CPU grip cycle requires one --contact-rack and --contact-slot"
            )
        from isaacsim.core.prims import Articulation
        from m2_cycle import cycle
        from motion import Piper

        arm = world.scene.add(
            Articulation(
                ROOT + "/Robot", name="cpu_gripper", reset_xform_properties=False
            )
        )
        robot = Piper(stage)
        plan = next(
            row
            for row in json.loads(args.grip_routes.read_text())
            if row["rack"] == args.contact_rack and row["slot"] == args.contact_slot
        )
        if plan.get("pick_lift_path") is False and (
            not args.recover_grasp or "pregrasp_joints" not in plan
        ):
            record = {
                "rack": args.contact_rack,
                "slot": args.contact_slot,
                "trajectory_tested": False,
                "reason": "No geometric pickup path for this address",
                "local_pick_lift_pass" if args.lift_only else "cycle_pass": False,
            }
            filename = "lift.json" if args.lift_only else "contact.json"
            (args.output / filename).write_text(json.dumps([record], indent=2) + "\n")
            return
        if robot.padded_jaw:
            robot.padded_jaw.check_route(plan)
        for name in robot.fingers:
            PhysxSchema.PhysxContactReportAPI.Apply(
                stage.GetPrimAtPath(name)
            ).CreateThresholdAttr(0.0)
            finger_ids[PhysicsSchemaTools.sdfPathToInt(name)] = name.split("/")[-1]
    ids = {
        PhysicsSchemaTools.sdfPathToInt(p): i
        for i, p in enumerate(tube_names)
        if args.contact_slot is None
        or (
            SLOTS[i][3] == args.contact_slot
            and (args.contact_rack is None or SLOTS[i][0] == args.contact_rack)
        )
    }
    floor_ids = [
        PhysicsSchemaTools.sdfPathToInt(f"{ROOT}/Box_{k}/SlotFloor") for k in "AB"
    ]
    rack = np.arange(200) // 100
    rot0 = Rotation.from_quat(bq[:, [1, 2, 3, 0]]).as_matrix()
    cells_local = np.einsum("ni,nij->nj", cells - bp[rack], rot0[rack])
    corners = mouth[rack] - cells[:, 2]
    fz = floor[rack] - cells[:, 2]
    worst = np.zeros(200)
    deepest_contact = {}
    support = [set() for _ in SLOTS]

    def contact(headers, points):
        for h in headers:
            for who, other, own_c, other_c in (
                (h.actor0, h.actor1, h.collider0, h.collider1),
                (h.actor1, h.actor0, h.collider1, h.collider0),
            ):
                if who in finger_ids:
                    key = (who, own_c, other_c)
                    if h.type == ContactEventType.CONTACT_LOST:
                        touching.pop(key, None)
                    elif h.num_contact_data:
                        if other not in ids:
                            obstacle = str(PhysicsSchemaTools.intToSdfPath(other_c))
                            if not obstacle.startswith(ROOT + "/Robot/"):
                                unintended.add(obstacle)
                        touching[key] = (
                            finger_ids[who],
                            str(PhysicsSchemaTools.intToSdfPath(other_c)),
                        )
                i = ids.get(who)
                if i is None:
                    continue
                if other in finger_ids:
                    key = (own_c, other_c, finger_ids[other])
                    if h.type == ContactEventType.CONTACT_LOST:
                        fingers[i].discard(key)
                        normal_load.pop((i, key), None)
                    elif h.num_contact_data:
                        fingers[i].add(key)
                        normal_load[i, key] = hz * sum(
                            abs(np.dot(points[j].impulse, points[j].normal))
                            for j in range(
                                h.contact_data_offset,
                                h.contact_data_offset + h.num_contact_data,
                            )
                        )
                        if other_c not in collider_paths:
                            collider_paths[other_c] = str(
                                PhysicsSchemaTools.intToSdfPath(other_c)
                            )
                    continue
                if other_c == floor_ids[rack[i]]:
                    loaded = any(
                        np.dot(points[j].impulse, points[j].impulse) > 0
                        for j in range(
                            h.contact_data_offset,
                            h.contact_data_offset + h.num_contact_data,
                        )
                    )
                    if h.type == ContactEventType.CONTACT_LOST or not loaded:
                        support[i].discard(own_c)
                    else:
                        support[i].add(own_c)
                if h.num_contact_data:
                    separation = min(
                        (
                            float(points[j].separation)
                            for j in range(
                                h.contact_data_offset,
                                h.contact_data_offset + h.num_contact_data,
                            )
                        ),
                    )
                    if separation < worst[i]:
                        worst[i] = separation
                        deepest_contact[i] = {
                            "own": str(PhysicsSchemaTools.intToSdfPath(own_c)),
                            "other": str(PhysicsSchemaTools.intToSdfPath(other_c)),
                            "step": world.current_time_step_index,
                        }

    subscription = get_physx_simulation_interface().subscribe_contact_report_events(
        contact
    )
    world.reset()
    tensor_paths = tubes._physics_view.prim_paths
    print(
        "Inventory tensor and USD order agree:",
        tensor_paths == list(tubes.prim_paths),
        flush=True,
    )
    order = np.array([tensor_paths.index(p) for p in tube_names])
    result = []
    for parity in range(1 if args.contact_slot else 2):
        active = np.array(
            [
                slot == args.contact_slot
                and (args.contact_rack is None or k == args.contact_rack)
                if args.contact_slot
                else (r + c) % 2 == parity
                for k, r, c, slot in SLOTS
            ]
        )
        start = cells.copy()
        start[active, 0] += args.release_x_um * 1e-6
        start[:, 2] = np.where(
            active & (args.grip_routes is None),
            mouth[rack] + 0.002,
            floor[rack] + 0.000017,
        )
        if args.isolated_target:
            # Keep the target seated in its original slot and park all bystanders outside the arm workspace.
            start[~active, 0] += 3.0
        for view, pos, orient in ((boxes, bp, bq), (lids, lp, lq)):
            view.set_world_poses(pos, orient)
            view.set_velocities(np.zeros((2, 6)))
        tubes.set_world_poses(
            start, np.tile([1.0, 0.0, 0.0, 0.0], (200, 1)), indices=order
        )
        tubes.set_velocities(np.zeros((200, 6)), indices=order)
        worst[:] = 0
        deepest_contact.clear()
        for contacts in support:
            contacts.clear()
        motion = None
        if args.grip_routes:
            i = int(np.flatnonzero(active)[0])

            neighbor_index = np.array(
                [
                    j
                    for j, (box, r, c, _) in enumerate(SLOTS)
                    if box == SLOTS[i][0]
                    and max(abs(r - SLOTS[i][1]), abs(c - SLOTS[i][2])) == 1
                ]
            )
            box_index = rack[i]
            neighbors = NeighborMotion(
                (start[neighbor_index] - bp[box_index]) @ rot0[box_index],
                cells_local[neighbor_index, 2] + corners[neighbor_index],
                np.array([SLOTS[j][3] for j in neighbor_index]),
            )

            def observe_neighbors(
                box_index=box_index, indices=order[neighbor_index], tracker=neighbors
            ):
                pos, _ = tubes.get_world_poses(indices=indices)
                centers, quats = boxes.get_world_poses()
                basis = Rotation.from_quat(quats[box_index, [1, 2, 3, 0]]).as_matrix()
                tracker.record((pos - centers[box_index]) @ basis)

            def sample(i=i):
                pos, orientation = tubes.get_world_poses(indices=order[i : i + 1])
                center, quats = boxes.get_world_poses()
                rot = Rotation.from_quat(quats[rack[i], [1, 2, 3, 0]]).as_matrix()
                rel = (pos[0] - center[rack[i]]) @ rot - cells_local[i]
                return {
                    "tube_z_m": float(pos[0, 2]),
                    "tube_world_xyz_m": pos[0].tolist(),
                    "tube_world_quat_wxyz": orientation[0].tolist(),
                    "slot_world_xyz_m": (
                        center[rack[i]] + rot @ cells_local[i]
                    ).tolist(),
                    "box_world_quat_wxyz": quats[rack[i]].tolist(),
                    "box_world_shift_mm": (
                        1000 * (center[rack[i]] - bp[rack[i]])
                    ).tolist(),
                    "tube_tip_slot_xy_mm": (1000 * rel[:2]).tolist(),
                    "tube_axis_in_slot": (
                        Rotation.from_quat(orientation[0, [1, 2, 3, 0]]).as_matrix()[
                            :, 2
                        ]
                        @ rot
                    ).tolist(),
                    "worst_separation_so_far_um": float(worst[i] * 1e6),
                    "deepest_contact_so_far": deepest_contact.get(i),
                    "pad_normal_load_N": {
                        name: float(
                            sum(
                                normal_load[i, key]
                                for key in fingers[i]
                                if key[2] == name
                                and "/InnerPad_" in collider_paths[key[1]]
                            )
                        )
                        for name in sorted(finger_ids.values())
                    },
                    "target_normal_load_N": {
                        name: float(
                            sum(
                                normal_load[i, key]
                                for key in fingers[i]
                                if key[2] == name
                            )
                        )
                        for name in sorted(finger_ids.values())
                    },
                    "bottom_over_mouth_m": float(rel[2] - corners[i]),
                    "contact_fingers": sorted({name for _, _, name in fingers[i]}),
                    "contact_pad_fingers": sorted(
                        {
                            name
                            for _, c, name in fingers[i]
                            if "/InnerPad_" in collider_paths[c]
                        }
                    ),
                    "target_touching_finger_shapes": sorted(
                        {collider_paths[c] for _, c, _ in fingers[i]}
                    ),
                }

            def target_contact():
                return any(
                    normal_load[i, key] > 0
                    and (not robot.padded_jaw or "/InnerPad_" in collider_paths[key[1]])
                    for key in fingers[i]
                )

            if args.jaw_diagnostic:
                # The same motor targets are measured once above the stock and once at the cap.
                ax = [arm.dof_names.index(n) for n in robot.arm_names]
                jaws = [
                    arm.dof_names.index(n)
                    for n in ("gripper", "gripper_joint1", "gripper_joint2")
                ]
                q = np.array(plan["pregrasp_joints"])[None]
                gap = robot.opening(plan["entry_gap_m"])
                arm.set_joint_positions(q, joint_indices=ax)
                arm.set_joint_position_targets(q, joint_indices=ax)
                arm.set_joint_positions(
                    np.array([[gap, gap / 2, -gap / 2]]), joint_indices=jaws
                )
                snapshots = []

                def snapshot(phase, snapshots=snapshots, jaws=jaws):
                    snapshots.append(
                        dict(
                            phase=phase,
                            meters=arm.get_joint_positions(joint_indices=jaws)[
                                0
                            ].tolist(),
                            finger_contacts=sorted(set(touching.values())),
                            **sample(),
                        )
                    )
                    (args.output / "jaw_feedback.json").write_text(
                        json.dumps(snapshots, indent=2) + "\n"
                    )

                for value, compensate in (
                    (gap, False),
                    (robot.opening(plan["closed_gap_m"]), False),
                    (robot.opening(plan["closed_gap_m"]), True),
                ):
                    if compensate:
                        gravity = arm.get_generalized_gravity_forces()
                        arm.set_joint_efforts(gravity)
                    set_width_target(arm, jaws, np.array([[value]]), robot.padded_jaw)
                    for _ in range(hz // 2):
                        world.step(render=False)
                    snapshot(
                        ("gravity compensated " if compensate else "free gap ")
                        + str(value)
                    )
                    snapshots[-1]["requested_m"] = value
                    snapshots[-1]["gravity_forces"] = (
                        arm.get_generalized_gravity_forces()[0].tolist()
                    )
                    snapshots[-1]["applied_target_m"] = float(
                        arm.get_applied_actions().joint_positions[0, jaws[0]]
                    )
                    (args.output / "jaw_feedback.json").write_text(
                        json.dumps(snapshots, indent=2) + "\n"
                    )
                set_width_target(arm, jaws, np.array([[gap]]), robot.padded_jaw)
                for q in plan["descent"]:
                    arm.set_joint_position_targets(np.array([q]), joint_indices=ax)
                    for _ in range(hz // 30):
                        world.step(render=False)
                set_width_target(
                    arm,
                    jaws,
                    np.array([[robot.opening(plan["closed_gap_m"])]]),
                    robot.padded_jaw,
                )
                for _ in range(hz // 2):
                    world.step(render=False)
                snapshot("engaged")
                return
            unintended.clear()
            insertion_agent = None
            if args.adaptive_insertion:
                from m2_insert_agent import WristInsertionAgent

                insertion_agent = WristInsertionAgent(
                    args.scene,
                    world,
                    i,
                    args.output,
                    args.overview_catalog,
                    args.bias_xy_mm,
                    args.light,
                )
            motion = cycle(
                world,
                arm,
                robot,
                plan,
                hz,
                sample,
                args.arm_gravity_control,
                args.lift_only,
                args.hold_seconds,
                None if args.isolated_target else observe_neighbors,
                args.stop_on_missed_pickup,
                insertion_agent,
                args.recover_grasp,
                target_contact=target_contact,
            )
            if insertion_agent is not None:
                insertion_agent.close()
            motion["unintended_finger_contacts"] = sorted(unintended)

            if not args.isolated_target:
                motion.update(neighbors.report(hz))
            motion["rack_inventory"] = (
                "isolated target control" if args.isolated_target else "200 tubes"
            )
            scanner_stop = motion.get("scanner_transfer", {}).get("reason")
            local_stop = (
                not motion["cleared_mouth_while_gripped"]
                or motion.get("insertion_agent", {}).get("outcome") == "blocked"
            )
            if not args.lift_only and (scanner_stop or (args.stop_on_missed_pickup and local_stop)):
                failed = {
                    "rack": SLOTS[i][0],
                    "slot": SLOTS[i][3],
                    "trajectory_tested": True,
                    "placement_tested": False,
                    "minimum_separation_um": float(worst[i] * 1e6),
                    "deepest_contact": deepest_contact.get(i),
                    "cycle_pass": False,
                    "jaw_cycle": motion,
                    "reason": scanner_stop or motion.get("insertion_agent", {}).get("reason")
                    or motion.get("pickup_agent", {}).get(
                        "reason",
                        "Target did not clear the mouth under sustained opposed pad contact",
                    ),
                }
                (args.output / "contact.json").write_text(
                    json.dumps([failed], indent=2) + "\n"
                )
                return
            if args.lift_only:
                result.append(
                    {
                        "rack": SLOTS[i][0],
                        "slot": SLOTS[i][3],
                        "jaw_cycle": motion,
                        (
                            "isolated_pick_lift_pass"
                            if args.isolated_target
                            else "local_pick_lift_pass"
                        ): motion["cleared_mouth_while_gripped"]
                        and not unintended
                        and not neighbors.cleared,
                    }
                )
                (args.output / "lift.json").write_text(
                    json.dumps(result, indent=2) + "\n"
                )
                return
        # Track final seating independently of any earlier native overlap.
        # The first lane retains the original strict CCD acceptance.
        rest = np.zeros((2, 200), int)
        low = np.full((2, 200, 6), np.inf)
        high = -low.copy()
        total_steps = round((0.85 + args.settling_extension_seconds) * hz)
        for step in range(total_steps):
            if step == total_steps - (round(0.6 * hz) + 1):
                low.fill(np.inf)
                high.fill(-np.inf)
            world.step(render=False)
            pos, quat = tubes.get_world_poses(indices=order)
            center, orientation = boxes.get_world_poses()
            rot = Rotation.from_quat(orientation[:, [1, 2, 3, 0]]).as_matrix()[rack]
            rel = np.einsum("ni,nij->nj", pos - center[rack], rot) - cells_local
            if motion:
                neighbors.record(rel[neighbor_index] + cells_local[neighbor_index])
            axis_world = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()[:, :, 2]
            axis = np.einsum("ni,nij->nj", axis_world, rot)
            # Compare both ends of the straight shaft against the two signed
            # inner faces. At the outer rows the shell sits farther out than a divider.
            slope = axis[:, :2] / axis[:, 2, None]
            at_mouth = rel[:, :2] + (corners - rel[:, 2])[:, None] * slope
            at_foot = rel[:, :2] + 0.0061 * axis[:, :2]
            projected_radius = radius * np.sqrt(1 + slope * slope)
            lo = np.minimum(at_mouth, at_foot) - projected_radius
            hi = np.maximum(at_mouth, at_foot) + projected_radius
            nominal_margin = nominal_half - np.maximum(-lo, hi).max(1)
            wall_margin = np.minimum(lo - inner_lo, inner_hi - hi).min(1)
            inside = (axis[:, 2] > 0) & (nominal_margin >= 0)
            inside_cad = (axis[:, 2] > 0) & (wall_margin >= 0)
            clearance = rel[:, 2] - fz
            supported = (
                (clearance >= 0)
                & (clearance <= 0.0000475)
                & np.array([bool(x) for x in support])
            )
            eligible = np.stack(
                (inside & supported & (worst >= 0), inside_cad & supported)
            )
            both = np.column_stack((rel, rel + 0.0436 * axis))
            low = np.where(eligible[..., None], np.minimum(low, both), np.inf)
            high = np.where(eligible[..., None], np.maximum(high, both), -np.inf)
            rest = np.where(eligible, rest + 1, 0)
            accepted = (rest >= round(0.6 * hz) + 1) & (
                np.linalg.norm((high - low).reshape(2, 200, 2, 3), axis=3).max(2)
                < 0.0000475
            )
        for i in np.flatnonzero(active):
            result.append(
                {
                    "rack": SLOTS[i][0],
                    "slot": SLOTS[i][3],
                    "release_x_um": args.release_x_um,
                    "floor_contact": bool(support[i]),
                    "inside": bool(inside[i]),
                    "inside_actual_walls": bool(inside_cad[i]),
                    "minimum_separation_um": worst[i] * 1e6,
                    "deepest_contact": deepest_contact.get(i),
                    "floor_clearance_um": clearance[i] * 1e6,
                    "seating_observation_s": total_steps / hz,
                    "continuous_eligible_s": max(0, int(rest[0, i]) - 1) / hz,
                    "dense_release_pass": bool(accepted[0, i]),
                    "supported_in_slot_s": max(0, int(rest[1, i]) - 1) / hz,
                    "stable_in_addressed_slot": bool(accepted[1, i]),
                    "final_shaft_to_slot_margin_um": float(1e6 * wall_margin[i]),
                    "final_shaft_to_nominal_margin_um": float(1e6 * nominal_margin[i]),
                    "final_tube_tilt_deg": float(
                        np.rad2deg(np.arctan2(np.linalg.norm(axis[i, :2]), axis[i, 2]))
                    ),
                }
            )
            if motion:
                motion.update(neighbors.report(hz))
                result[-1]["jaw_cycle"] = motion
                result[-1]["placement_tested"] = True
                result[-1]["released"] = not bool(fingers[i])
                completed = (
                    not fingers[i]
                    and motion["cleared_mouth_while_gripped"]
                    and motion["grip_retained_until_release"]
                    and not motion["unintended_finger_contacts"]
                    and not neighbors.cleared
                )
                result[-1]["cycle_pass"] = bool(accepted[0, i] and completed)
                result[-1]["stable_grasp_return_to_actual_slot"] = bool(
                    accepted[1, i] and completed
                )
        (args.output / "contact.json").write_text(json.dumps(result, indent=2) + "\n")
        print("completed physical release wave", parity, flush=True)
    del subscription


if __name__ == "__main__":
    from m2_run import execute

    execute(run, contact=True)
