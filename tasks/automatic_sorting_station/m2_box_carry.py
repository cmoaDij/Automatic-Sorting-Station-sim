"""Verify the loaded yellow box using CUDA PhysX on the registered M2 fixture."""

import argparse
from collections import deque
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from m2_layout import ROOT
from m2_physics import CONTROL_HZ, PHYSICS_HZ, GpuCapacityMonitor, configure_gpu_contacts, prepare_colliders

BOX = ROOT + "/Box_B"
LID = BOX + "Lid"
DOCK = ROOT + "/Rack_B/Dock/Surface"
PLATE = ROOT + "/PerforatedPlate"
ARMS = (ROOT + "/Robot", ROOT + "/RobotOpposite")
FINGERS = tuple(arm + f"/gripper_link{i}" for arm in ARMS for i in (1, 2))


def closed_lid(stage):
    from motion import pose

    spare = ROOT + "/SpareBox"
    return pose(stage, BOX) @ np.linalg.solve(pose(stage, spare), pose(stage, spare + "Lid"))


def frame(position, orientation):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(orientation, scalar_first=True).as_matrix()
    result[:3, 3] = position
    return result


def equilibrium_support(start, end, seconds, weight):
    """Recover the external vertical reaction over an observed settling window."""
    return weight + (end["cargo_momentum_z_kg_m_s"] - start["cargo_momentum_z_kg_m_s"]) / seconds


def carry(world, stage, plan, options, args, report, observation, box_pose, loads, arms, cuda, load_n,
          capacity, started):
    import torch

    from m2_jaw import smooth_fraction
    from m2_demonstration import joint_sample, save as save_demonstration
    from motion import MotionError, apply, pose
    from piper_eaik import AnalyticPiper
    from pxr import UsdGeom
    from simulation.config import ARM_RAMP_TIME_S, ramped_path_times
    from simulation.cooperative import GRIP_FORCE_N
    from simulation.results import write_json

    models = [AnalyticPiper(stage, path) for path in ARMS]
    hz = options.physics_hz
    rate = CONTROL_HZ
    ticks = hz // rate
    axes = [[arm.dof_names.index("joint" + str(i)) for i in range(1, 7)] for arm in arms]
    jaws = [[arm.dof_names.index(name) for name in ("gripper", "gripper_joint1", "gripper_joint2")]
            for arm in arms]
    dofs = [a + j for a, j in zip(axes, jaws, strict=True)]
    orientations = np.array([row["rotation"] for row in plan["arms"]])
    direction = np.array([row["direction"] for row in plan["arms"]])
    pads = np.array([row["pad"] for row in plan["arms"]])
    reference = box_pose()
    authored_box = pose(stage, BOX)
    center_in_box = apply(np.linalg.inv(authored_box), np.asarray(plan["start_center_m"]))
    reference_center = apply(reference, center_in_box)
    plate = UsdGeom.Mesh.Get(stage, BOX + "/HandlingCollisions/Plate")
    plate_in_box = np.linalg.solve(authored_box, pose(stage, plate.GetPath()))
    plate_points = apply(plate_in_box, np.asarray(plate.GetPointsAttr().Get()))
    dock = stage.GetPrimAtPath(DOCK)
    dock_top = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(dock).ComputeAlignedRange().GetMax()[2]
    drift = reference[:3, 3] - np.array(report["authored_box_xyz_m"])
    contact = np.array([row["contact"] for row in plan["arms"]]) + drift
    inset = np.full(2, -.007)
    height_trim = np.zeros(2)
    yaw_trim = np.zeros(2)
    roll = 0.
    pressure = deque(maxlen=6)
    support = deque(maxlen=6)
    trace = []
    demo = []
    command_step = 0
    report["phases"] = []
    report["carry_plan"] = str(options.carry_plan.resolve())
    report["status"] = "started"
    report["grip_target_per_hand_N"] = GRIP_FORCE_N
    phase = "ready"
    timing = report["timing_s"]
    timing["motion_physics"] = 0.

    def save(name):
        nonlocal phase
        phase = name
        row = {"phase": name, "simulation_s": world.current_time, "elapsed_wall_s": time.perf_counter() - started,
               **observation()}
        report["phases"].append(row)
        print(name, row, flush=True)
        write_json(args.output / "report.json", report)

    current = [arm.get_joint_positions(joint_indices=ax)[0].cpu().numpy() for arm, ax in zip(arms, axes, strict=True)]

    def drive(shift, feedback=True):
        nonlocal current, roll, command_step
        actual = box_pose()
        observed_shift = apply(actual, center_in_box) - reference_center
        tilt = Rotation.from_matrix(actual[:3, :3] @ reference[:3, :3].T).as_rotvec()
        if feedback and pressure:
            finger_load = np.mean(pressure, axis=0)
            # Keep the sub-millimetre accumulated drive corrections in the
            # same precision as the Cartesian targets passed to IK.
            hand_load = finger_load.sum(axis=1).astype(np.float64)
            gain = 20 / rate
            inset[:] = np.clip(inset + gain * np.clip((GRIP_FORCE_N - hand_load) * .000011, -.000095, .000095),
                               -.008, .006)
            if min(hand_load) > 2.0:
                imbalance = finger_load[:, 0] - finger_load[:, 1]
                yaw_trim[:] = np.clip(yaw_trim + gain * np.clip((-8 * tilt[2] - imbalance) * .00024, -.0013, .0013),
                                      -.035, .035)
            height_target = direction[:, 1] * tilt[0] * .0645
            height_trim[:] = .84 * height_trim + .16 * np.clip(height_target, -.004, .004)
            roll = .96 * roll + .04 * np.clip(-tilt[1] * .65, -.055, .055)
        previous = np.array(current)
        settling = observed_shift if phase == "squeeze" else np.zeros(3)
        targets = []
        for i, model in enumerate(models):
            rotation = Rotation.from_euler("yz", [roll, yaw_trim[i]]).as_matrix() @ orientations[i]
            point = (contact[i] + direction[i] * inset[i] + (orientations[i] - rotation) @ pads[i]
                     + shift + settling + [0., 0., height_trim[i]])
            targets.append(model.solve(point, rotation, current[i]))
        current = np.array(targets)
        for i, arm in enumerate(arms):
            arm.set_joint_position_targets(cuda(current[i:i + 1]), joint_indices=axes[i])
            arm.set_joint_velocity_targets(cuda((current[i:i + 1] - previous[i:i + 1]) * rate),
                                           joint_indices=axes[i])
            gravity = arm.get_generalized_gravity_forces(joint_indices=dofs[i])
            limits = arm.get_max_efforts(joint_indices=dofs[i])
            arm.set_joint_efforts(torch.clamp(gravity, -limits, limits), joint_indices=dofs[i])
        if options.record_demo:
            samples = [joint_sample(arm, ax, jaw, model.closed_gap, velocity_targets=True)
                       for arm, ax, jaw, model in zip(arms, axes, jaws, models, strict=True)]
            observed, targets = zip(*samples, strict=True)
            demo.append((world.current_time_step_index, len(report["phases"]) - 1,
                         torch.stack(observed), torch.stack(targets)))
        physics_started = time.perf_counter()
        for _ in range(ticks):
            world.step(render=False)
        timing["motion_physics"] += time.perf_counter() - physics_started
        capacity.sample()
        forces = loads()
        pressure.append(np.abs(forces[2:, 1]).reshape(2, 2))
        support.append(forces[:2, 2])
        if phase in ("lift", "carry", "lower"):
            slip = observed_shift - shift
            if np.linalg.norm(slip) > .013 or np.linalg.norm(tilt) > .13:
                raise MotionError(f"Grip lost the planned load pose. Slip {np.linalg.norm(slip) * 1000:.2f} mm.")
        command_step += 1
        if command_step % (rate // 5) == 0:
            sample = {"phase": phase, "simulation_s": world.current_time, **observation()}
            joints = [arm.get_joint_positions(joint_indices=ax)[0].cpu().numpy()
                      for arm, ax in zip(arms, axes, strict=True)]
            estimated_pads = [(model.flange(q) @ np.r_[pad, 1.])[:3].tolist()
                              for model, q, pad in zip(models, joints, pads, strict=True)]
            sample["model_pad_world_m"] = estimated_pads
            sample["grip_inset_mm"] = (inset * 1000).tolist()
            trace.append(sample)
            write_json(args.output / "progress.json", sample)
            if sample["retained_tubes"] != 53:
                raise MotionError(f"{sample['retained_tubes']} of 53 vials remain in the expected box cells.")
        if np.mean(pressure, axis=0).sum(axis=1).max() > 19.0:
            raise MotionError("The grip exceeded the cooperative controller's 19 N limit.")

    zero = np.zeros(3)

    def move(start, stop, speed, feedback=True):
        distance = np.linalg.norm(stop - start)
        for value in ramped_path_times(distance / speed, 1 / rate, ARM_RAMP_TIME_S)[1:]:
            drive(start + (stop - start) * (value / (distance / speed)), feedback)

    try:
        save("ready")
        for _ in range(rate // 6):
            drive(zero, feedback=False)
        save("squeeze")
        for tick in range(1, rate + 1):
            inset[:] = -.007 + .0067 * smooth_fraction(tick / rate)
            drive(zero, feedback=False)
        for _ in range(3 * rate):
            drive(zero)
            measured = np.mean(pressure, axis=0).sum(axis=1)
            if min(measured) > .9 * GRIP_FORCE_N and max(measured) < 13.5:
                break
        else:
            raise MotionError(f"Opposed grip did not settle at the box side walls. Loads {measured.round(2)} N.")
        if options.reseat:
            save("reseat_on_dock")
            clearance = max(0., drift[2])
            for _ in range(int(np.ceil((clearance + .004) / .00010))):
                if np.mean(support, axis=0)[0] > .75:
                    break
                zero[2] -= .00010
                drive(zero)
            else:
                raise MotionError("The grippers could not establish vertical contact at the original dock.")
            report["dock_support_before_lift_N"] = float(np.mean(support, axis=0)[0])
        save("lift")
        lifted = np.array([0., 0., plan["lift_m"]])
        # Preserve the established squeeze through extraction and transfer.
        # Changing grip targets over the dock caused slip and lid rotation.
        move(zero, lifted, .012, feedback=False)
        for _ in range(rate // 4):
            drive(lifted, feedback=False)
        clear = observation()
        report["measured_lift_mm"] = 1000 * (clear["box_world_xyz_m"][2] - reference[2, 3])
        clearance = float(apply(box_pose(), plate_points)[:, 2].min() - dock_top)
        report["minimum_clearance_above_dock_mm"] = 1000 * clearance
        if (report["measured_lift_mm"] < (plan["lift_m"] - .013) * 1000
                or clearance <= 0
                or np.mean(support, axis=0)[0] > .20
                or min(clear["hand_normal_load_N"]) <= 0
                or sum(clear["hand_vertical_support_N"]) < .8 * load_n
                or clear["retained_tubes"] != report["initial_inventory"]):
            raise MotionError("The load did not clear its original support.")
        save("lift_verified")
        if args.lift_only:
            report["status"] = "lift_verified"
            return
        save("carry")
        above = lifted + [0., plan["target_dy_m"], 0.]
        move(lifted, above, .040, feedback=False)
        save("lower")
        touchdown = above.copy()
        touchdown[2] = plan["target_dz_m"] + .006
        move(above, touchdown, .030, feedback=False)
        while touchdown[2] >= plan["target_dz_m"] - .004:
            if np.mean(support, axis=0)[1] > .75:
                break
            touchdown[2] -= .00014
            drive(touchdown, feedback=False)
        else:
            raise MotionError("The platform did not take the box load at the checked destination.")
        report["platform_support_before_release_N"] = float(np.mean(support, axis=0)[1])
        save("release")
        pressed = inset.copy()
        for fraction in np.linspace(0., 1., rate // 2 + 1)[1:]:
            blend = smooth_fraction(fraction)
            inset[:] = pressed * (1 - blend) - .012 * blend
            drive(touchdown, feedback=False)
        save("withdrawn")
        rest = []
        for tick in range(rate * 2 // 3):
            drive(touchdown, feedback=False)
            if tick % (rate // 30) == 0:
                rest.append(observation())
        terminal = rest[-1]
        reaction = equilibrium_support(rest[0], terminal, (len(rest) - 1) / 30, load_n)
        report["seating"] = {
            "observed_s": len(rest) / 30, "retained_tubes": terminal["retained_tubes"],
            "minimum_platform_support_N": min(s["target_support_N"] for s in rest),
            "maximum_dock_support_N": max(s["source_support_N"] for s in rest),
            "maximum_hand_normal_load_N": max(max(s["hand_normal_load_N"]) for s in rest),
            "raw_gpu_platform_support_N": float(np.mean([s["target_support_N"] for s in rest])),
            "platform_support_N": reaction,
            "expected_weight_N": load_n, "final_lid_rotation_deg": terminal["lid_rotation_from_prepared_deg"],
            "final_displacement_mm": ((box_pose()[:3, 3] - reference[:3, 3]) * 1000).tolist(),
        }
        seat = report["seating"]
        if (not all(s["retained_tubes"] == 53 for s in rest) or abs(reaction - load_n) > .2 * load_n
                or seat["minimum_platform_support_N"] <= 0
                or seat["maximum_dock_support_N"] > .20 or seat["maximum_hand_normal_load_N"] > .18
                or seat["final_lid_rotation_deg"] > 2.0
                or abs(seat["final_displacement_mm"][1] - plan["target_dy_m"] * 1000) > 9):
            raise MotionError("Placement did not satisfy the loaded-box release checks.")
        if options.record_demo:
            save_demonstration(args.output / "demonstration.npz", demo, hz)
            report["demonstration"] = {
                "file": "demonstration.npz", "samples": len(demo), "arm_order": list(ARMS),
                "arm_joint_order": models[0].arm_names,
                "observation": ["joint_position_rad", "joint_velocity_rad_s", "jaw_width_m"],
                "action": ["joint_position_target_rad", "joint_velocity_target_rad_s", "jaw_width_target_m"],
            }
        report["status"] = "placed_verified"
        save("verified")
    except MotionError as error:
        report.update(status="blocked", reason=str(error), terminal=observation())
        raise
    finally:
        timing["total"] = time.perf_counter() - started
        write_json(args.output / "report.json", report)
        write_json(args.output / "carry_trace.json", trace)


def run(args, options):
    started = time.perf_counter()

    import carb.settings
    import torch
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.stage import open_stage
    from omni.physx.bindings._physx import SETTING_COLLISION_APPROXIMATE_CYLINDERS
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    from cooperative_scene import set_local
    from m2_layout import SLOTS, positions
    from motion import MotionError, pose
    from simulation.results import write_json

    if not open_stage(str(args.scene.resolve())):
        raise OSError(args.scene)
    hz = options.physics_hz
    stage_seed = options.stage_seed or (options.carry_plan is not None and not options.legacy_colliders)
    SimulationManager.enable_fabric(True)
    settings = carb.settings.get_settings()
    settings.set_bool("/physics/fabricUpdateTransformations", True)
    if options.convex_cylinders:
        settings.set_bool(SETTING_COLLISION_APPROXIMATE_CYLINDERS, True)
    world = World(physics_dt=1 / hz, rendering_dt=1 / 30, stage_units_in_meters=1,
                  physics_prim_path="/World/Physics", set_defaults=False,
                  backend="torch", device="cuda:0")
    stage = world.stage
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.GetPrimAtPath("/World/SDGS").SetActive(False)
    if options.cap_hull:
        # The scanned grip pieces represent the same outer cap as the parent
        # mesh. Box handling never grips a cap. Keep one convex contact hull
        # per cap for this GPU stability comparison.
        for vial in stage.GetPrimAtPath("/World/Tubes").GetChildren():
            cap = vial.GetChild("Cap")
            UsdPhysics.CollisionAPI(cap).GetCollisionEnabledAttr().Set(True)
            for part in cap.GetChildren():
                if part.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Set(False)
    if options.empty:
        for vial in stage.GetPrimAtPath("/World/Tubes").GetChildren():
            if vial.GetName().startswith("Rack_B_"):
                vial.SetActive(False)
    collider_record = {} if options.legacy_colliders else prepare_colliders(stage)
    seated_lid = closed_lid(stage)
    if options.authored_lid:
        seated_lid = pose(stage, LID)
    else:
        set_local(stage, LID, np.linalg.solve(pose(stage, ROOT), seated_lid))
    if options.seated_hinge:
        # Both hinges share the same body-local pivot. Use the closed spare's
        # zero-angle convention for the already closed yellow lid.
        hinge = stage.GetPrimAtPath(BOX + "Hinge")
        spare = stage.GetPrimAtPath(ROOT + "/SpareBoxHinge")
        for name in ("localPos0", "localPos1", "localRot0", "localRot1", "lowerLimit", "upperLimit"):
            hinge.GetAttribute(f"physics:{name}").Set(spare.GetAttribute(f"physics:{name}").Get())
    api = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
    configure_gpu_contacts(api, options.solver)
    dock_offset_mm = options.dock_contact_offset_mm
    if dock_offset_mm is None and not options.legacy_colliders:
        dock_offset_mm = .1
    if dock_offset_mm is not None:
        contact = PhysxSchema.PhysxCollisionAPI(stage.GetPrimAtPath(DOCK))
        contact.GetContactOffsetAttr().Set(dock_offset_mm / 1000)
        collider_record["dock_contact_offset_mm"] = dock_offset_mm
    if options.external_forces:
        api.CreateEnableExternalForcesEveryIterationAttr(True)
    if options.velocity_iterations:
        for prim in stage.Traverse():
            physics = PhysxSchema.PhysxRigidBodyAPI(prim)
            if physics:
                physics.CreateSolverVelocityIterationCountAttr(options.velocity_iterations)
                physics.CreateEnableCCDAttr(False)

    filter_paths = [DOCK, PLATE, *(() if options.settle_only else FINGERS)]
    payload, lid = exterior = [
        world.scene.add(RigidPrim(path, name=name, reset_xform_properties=False, track_contact_forces=True,
                                  contact_filter_prim_paths_expr=filter_paths, max_contact_count=512))
        for path, name in ((BOX, "yellow_box"), (LID, "yellow_lid"))
    ]
    stock_pattern = "/World/Tubes/Rack_A_.*" if options.empty else "/World/Tubes/Rack_.*"
    tubes = world.scene.add(RigidPrim(stock_pattern, name="inventory", reset_xform_properties=False))
    other = world.scene.add(RigidPrim(
        [ROOT + "/" + p for p in ("Box_A", "Box_ALid", "SpareBox", "SpareBoxLid")],
        name="other_boxes", reset_xform_properties=False,
    ))
    carry_plan = json.loads(options.carry_plan.read_text()) if options.carry_plan else None
    if carry_plan and Path(carry_plan["scene"]) != args.scene.resolve():
        raise ValueError("The carry plan must match the selected scene.")
    arms = [world.scene.add(Articulation(p, name=f"carry_arm_{i}", reset_xform_properties=False))
            for i, p in enumerate(ARMS)] if options.carry_plan else []
    if options.settle_only:
        for path in ARMS:
            stage.GetPrimAtPath(path).SetActive(False)
    probe = None
    if options.gravity_probe:
        sphere = UsdGeom.Sphere.Define(stage, "/World/GravityProbe")
        sphere.CreateRadiusAttr(.02)
        sphere.AddTranslateOp().Set(Gf.Vec3d(.85, .85, 1.5))
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(sphere.GetPrim())
        UsdPhysics.MassAPI.Apply(sphere.GetPrim()).CreateMassAttr(.1)
        probe = world.scene.add(RigidPrim("/World/GravityProbe", name="gravity_probe", reset_xform_properties=False))
    initial_poses = {str(p.GetPath()): pose(stage, p.GetPath())
                     for p in stage.GetPrimAtPath("/World/Tubes").GetChildren()}
    initial_poses.update({p: pose(stage, p) for p in
                          (BOX, LID, *(ROOT + "/" + s for s in ("Box_A", "Box_ALid", "SpareBox", "SpareBoxLid")))})
    box_initial = pose(stage, BOX)
    support_filter = 0
    support_path = DOCK
    cargo_shift = np.array([0., 0., options.dock_clearance_mm / 1000])
    if options.platform_plan:
        plan = json.loads(options.platform_plan.read_text())
        if Path(plan["scene"]) != args.scene.resolve():
            raise ValueError("The support checkpoint must match the selected scene.")
        cargo_shift = np.array([0., plan["target_dy_m"], plan["target_dz_m"] + .002])
        support_filter, support_path = 1, PLATE
    lid_in_box = np.linalg.solve(box_initial, seated_lid)
    cells = positions(stage)
    bottom = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(
        stage.GetPrimAtPath(BOX + "/HandlingCollisions/Plate")).ComputeAlignedRange().GetMin()[2] - box_initial[2, 3]
    box_cells = {f"Rack_B_R{row + 1:02d}_C{col + 1:02d}": np.linalg.solve(box_initial, np.r_[cell, 1])[:3]
                 for (rack, row, col, _), cell in zip(SLOTS, cells, strict=True) if rack == "B"}
    if stage_seed:
        for path, transform in initial_poses.items():
            if path in (BOX, LID) or path.startswith("/World/Tubes/Rack_B_"):
                moved = transform.copy()
                moved[:3, 3] += cargo_shift
                parent = stage.GetPrimAtPath(path).GetParent().GetPath()
                set_local(stage, path, np.linalg.solve(pose(stage, parent), moved))
    world.reset()
    settings.set_bool("/physics/updateToUsd", False)
    sim = SimulationManager.get_physics_sim_view()
    paths = tubes._physics_view.prim_paths
    indices = [i for i, path in enumerate(paths) if path.rsplit("/", 1)[-1] in box_cells]
    cell_centers = np.array([box_cells[paths[i].rsplit("/", 1)[-1]] for i in indices])
    tube_ids = torch.tensor(indices, device="cuda:0")
    if not sim or not payload.get_world_poses()[0].is_cuda or not api.GetEnableGPUDynamicsAttr().Get():
        raise RuntimeError("The station did not start with CUDA physics tensors and GPU dynamics.")
    expected = 0 if options.empty else 53
    if (len(paths), len(indices)) != (62 + expected, expected):
        raise ValueError(f"Expected {62 + expected} authored vials with {expected} in yellow, got {len(paths)}/{len(indices)}.")
    capacity = GpuCapacityMonitor(stage)
    box_mass, lid_mass = (view.get_masses().flatten()[0] for view in (payload, lid))
    total_mass = float(box_mass + lid_mass)
    if expected:
        vial_masses = tubes.get_masses(tube_ids).flatten()
        total_mass += float(vial_masses.sum())
    load_n = total_mass * abs(sim.get_gravity()[2])

    def cuda(values):
        return torch.as_tensor(values, dtype=torch.float32, device="cuda:0")

    for view in (() if stage_seed else (payload, lid, tubes, other)):
        matrices = np.array([initial_poses[path] for path in view._physics_view.prim_paths])
        for i, path in enumerate(view._physics_view.prim_paths):
            if path in (BOX, LID) or path.startswith("/World/Tubes/Rack_B_"):
                matrices[i, :3, 3] += cargo_shift
        rot = Rotation.from_matrix(matrices[:, :3, :3]).as_quat(scalar_first=True)
        view.set_world_poses(cuda(matrices[:, :3, 3]), cuda(rot))
        view.set_velocities(torch.zeros((len(matrices), 6), device="cuda:0"))
    arm_commands = []
    if arms:
        from box_grip_plan import GAP_M
        from m2_jaw import set_width_target
        from piper_eaik import AnalyticPiper

        rows = carry_plan["arms"]
        for arm, path, row in zip(arms, ARMS, rows, strict=True):
            axes = [arm.dof_names.index("joint" + str(i)) for i in range(1, 7)]
            jaw = [arm.dof_names.index(n) for n in ("gripper", "gripper_joint1", "gripper_joint2")]
            model = AnalyticPiper(stage, path)
            q = cuda([row["start"]])
            arm.set_joint_positions(q, joint_indices=axes)
            arm.set_joint_position_targets(q, joint_indices=axes)
            arm.set_joint_positions(cuda([[GAP_M, GAP_M / 2, -GAP_M / 2]]), joint_indices=jaw)
            arm.set_joint_velocities(torch.zeros((1, 9), device="cuda:0"), joint_indices=axes + jaw)
            set_width_target(arm, jaw, cuda([[GAP_M]]), model.padded_jaw)
            arm_commands.append((arm, axes + jaw, arm.get_max_efforts(joint_indices=axes + jaw)))

    def rigid(view):
        xyz, rot = view.get_world_poses()
        return frame(xyz[0].cpu().numpy(), rot[0].cpu().numpy())

    def forces():
        return sum(view.get_contact_force_matrix(dt=1 / hz)[0].cpu().numpy() for view in exterior)

    def friction_loads(view):
        tangents, _, counts, starts = (
            tensor.cpu().numpy() for tensor in view.get_friction_data(dt=1 / hz)
        )
        return np.array([tangents[start:start + size].sum(0)
                         for start, size in zip(starts[0], counts[0], strict=True)])

    def exterior_contacts():
        rows = {}
        for body, view in zip((BOX, LID), exterior, strict=True):
            normal = view.get_contact_force_matrix(dt=1 / hz)[0].cpu().numpy()
            impulses, points, normals, gaps, counts, starts = (
                tensor.cpu().numpy() for tensor in view.get_contact_force_data(dt=1 / hz)
            )
            friction = friction_loads(view)
            pairs = {}
            for j, path in enumerate(filter_paths):
                start, count = starts[0, j], counts[0, j]
                part = slice(start, start + count)
                detail_normal = (impulses[part] * normals[part]).sum(axis=0)
                row = {"normal_N": normal[j].tolist(), "points": int(count),
                       "summed_point_normal_N": detail_normal.tolist(), "friction_N": friction[j].tolist()}
                if count:
                    closest = start + np.argmin(gaps[start:start + count])
                    point_data = np.column_stack((points[part], normals[part], gaps[part], impulses[part]))
                    unique = np.unique(point_data, axis=0)
                    row.update(deepest_gap_mm=float(gaps[closest, 0]) * 1000,
                               point_world_m=points[closest].tolist(), point_normal=normals[closest].tolist(),
                               identical_point_rows=int(count - len(unique)),
                               unique_point_normal_N=(unique[:, 3:6] * unique[:, -1:]).sum(axis=0).tolist())
                pairs[path] = row
            rows[body] = pairs
        return rows

    def observation():
        box = rigid(payload)
        box_velocity = payload.get_linear_velocities()[0]
        momentum = box_mass * box_velocity[2] + lid_mass * lid.get_linear_velocities()[0, 2]
        retained = 0
        max_shift = 0.
        if expected:
            xyz, _ = tubes.get_world_poses(indices=tube_ids)
            momentum += vial_masses @ tubes.get_linear_velocities(indices=tube_ids)[:, 2]
            local = (xyz.cpu().numpy() - box[:3, 3]) @ box[:3, :3]
            delta = local - cell_centers
            half_pitch = np.linalg.norm(cells[1] - cells[0]) / 2
            inside = (np.abs(delta[:, :2]).max(axis=1) < half_pitch) & (delta[:, 2] < 0) & (local[:, 2] >= bottom)
            retained = int(inside.sum())
            max_shift = float(np.max(np.abs(delta[:, :2])) * 1000)
        rel = np.linalg.solve(box, rigid(lid))
        contacts = exterior_contacts()
        load = np.array([[row[path]["normal_N"] for path in filter_paths]
                         for row in contacts.values()]).sum(axis=0)
        friction = np.array([[row[path]["friction_N"] for path in filter_paths]
                             for row in contacts.values()]).sum(axis=0)
        hand_normal = np.abs(load[2:, 1]).reshape(2, 2).sum(axis=1) if arms else np.zeros(2)
        hand_vertical = (load[2:, 2] + friction[2:, 2]).reshape(2, 2).sum(axis=1) if arms else np.zeros(2)
        return {
            "box_world_xyz_m": box[:3, 3].tolist(),
            "box_world_quat_wxyz": Rotation.from_matrix(box[:3, :3]).as_quat(scalar_first=True).tolist(),
            "box_linear_velocity_m_s": box_velocity.cpu().tolist(),
            "cargo_momentum_z_kg_m_s": float(momentum),
            "source_support_N": float(load[0, 2]),
            "target_support_N": float(load[1, 2]),
            "source_vertical_friction_N": float(friction[0, 2]),
            "target_vertical_friction_N": float(friction[1, 2]),
            "hand_normal_load_N": hand_normal.tolist(),
            "hand_vertical_support_N": hand_vertical.tolist(),
            "lid_rotation_from_prepared_deg": float(Rotation.from_matrix(
                rel[:3, :3] @ lid_in_box[:3, :3].T).magnitude() * 180 / np.pi),
            "retained_tubes": retained,
            "max_vial_xy_shift_from_slot_mm": max_shift,
            "exterior_contact_by_body": contacts,
        }

    start = time.perf_counter()
    settle_trace = [{"step": 0, **observation()}]
    if probe:
        settle_trace[-1]["gravity_probe_z_m"] = float(probe.get_world_poses()[0][0, 2])
    settle_support = []
    end = hz + hz // 2
    for step in range(1, end + 1):
        if arm_commands and step % (hz // CONTROL_HZ) == 1:
            for arm, dofs, limits in arm_commands:
                gravity = arm.get_generalized_gravity_forces(joint_indices=dofs)
                arm.set_joint_efforts(torch.clamp(gravity, -limits, limits), joint_indices=dofs)
        world.step(render=False)
        capacity.sample()
        if step > hz:
            settle_support.append(float(forces()[support_filter, 2]))
        if step in (1, 2, 4, 8, 16, 32, 64, hz // 3, hz, end):
            settle_trace.append({"step": step, **observation()})
            if probe:
                settle_trace[-1]["gravity_probe_z_m"] = float(probe.get_world_poses()[0][0, 2])
            if settle_trace[-1]["retained_tubes"] < expected:
                break
    report = {
        "scene": str(args.scene.resolve()), "backend": "Isaac Sim PhysX GPU",
        "gpu": torch.cuda.get_device_name(), "physics_hz": hz, "control_hz": CONTROL_HZ,
        "gpu_buffers": capacity.buffers, "colliders": collider_record, "expected_weight_N": load_n,
        "scene_ccd": api.GetEnableCCDAttr().Get(), "stock": len(paths),
        "payload": BOX, "source_support": DOCK, "target_support": PLATE,
        "initial_inventory": len(indices), "initial": settle_trace[-1],
        "settle_trace": settle_trace, "authored_open_lid": options.authored_lid,
        "cap_contact_model": "single CAD cap hull" if options.cap_hull else "authored cap pieces",
        "convex_cylinders": options.convex_cylinders,
        "solver": options.solver,
        "velocity_iterations_override": options.velocity_iterations,
        "dock_clearance_mm": options.dock_clearance_mm,
        "actual_physics_dt_s": world.get_physics_dt(),
        "actual_gravity_m_s2": list(sim.get_gravity()),
        "box_disable_gravity": bool(payload._physics_view.get_disable_gravities().flatten()[0]),
        "box_disable_simulation": bool(payload._physics_view.get_disable_simulations().flatten()[0]),
        "external_forces_every_iteration": options.external_forces,
        "hinge_reference": "closed zero angle" if options.seated_hinge else "authored",
        "post_reset_tensor_seed": not stage_seed,
        "initial_mean_dock_support_N": float(np.mean(settle_support)) if settle_support and not support_filter else 0.0,
        "checkpoint_support": support_path,
        "checkpoint_initial_shift_m": cargo_shift.tolist(),
        "checkpoint_mean_support_N": float(np.mean(settle_support)) if settle_support else 0.0,
        "authored_box_xyz_m": box_initial[:3, 3].tolist(),
        "settle_wall_s": time.perf_counter() - start, "status": "settle_verified",
        "timing_s": {"load_and_reset": start - started, "settle": time.perf_counter() - start,
                     "total": time.perf_counter() - started},
    }
    if len(settle_trace) >= 2 and settle_trace[-1]["step"] == end:
        report["equilibrium_reaction_N"] = equilibrium_support(settle_trace[-2], settle_trace[-1], .5, load_n)
    measured_support = report["checkpoint_mean_support_N"]
    if options.platform_plan and settle_support:
        # Some compound-box pairs report twice the resting reaction on this
        # plate. Use the force balance of the 55 observed rigid bodies once
        # the plate is the only support, and keep the raw pair data.
        measured_support = report["equilibrium_reaction_N"]
    if report["initial"]["retained_tubes"] != expected:
        report["status"] = "blocked"
    elif not settle_support or min(settle_support) <= 0 or abs(measured_support - load_n) > .2 * load_n:
        report["status"] = "reseat_required" if options.reseat and arms else "blocked"
    write_json(args.output / "report.json", report)
    print(report["status"], report["initial"], flush=True)
    if report["status"] == "blocked":
        raise MotionError("GPU settling did not preserve support and all 53 loaded vials.")
    if options.carry_plan:
        if options.authored_lid:
            raise ValueError("The carry trial uses the operator-prepared closed lid.")
        carry(world, stage, carry_plan, options, args, report, observation, lambda: rigid(payload),
              forces, arms, cuda, load_n, capacity, started)


if __name__ == "__main__":
    from m2_run import execute

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--settle-only", action="store_true")
    parser.add_argument("--physics-hz", choices=(240, 480, 960, 3840), type=int, default=PHYSICS_HZ)
    parser.add_argument("--authored-lid", action="store_true")
    parser.add_argument("--cap-hull", action="store_true")
    parser.add_argument("--convex-cylinders", action="store_true")
    parser.add_argument("--solver", choices=("TGS", "PGS"), default="PGS")
    parser.add_argument("--legacy-colliders", action="store_true", help="Use the authored CPU CCD collision shapes for comparison.")
    parser.add_argument("--empty", action="store_true", help="Measure the original dock with an empty yellow box.")
    parser.add_argument("--velocity-iterations", type=int, choices=(1, 4))
    parser.add_argument("--external-forces", action="store_true")
    parser.add_argument("--gravity-probe", action="store_true")
    parser.add_argument("--seated-hinge", action="store_true")
    parser.add_argument("--stage-seed", action="store_true")
    parser.add_argument("--reseat", action="store_true")
    parser.add_argument("--dock-clearance-mm", type=float, choices=(0., 2.), default=0.)
    parser.add_argument("--carry-plan", type=Path)
    parser.add_argument("--dock-contact-offset-mm", type=float, choices=(.1, .2, .4))
    parser.add_argument("--record-demo", action="store_true", help="Save encoder feedback and targets from a verified carry.")
    parser.add_argument("--platform-plan", type=Path, help="Start the payload 2 mm above the checked destination.")
    options, sys.argv[1:] = parser.parse_known_args()
    if options.settle_only == bool(options.carry_plan):
        parser.error("Specify either --settle-only or --carry-plan.")
    if options.empty and (not options.settle_only or options.platform_plan):
        parser.error("The empty-box control uses --settle-only on the original dock.")
    if options.platform_plan and (not options.settle_only or options.authored_lid):
        parser.error("The platform checkpoint uses --settle-only with the prepared lid.")
    def operation(args):
        if options.record_demo and (options.settle_only or args.lift_only):
            raise ValueError("Demonstrations require a complete loaded-box carry.")
        run(args, options)

    execute(operation)
