"""Exercise registered M2 lid and replacement routes with PhysX GPU contacts."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from m2_layout import ROOT
from m2_physics import CONTROL_HZ, PHYSICS_HZ, GpuCapacityMonitor, configure_gpu_contacts, prepare_colliders
from m2_sort import commands, world_matrix


def run(args, options):
    import carb.settings
    import torch
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.stage import open_stage
    from pxr import PhysxSchema, UsdPhysics

    from cooperative_scene import set_local
    from isaac_lid_drive import NEAR_SEAT_RELEASE_DEG
    from lid_sweep import PUSH_GAP_M, lid_rotation
    from m2_jaw import set_width_target, smooth_fraction
    from motion import apply, pose
    from piper_eaik import AnalyticPiper
    from simulation.results import write_json

    started = time.perf_counter()
    steps_per_command = PHYSICS_HZ // CONTROL_HZ
    settings = carb.settings.get_settings()
    SimulationManager.enable_fabric(True)
    settings.set_bool("/physics/fabricUpdateTransformations", True)
    if not open_stage(str(args.scene.resolve())):
        raise OSError(args.scene)
    world = World(physics_dt=1 / PHYSICS_HZ, rendering_dt=1 / 30, stage_units_in_meters=1.,
                  set_defaults=False, physics_prim_path="/World/Physics", backend="torch", device="cuda:0")
    stage = world.stage
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.GetPrimAtPath("/World/SDGS").SetActive(False)
    api = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
    configure_gpu_contacts(api)
    api.CreateTimeStepsPerSecondAttr().Set(PHYSICS_HZ)
    colls = prepare_colliders(stage)
    plan = json.loads(options.plan.read_text())
    rack = plan["rack"]
    operation = options.operation
    old, spare = f"{ROOT}/Box_{rack}", ROOT + "/SpareBox"
    dock = f"{ROOT}/Rack_{rack}/Dock/Surface"
    table = ROOT + "/WhiteTransferTable/Top"
    PhysxSchema.PhysxCollisionAPI(stage.GetPrimAtPath(dock)).GetContactOffsetAttr().Set(.0001)
    original, spare_home = pose(stage, old), pose(stage, spare)
    closed_local = np.linalg.solve(spare_home, pose(stage, spare + "Lid"))
    model = AnalyticPiper(stage, ROOT + "/RobotOpposite")
    fingers = sorted(model.fingers)
    paths = plan["exchange"]
    stock_paths = [str(p.GetPath()) for p in stage.GetPrimAtPath("/World/Tubes").GetChildren()
                   if p.GetName().startswith("Rack_" + rack + "_")]

    def set_world(path, frame):
        prim = stage.GetPrimAtPath(path)
        set_local(stage, path, np.linalg.solve(pose(stage, prim.GetParent().GetPath()), frame))

    def set_box(path, transform):
        set_world(path, transform)
        set_world(path + "Lid", transform @ closed_local)

    def seed_closed_old():
        set_world(old + "Lid", pose(stage, old) @ closed_local)
        for attribute in ("localPos0", "localPos1", "localRot0", "localRot1", "lowerLimit", "upperLimit"):
            name = f"physics:{attribute}"
            stage.GetPrimAtPath(old + "Hinge").GetAttribute(name).Set(
                stage.GetPrimAtPath(spare + "Hinge").GetAttribute(name).Get())

    target = old
    if operation in ("open", "passive-open"):
        target = spare
        held = np.linalg.solve(model.flange(paths["old box carry"][0]), original)
        removal = model.flange(paths["old box lower at staging"][-1]) @ held
        for path in stock_paths:
            set_world(path, removal @ np.linalg.solve(original, pose(stage, path)))
        set_box(old, removal)
        seed_closed_old()
        set_box(spare, original)
        if operation == "passive-open":
            opening_stop = plan["open"]["angle_deg"][-1]
            pivot_in_body = np.asarray(UsdPhysics.RevoluteJoint.Get(stage, spare + "Hinge").GetLocalPos0Attr().Get())
            point = apply(original, pivot_in_body)
            rotation = lid_rotation(opening_stop)
            lid = original @ closed_local
            lid[:3, 3] = point + rotation @ (lid[:3, 3] - point)
            lid[:3, :3] = rotation @ lid[:3, :3]
            set_world(spare + "Lid", lid)
    elif operation == "exchange":
        seed_closed_old()

    sample_stock = np.array([pose(stage, path)[:3, 3] for path in stock_paths])
    stock_in_old = apply(np.linalg.inv(pose(stage, old)), sample_stock)
    pivot_local = np.array(UsdPhysics.RevoluteJoint.Get(stage, target + "Hinge").GetLocalPos0Attr().Get())
    reference = pose(stage, target)
    pivot = apply(reference, pivot_local)
    up = reference[:3, 2]
    hx = reference[:3, :3].T @ np.array([-1., 0., 0.])
    observer = world.scene.add(Articulation(model.root, name="opposite_arm", reset_xform_properties=False))
    primary = world.scene.add(Articulation(ROOT + "/Robot", name="primary_arm", reset_xform_properties=False))
    stock = world.scene.add(RigidPrim(stock_paths, name="stock", reset_xform_properties=False))
    watched = {}
    for body in (old, old + "Lid", spare, spare + "Lid"):
        watched[body] = world.scene.add(RigidPrim(
            body, name=body.rsplit("/", 1)[1], reset_xform_properties=False,
            track_contact_forces=True, contact_filter_prim_paths_expr=[*fingers, dock, table],
            max_contact_count=1024,
        ))
    world.reset()
    settings.set_bool("/physics/updateToUsd", False)
    capacity = GpuCapacityMonitor(stage)
    axes = [observer.dof_names.index(name) for name in model.arm_names]
    jaws = [observer.dof_names.index(name) for name in ("gripper", "gripper_joint1", "gripper_joint2")]
    driven = axes + jaws
    limits = observer.get_max_efforts(joint_indices=driven)
    primary.set_joint_position_targets(primary.get_joint_positions())
    indexed_stock = np.array([stock_paths.index(p) for p in stock._physics_view.prim_paths])
    stage_name = "settle"
    time_s = 0.
    trace = []
    cuda = lambda x: torch.as_tensor(x, dtype=torch.float32, device="cuda:0")

    def rigid(path):
        location, orientation = watched[path].get_world_poses()
        return world_matrix(location[0].cpu().numpy(), orientation[0].cpu().numpy())

    def forces(path):
        return watched[path].get_contact_force_matrix(dt=1 / PHYSICS_HZ)[0].cpu().numpy()

    def lid_sample(include_friction=False):
        body, lid = rigid(target), rigid(target + "Lid")
        relative = body[:3, :3].T @ lid[:3, :3] @ closed_local[:3, :3].T
        angle = np.rad2deg(Rotation.from_matrix(relative).as_rotvec() @ hx)
        load, points, normal, _, counts, starts = watched[target + "Lid"].get_contact_force_data(dt=1 / PHYSICS_HZ)
        load, points, normal, counts, starts = (x.cpu().numpy() for x in (load, points, normal, counts, starts))
        actual_pivot = apply(body, pivot_local)
        axis = body[:3, :3] @ hx
        finger_force, moment = 0., 0.
        for start, count in zip(starts[0, :2], counts[0, :2], strict=True):
            part = slice(start, start + count)
            vector = load[part] * normal[part]
            finger_force += np.abs(load[part]).sum()
            moment += (np.cross(points[part] - actual_pivot, vector) @ axis).sum()
        friction_moment = 0.
        if include_friction:
            forces, points, counts, starts = (
                data.cpu().numpy() for data in watched[target + "Lid"].get_friction_data(dt=1 / PHYSICS_HZ)
            )
            for start, count in zip(starts[0, :2], counts[0, :2], strict=True):
                part = slice(start, start + count)
                friction_moment += (np.cross(points[part] - actual_pivot, forces[part]) @ axis).sum()
        return float(angle), float(finger_force), float(moment), float(friction_moment)

    def sample():
        angle, force, torque, friction_torque = lid_sample(include_friction=True)
        source, replacement = rigid(old), rigid(spare)
        xyz = stock.get_world_poses()[0].cpu().numpy()
        local = apply(np.linalg.inv(source), xyz)
        delta = local - stock_in_old[indexed_stock]
        old_force, spare_force = forces(old), forces(spare)
        row = dict(
            phase=stage_name, time_s=time_s, lid_deg=angle, lid_finger_normal_N=force,
            lid_opening_torque_Nm=torque, old_box_xyz_m=source[:3, 3].tolist(),
            lid_finger_friction_torque_Nm=friction_torque,
            spare_box_xyz_m=replacement[:3, 3].tolist(),
            old_dock_vertical_N=float(old_force[2, 2]), old_table_vertical_N=float(old_force[3, 2]),
            spare_dock_vertical_N=float(spare_force[2, 2]), spare_table_vertical_N=float(spare_force[3, 2]),
            old_finger_normal_N=np.linalg.norm(old_force[:2], axis=1).tolist(),
            spare_finger_normal_N=np.linalg.norm(spare_force[:2], axis=1).tolist(),
            jaw_width_m=float(observer.get_joint_positions(joint_indices=jaws)[0, 1:].diff().abs().item()),
            vials_in_cells=int(np.count_nonzero((abs(delta[:, :2]).max(1) < .00627) & (abs(delta[:, 2]) < .00627))),
        )
        trace.append(row)
        return row

    def set_jaw(width):
        set_width_target(observer, jaws, cuda([[width]]), model.padded_jaw)

    def seed_arm(q, width):
        observer.set_joint_positions(cuda([q]), joint_indices=axes)
        observer.set_joint_positions(cuda([[width, width / 2, -width / 2]]), joint_indices=jaws)
        observer.set_joint_velocities(cuda(np.zeros((1, len(driven)))), joint_indices=driven)
        set_jaw(width)

    tick = 0
    previous = np.zeros(6)

    def drive(q):
        nonlocal previous, tick, time_s
        observer.set_joint_position_targets(cuda(q[None]), joint_indices=axes)
        observer.set_joint_velocity_targets(cuda(((q - previous) * CONTROL_HZ)[None]), joint_indices=axes)
        gravity = observer.get_generalized_gravity_forces(joint_indices=driven)
        observer.set_joint_efforts(gravity.clamp(-limits, limits), joint_indices=driven)
        previous = q
        for _ in range(steps_per_command):
            world.step(render=False)
        tick += 1
        time_s = tick / CONTROL_HZ
        if tick % 12 == 0:
            capacity.sample()
            sample()

    def wait(q, seconds):
        for _ in range(round(seconds * CONTROL_HZ)):
            drive(q)

    def follow(path, speed=.035):
        for q in commands(model, path, speed, .45, rate=CONTROL_HZ):
            drive(q)
        return previous

    def change_jaw(start, end):
        for i in range(1, CONTROL_HZ // 2 + 1):
            set_jaw(start + (end - start) * smooth_fraction(i / (CONTROL_HZ // 2)))
            drive(previous)
        wait(previous, .12)

    def pinch(path, opened, first_touch):
        # The CAD plan ends at first touch. Command a small amount of travel
        # beyond it using the asset's existing force-limited sliders.
        last = opened
        for travel in (.0012, .0024, .0048):
            pressed = first_touch - travel
            change_jaw(last, pressed)
            last = pressed
            if np.min(np.linalg.norm(forces(path)[:2], axis=1)) >= 3.:
                break
        return last

    def mark(phase):
        nonlocal stage_name
        stage_name = phase
        row = sample()
        print(f"{phase}: {row['lid_deg']:.2f} degrees, {row['lid_finger_normal_N']:.2f} N on lid", flush=True)
        return row

    if operation == "passive-open":
        previous = np.asarray(plan["open"]["retreat"][-1])
        seed_arm(previous.tolist(), model.opening(PUSH_GAP_M))
        mark("staged release")
        wait(previous, 8.)
        final = mark("passive open stop")
        success = final["lid_deg"] >= 124. and all(row["lid_finger_normal_N"] == 0. for row in trace)
    elif operation == "exchange":
        open_old, close_old = plan["old_grip_m"]
        open_spare, close_spare = plan["spare_grip_m"]
        open_old, open_spare = model.opening(open_old), model.opening(open_spare)
        previous = np.asarray(paths["old box approach"][0])
        seed_arm(previous.tolist(), open_old)
        wait(previous, 1.)
        mark("old box on dock")
        follow(paths["old box approach"], .015)
        closed = pinch(old, open_old, close_old)
        mark("old box grasped")
        follow(paths["old box carry"][:min(24, len(paths["old box carry"]))], .012)
        mark("old box lift checkpoint")
        if trace[-1]["old_box_xyz_m"][2] > original[2, 3] + .002 and trace[-1]["old_dock_vertical_N"] < .2:
            follow(paths["old box carry"][min(24, len(paths["old box carry"])) - 1:], .03)
            follow(paths["old box lower at staging"], .012)
            change_jaw(closed, open_old)
            follow(paths["old box withdrawal"], .025)
            mark("old box released")
            change_jaw(open_old, open_spare)
            follow(paths["empty hand to spare"])
            follow(paths["spare box approach"], .015)
            closed = pinch(spare, open_spare, close_spare)
            follow(paths["spare box carry to staging"], .022)
            follow(paths["spare box lower at staging"], .01)
            change_jaw(closed, open_spare)
            follow(paths["release spare at staging"], .025)
            change_jaw(open_spare, open_old)
            follow(paths["empty hand for regrasp"])
            follow(paths["approach the replacement grip"], .015)
            closed = pinch(spare, open_old, close_old)
            follow(paths["lift spare after regrasp"], .012)
            follow(paths["carry spare to the dock"], .03)
            follow(paths["lower spare at the dock"], .012)
            change_jaw(closed, open_old)
            follow(paths["withdraw at dock"], .02)
            wait(previous, .65)
            final = mark("replacement released")
            success = (final["spare_dock_vertical_N"] > 0 and final["old_table_vertical_N"] > 0
                       and final["vials_in_cells"] == len(stock_paths)
                       and max(final["old_finger_normal_N"] + final["spare_finger_normal_N"]) == 0.)
        else:
            success = False
    else:
        route = plan[operation]
        angles = np.asarray(route["angle_deg"])
        arc = np.asarray(route["arc"])
        outward = np.asarray(route["outward"])
        entry = route["entry"]
        previous = np.asarray(entry[0])
        seed_arm(previous.tolist(), model.opening(PUSH_GAP_M))
        wait(previous, .5)
        mark("initial hinge")
        follow(entry, .035)
        mark("lid approach complete")
        index = 0
        compression = 0.
        settle_rate = 40
        for _ in range(16 * settle_rate):
            angle, force, _, _ = lid_sample()
            direction = 1 if operation == "open" else -1
            if operation == "close" and abs(angle) <= NEAR_SEAT_RELEASE_DEG:
                break
            if index == len(arc) - 1 and (angle - angles[-1]) * direction >= -1.:
                break
            flange = model.flange(arc[index])
            out = outward[index]
            # At the opening lip the seated gravity moment is about 0.034 Nm.
            # The measured effective contact lever is roughly 33 mm, so allow
            # additional force to start and follow the hinge under load.
            force_target = 2.25 if operation == "open" else .25
            max_travel = .0022 if operation == "open" else .0014
            compression = float(np.clip(compression + np.clip((force_target - force) * .00012, -.0002, .00010),
                                        -.0003, max_travel))
            goal = model.solve(flange[:3, 3] - compression * out, flange[:3, :3], previous)
            start = previous.copy()
            for j in range(1, CONTROL_HZ // settle_rate + 1):
                drive(start + (goal - start) * j / (CONTROL_HZ // settle_rate))
            if index < len(arc) - 1 and (angle - angles[index]) * direction > -1.5 and force > 0:
                index += 1
        end = mark("lid actuation ended")
        if operation == "open" and end["lid_deg"] >= angles[-1] - 1.:
            follow(route["retreat"], .035)
            wait(previous, 8.)
        elif operation == "close" and abs(end["lid_deg"]) <= NEAR_SEAT_RELEASE_DEG:
            flange = model.flange(previous)
            away = model.solve(flange[:3, 3] + .012 * up, flange[:3, :3], previous)
            follow([previous, away], .025)
            wait(previous, .65)
        final = mark("final hinge")
        success = (end["lid_deg"] >= angles[-1] - 1. and final["lid_deg"] >= 124.
                   if operation == "open" else
                   abs(final["lid_deg"]) < 2. and final["vials_in_cells"] == len(stock_paths))
        success = bool(success and final["lid_finger_normal_N"] == 0. and
                       any(row["lid_finger_normal_N"] > 0 for row in trace))
    write_json(args.output / "trace.json", trace)
    write_json(args.output / "report.json", dict(
        scene=str(args.scene.resolve()), plan=str(options.plan.resolve()), rack=rack, operation=operation,
        backend="gpu-pgs", gpu=torch.cuda.get_device_name(), physics_hz=PHYSICS_HZ, control_hz=CONTROL_HZ,
        status="passed" if success else "blocked", stock=len(stock_paths), final=trace[-1],
        min_lid_deg=min(row["lid_deg"] for row in trace), max_lid_deg=max(row["lid_deg"] for row in trace),
        peak_lid_force_N=max(row["lid_finger_normal_N"] for row in trace),
        colliders=colls, gpu_buffers=capacity.buffers, wall_s=time.perf_counter() - started,
    ))


if __name__ == "__main__":
    import sys

    from m2_run import execute

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--operation", choices=("close", "exchange", "open", "passive-open"), required=True)
    options, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    execute(lambda args: run(args, options))
