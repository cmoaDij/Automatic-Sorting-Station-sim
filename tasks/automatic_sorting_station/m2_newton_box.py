"""Run the M2 loaded-box check with Newton CUDA dynamics and bounded arm drives."""

import argparse
import json
import time
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton.usd import SchemaResolverPhysx
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from box_grip_plan import GAP_M
from cooperative_scene import set_local
from m2_box_carry import ARMS, BOX, DOCK, FINGERS, LID, PLATE, closed_lid
from m2_jaw import smooth_fraction
from m2_layout import ROOT
from motion import MotionError, pose
from piper_eaik import AnalyticPiper
from simulation.config import ARM_RAMP_TIME_S, ramped_path_times
from simulation.cooperative import GRIP_FORCE_N
from simulation.results import write_json


@wp.kernel
def joint_drives(
    q: wp.array(dtype=float), qd: wp.array(dtype=float), coordinates: wp.array(dtype=int),
    dofs: wp.array(dtype=int), target: wp.array(dtype=float), stiffness: wp.array(dtype=float),
    damping: wp.array(dtype=float), limit: wp.array(dtype=float), effort: wp.array(dtype=float),
):
    i = wp.tid()
    axis = dofs[i]
    value = stiffness[i] * (target[i] - q[coordinates[i]]) - damping[i] * qd[axis]
    effort[axis] = wp.clamp(value, -limit[i], limit[i])


def prepared_stage(path):
    stage = Usd.Stage.Open(str(path))
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    set_local(stage, LID, np.linalg.solve(pose(stage, ROOT), closed_lid(stage)))
    for name in ("Box_A", "Box_B", "SpareBox"):
        UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(f"{ROOT}/{name}"))
    for vial in stage.GetPrimAtPath("/World/Tubes").GetChildren():
        cap = vial.GetChild("Cap")
        UsdPhysics.CollisionAPI(cap).GetCollisionEnabledAttr().Set(True)
        for part in cap.GetChildren():
            if part.HasAPI(UsdPhysics.CollisionAPI):
                part.SetActive(False)
    # Isaac accepts collision APIs on the Xform around an imported CAD mesh.
    # Place those same APIs on the mesh leaves for Newton's USD parser.
    for root in ARMS:
        instances = [p for p in Usd.PrimRange(stage.GetPrimAtPath(root))
                     if p.IsInstance() and p.GetName() == "collisions"]
        for prim in instances:
            prim.SetInstanceable(False)
        for prim in list(Usd.PrimRange(stage.GetPrimAtPath(root))):
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.IsA(UsdGeom.Gprim):
                continue
            original = UsdPhysics.MeshCollisionAPI(prim)
            approximation = original.GetApproximationAttr().Get() if original else "convexHull"
            for child in Usd.PrimRange(prim):
                if child.IsA(UsdGeom.Mesh) and not child.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI.Apply(child)
                    UsdPhysics.MeshCollisionAPI.Apply(child).CreateApproximationAttr(approximation)
                    for name in ("physxCollision:contactOffset", "physxCollision:restOffset"):
                        value = prim.GetAttribute(name).Get()
                        if value is not None:
                            child.CreateAttribute(name, prim.GetAttribute(name).GetTypeName()).Set(value)
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
    return stage


def filter_box_interiors(builder):
    # The shell is the bearing interface. The Newton triangle contact path
    # generated contacts between the dock and dividers inside the closed box.
    # The measured CAD clearance puts those dividers behind the shell.
    supports = {DOCK, PLATE, DOCK.replace("Rack_B", "Rack_A")}
    support_ids = [i for i, path in enumerate(builder.shape_label) if path in supports]
    hidden_ids = [i for i, path in enumerate(builder.shape_label)
                  if path.startswith((ROOT + "/Box_", ROOT + "/SpareBox"))
                  and ("/Dividers/" in path or path.endswith("/SlotFloor") or path.endswith("/Liner"))]
    for interior in hidden_ids:
        for support in support_ids:
            builder.add_shape_collision_filter_pair(interior, support)


def run(args):
    scene = args.scene.resolve()
    plan = json.loads(args.plan.read_text())
    if Path(plan["scene"]) != scene:
        raise ValueError("The checked carry path must match the requested fixture.")
    stage = prepared_stage(scene)
    robots = [AnalyticPiper(stage, p) for p in ARMS]
    args.output.mkdir(parents=True, exist_ok=False)
    wp.init()
    device = wp.get_device("cuda:0")
    with wp.ScopedDevice(device):
        simulate(args, scene, stage, plan, robots, device)


def simulate(args, scene, stage, plan, robots, device):
    started = time.perf_counter()
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0., 0., -9.81))
    baseline = stage.GetPrimAtPath("/World/Tubes/Rack_A_R01_C01/Body")
    builder.rigid_gap = (baseline.GetAttribute("physxCollision:contactOffset").Get()
                         - baseline.GetAttribute("physxCollision:restOffset").Get())
    builder.add_usd(stage, only_load_enabled_rigid_bodies=True,
                    load_visual_shapes=False, load_static_visual_shapes=False, mesh_maxhullvert=64,
                    enable_self_collisions=False, ignore_paths=["/World/SDGS", "/World/Cameras", "/World/Lighting"],
                    schema_resolvers=[SchemaResolverPhysx()])
    filter_box_interiors(builder)
    bodies = {label: i for i, label in enumerate(builder.body_label)}
    joint_ids = {label: i for i, label in enumerate(builder.joint_label)}
    q_index, v_index, gains, damping, efforts = [], [], [], [], []
    positions = []
    for root, row in zip(ARMS, plan["arms"], strict=True):
        joints = [*(f"joint{i}" for i in range(1, 7)), "gripper", "gripper_joint1", "gripper_joint2"]
        positions.extend([*row["start"], GAP_M, GAP_M / 2, -GAP_M / 2])
        for name in joints:
            joint = joint_ids[f"{root}/joints/{name}"]
            v = builder.joint_qd_start[joint]
            q_index.append(builder.joint_q_start[joint])
            v_index.append(v)
            gains.append(builder.joint_target_ke[v])
            damping.append(builder.joint_target_kd[v])
            efforts.append(builder.joint_effort_limit[v])
            builder.joint_target_ke[v] = 0.
            builder.joint_target_kd[v] = 0.
    for q, value in zip(q_index, positions, strict=True):
        builder.joint_q[q] = value
    model = builder.finalize(device)
    body = bodies[BOX]
    lid = bodies[LID]
    vials = [i for label, i in bodies.items() if label.startswith("/World/Tubes/Rack_B_")]
    red_count = sum(label.startswith("/World/Tubes/Rack_A_") for label in bodies)
    if len(vials) != 53 or red_count != 62:
        raise MotionError("The imported Newton fixture lost authored inventory.")
    shape_owners = model.shape_body.numpy()
    shapes = model.shape_label
    groups = (np.flatnonzero(np.array(shapes) == DOCK), np.flatnonzero(np.array(shapes) == PLATE),
              *[np.flatnonzero(shape_owners == bodies[finger]) for finger in FINGERS])
    missing = [name for name, group in zip((DOCK, PLATE, *FINGERS), groups, strict=True) if not len(group)]
    if missing:
        raise MotionError(f"Required contact shapes were absent from the Newton import. {missing}")
    box_shapes = np.flatnonzero(shape_owners == body)
    pipeline = newton.CollisionPipeline(model, broad_phase="sap", max_triangle_pairs=1_000_000,
                                        rigid_contact_max=32768)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverXPBD(model, iterations=args.iterations)
    sensing = solver.observables([solver.ObservableKind.CONTACT_F], contacts=contacts)
    state, following, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    cuda = lambda data: wp.array(data, dtype=wp.float32, device=device)
    target = cuda(positions)
    indices = (wp.array(q_index, dtype=wp.int32, device=device), wp.array(v_index, dtype=wp.int32, device=device))
    motor = tuple(cuda(data) for data in (gains, damping, efforts))
    if min(gains) <= 0. or min(efforts) <= 0.:
        raise MotionError("The imported arm drives are missing physical stiffness or effort limits.")
    origin = state.body_q.numpy()
    pose_errors = {}
    for i, robot in enumerate(robots):
        wanted = robot.bodies(np.asarray(plan["arms"][i]["start"]), GAP_M)
        for link in robot.fingers | {robot.arm[-1].child}:
            observed = origin[bodies[link]]
            xyz_error = np.linalg.norm(observed[:3] - wanted[link][:3, 3])
            angle_error = Rotation.from_matrix(Rotation.from_quat(observed[3:]).as_matrix()
                                               @ wanted[link][:3, :3].T).magnitude()
            pose_errors[link] = {"translation_mm": float(xyz_error * 1000),
                                 "rotation_deg": float(np.rad2deg(angle_error))}
    write_json(args.output / "fk_check.json", pose_errors)
    print("start_fk", pose_errors, flush=True)
    start_box = origin[body].copy()
    ref_rotation = Rotation.from_quat(start_box[3:]).as_matrix()
    vial_ref = (origin[vials, :3] - start_box[:3]) @ ref_rotation
    lid_ref = Rotation.from_quat(origin[lid, 3:]).as_matrix()
    pitch = .012545
    weight = float(model.body_mass.numpy()[[body, lid, *vials]].sum() * 9.81)
    report = {
        "scene": str(scene), "backend": "Newton XPBD, CUDA", "gpu": device.name, "hz": args.hz,
        "solver_iterations": args.iterations, "stock": len(vials) + red_count,
        "contact_shapes": len(shapes), "import_wall_s": time.perf_counter() - started,
        "expected_weight_N": weight, "phases": [], "status": "started",
        "cap_model": "One convex hull per original cap mesh",
    }
    hz = args.hz
    dt = 1. / hz
    control_hz = 120
    substeps = hz // control_hz
    count_steps = 0
    physics_wall = 0.
    measures = []

    def sample():
        world = state.body_q.numpy()
        box = world[body]
        rotation = Rotation.from_quat(box[3:]).as_matrix()
        points = (world[vials, :3] - box[:3]) @ rotation
        offset = points - vial_ref
        retained = (np.abs(offset[:, :2]).max(1) < pitch / 2) & (points[:, 2] > .010) & (points[:, 2] < .042)
        lid_rotation = Rotation.from_matrix(rotation.T @ Rotation.from_quat(world[lid, 3:]).as_matrix()
                                            @ lid_ref.T @ ref_rotation).magnitude()
        n = int(contacts.rigid_contact_count.numpy()[0])
        if n > contacts.rigid_contact_max:
            raise MotionError("Newton's rigid contact buffer overflowed.")
        a = contacts.rigid_contact_shape0.numpy()[:n]
        b = contacts.rigid_contact_shape1.numpy()[:n]
        force = sensing.contact_f.numpy()[:n, :3]
        first_box = np.isin(a, box_shapes)
        second_box = np.isin(b, box_shapes)
        values = [np.abs(force[(np.isin(a, group) & second_box) | (np.isin(b, group) & first_box), axis]).sum()
                  for group, axis in zip(groups, (2, 2, 1, 1, 1, 1), strict=True)]
        out = {
            "simulation_s": count_steps * dt,
            "box_world_xyz_m": box[:3].tolist(),
            "box_quat_xyzw": box[3:].tolist(),
            "retained_tubes": int(retained.sum()),
            "lid_delta_deg": float(np.rad2deg(lid_rotation)),
            "source_support_N": float(values[0]),
            "target_support_N": float(values[1]),
            "hand_loads_N": np.array(values[2:]).reshape(2, 2).sum(1).tolist(),
            "rigid_contacts": n,
        }
        if count_steps == substeps or out["retained_tubes"] != 53:
            owners = np.isin(shape_owners[a], (body, lid)) | np.isin(shape_owners[b], (body, lid))
            indices = np.flatnonzero(owners)
            strongest = indices[np.argsort(np.linalg.norm(force[indices], axis=1))[-8:][::-1]]
            out["strongest_payload_pairs"] = [
                [shapes[a[i]], shapes[b[i]], float(np.linalg.norm(force[i]))] for i in strongest
            ]
        return out

    def phase(name):
        result = {"phase": name, **sample()}
        report["phases"].append(result)
        print(name, result, flush=True)
        write_json(args.output / "report.json", report)

    def step():
        nonlocal state, following, physics_wall, count_steps
        start_time = time.perf_counter()
        for _ in range(substeps):
            state.clear_forces()
            wp.launch(joint_drives, len(positions), [state.joint_q, state.joint_qd, *indices, target, *motor],
                      [control.joint_f], device=device)
            pipeline.collide(state, contacts)
            solver.step(state, following, control, contacts, dt, observables=sensing)
            state, following = following, state
        wp.synchronize_device(device)
        physics_wall += time.perf_counter() - start_time
        count_steps += substeps
        measure = sample()
        measures.append(measure)
        if measure["retained_tubes"] != 53:
            raise MotionError(f"Newton retained {measure['retained_tubes']} of 53 tubes.")
        return measure

    try:
        for _ in range(control_hz):
            step()
        last = sample()
        baseline = state.body_q.numpy()[body]
        shift_origin = baseline[:3] - start_box[:3]
        dock = np.mean([measure["source_support_N"] for measure in measures[-control_hz // 3:]])
        report["mean_initial_dock_N"] = float(dock)
        phase("dock_settled")
        if dock <= .75:
            raise MotionError("Newton did not measure load-bearing support at the original dock.")
        rows = plan["arms"]
        positions = np.array(positions).reshape(2, 9)
        orient = np.array([row["rotation"] for row in rows])
        inward = np.array([row["direction"] for row in rows])
        inset = np.full(2, -.007)
        stable = 0

        def command(delta):
            for i, robot in enumerate(robots):
                xyz = np.array(rows[i]["contact"]) + shift_origin + delta + inset[i] * inward[i]
                positions[i, :6] = robot.solve(xyz, orient[i], positions[i, :6])
            target.assign(positions.astype(np.float32).ravel())

        def tick(delta, feedback=True):
            if feedback:
                contact_force = np.mean([m["hand_loads_N"] for m in measures[-6:]], axis=0)
                inset[:] = np.clip(inset + np.clip((GRIP_FORCE_N - contact_force) * .000006, -.00008, .00008),
                                   -.008, .006)
            command(delta)
            now = step()
            if max(now["hand_loads_N"]) > 19.:
                raise MotionError("The Newton side load exceeded the cooperative 19 N limit.")
            if count_steps % (hz // 5) == 0:
                write_json(args.output / "progress.json", now)
            return now

        zero = np.zeros(3)
        phase("squeeze")
        for i in range(1, control_hz + 1):
            inset[:] = -.007 + .0067 * smooth_fraction(i / control_hz)
            tick(zero, feedback=False)
        for _ in range(2 * control_hz):
            now = tick(zero)
            if min(now["hand_loads_N"]) >= 6:
                stable += 1
                if stable >= 5:
                    break
            else:
                stable = 0
        else:
            raise MotionError(f"Newton did not establish opposing hand contacts. {now['hand_loads_N']}")

        def travel(start, stop, speed):
            time_s = np.linalg.norm(stop - start) / speed
            for t in ramped_path_times(time_s, 1 / control_hz, ARM_RAMP_TIME_S)[1:]:
                tick(start + (stop - start) * (t / time_s))

        high = np.array([0., 0., plan["lift_m"]])
        phase("lift")
        travel(zero, high, .04)
        phase("lift_checked")
        height = sample()["box_world_xyz_m"][2] - baseline[2]
        report["lift_mm"] = float(height * 1000)
        if height < plan["lift_m"] - .013 or np.mean([m["source_support_N"] for m in measures[-6:]]) > .2:
            raise MotionError("Newton lift did not verify physical departure from source support.")
        if args.lift_only:
            report["status"] = "lift_verified"
            return
        phase("carry")
        over = high + [0., plan["target_dy_m"], 0.]
        travel(high, over, .08)
        phase("lower")
        down = np.array([0., plan["target_dy_m"], plan["target_dz_m"] + .005])
        travel(over, down, .04)
        while down[2] >= plan["target_dz_m"] - .004:
            if np.mean([m["target_support_N"] for m in measures[-6:]]) > .75:
                break
            down[2] -= .00015
            tick(down)
        else:
            raise MotionError("The Newton destination support did not receive the load.")
        phase("release")
        pressed = inset.copy()
        for i in range(1, control_hz // 2 + 1):
            blend = smooth_fraction(i / (control_hz // 2))
            inset[:] = pressed * (1 - blend) - .012 * blend
            tick(down, feedback=False)
        phase("withdrawn")
        for _ in range(control_hz * 2 // 3):
            tick(down, feedback=False)
        rest = measures[-control_hz * 2 // 3:]
        seat = {"observed_s": len(rest) / control_hz,
                "mean_platform_support_N": float(np.mean([s["target_support_N"] for s in rest])),
                "mean_source_support_N": float(np.mean([s["source_support_N"] for s in rest])),
                "max_hand_load_N": max(max(s["hand_loads_N"]) for s in rest),
                "retained_tubes": rest[-1]["retained_tubes"], "lid_delta_deg": rest[-1]["lid_delta_deg"]}
        report["seating"] = seat
        stable_pose = np.ptp(np.array([m["box_world_xyz_m"] for m in rest]), axis=0)
        report["seating"]["max_translation_range_mm"] = float(stable_pose.max() * 1000)
        if (seat["mean_platform_support_N"] < .8 * weight or seat["mean_source_support_N"] > .2
                or seat["max_hand_load_N"] > .18 or seat["lid_delta_deg"] > 2.
                or abs(rest[-1]["box_world_xyz_m"][1] - baseline[1] - plan["target_dy_m"]) > .009):
            raise MotionError("Newton placement did not meet the supported-release checks.")
        report["status"] = "placed_verified"
        phase("verified")
    except MotionError as error:
        report.update(status="blocked", reason=str(error))
        print("blocked", error, flush=True)
        raise
    finally:
        report.update(physics_wall_s=physics_wall, simulation_s=count_steps * dt)
        write_json(args.output / "report.json", report)
        write_json(args.output / "trace.json", measures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hz", type=int, choices=(240, 480, 960), default=480)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--lift-only", action="store_true")
    run(parser.parse_args())
