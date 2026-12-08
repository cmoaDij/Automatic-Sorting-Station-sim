"""PhysX convergence controls, compact insertion observations and retry-plane drive response."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = "/World/Workstation"
PROBE = "/World/Tubes/Rack_A_R01_C01"


def read_attempts(source):
    records = []
    folders = sorted(source.glob("episode*/training"))
    if not folders:
        raise FileNotFoundError(f"No insertion training episodes under {source}")
    for folder in folders:
        rows = [
            json.loads(line)
            for line in (folder / "samples.jsonl").read_text().splitlines()
        ]
        (reference,) = [s for s in rows if s["obstruction_outcome"] == "clear"]
        clear = np.asarray(reference["input"]["precontact"]["flange_pose_m_rad"])
        for row in rows:
            obs = row["input"]
            pose = np.asarray(obs["precontact"]["flange_pose_m_rad"])
            retry = obs.get("retry_plane") or {}
            target = (retry.get("image") or {}).get("target") or {}
            case = {
                "group": folder.parent.name,
                "sample_id": row["sample_id"],
                "slot": row["slot"],
                "attempt": row["attempt_index"],
                "obstruction": row["obstruction_outcome"],
                "physical_success": row.get("physical_success"),
                "flange_difference_m": (pose[:3] - clear[:3]).tolist(),
            }
            if target.get("joint_endpoint_rad"):
                case.update(
                    q_command=target["joint_endpoint_rad"],
                    endpoint_elapsed_s=retry["host_monotonic_s"]
                    - target["issued_monotonic_s"],
                    measured_base_error_m=(
                        np.array(retry["flange_pose_m_rad"][:3]) - target["value"][:3]
                    ).tolist(),
                )
            feedback = obs.get("contact_feedback") or {}
            if feedback.get("path"):
                with (folder / feedback["path"]).open() as f:
                    samples = list(csv.DictReader(f))
                current = np.array(
                    [
                        [float(v[f"joint{j}_current_a"]) for j in range(1, 7)]
                        for v in samples
                    ]
                )
                case["contact_feedback"] = {
                    "samples": len(current),
                    "alert_elapsed_s": feedback["alert_elapsed_s"],
                    "current_change_a": (
                        np.median(current[-10:], axis=0)
                        - np.median(current[:10], axis=0)
                    ).tolist(),
                }
            records.append(case)
    return records


# Red caps in the target 3x3 patch, read from the registered precontact photographs.
# The held tube masks part of the approach column. Unobserved neighbors there are left vacant
# in the paired fixture and recorded separately from confirmed visible caps.
NEIGHBOR_CAPS = {
    "episode1": [],
    "episode2": [],
    "episode3": [],
    "episode4": [],
    "episode5": ["D9"],
    "episode6": ["E7"],
    "episode7": [],
}


def check_mechanisms(stage, world, hz):
    """Exercise the passive lid and empty spare independently of a manipulation policy."""
    from isaacsim.core.prims import RigidPrim
    from pxr import UsdPhysics

    paths = [ROOT + "/" + leaf for leaf in ("Box_A", "Box_ALid", "SpareBox")]
    bodies = world.scene.add(
        RigidPrim(paths, name="mechanism_probe", reset_xform_properties=False)
    )
    joint = UsdPhysics.RevoluteJoint.Get(stage, ROOT + "/Box_AHinge")
    anchors = [
        np.asarray(a.Get())
        for a in (joint.GetLocalPos0Attr(), joint.GetLocalPos1Attr())
    ]
    world.reset()
    for _ in range(hz // 5):
        world.step(render=False)
    indices = [bodies.prim_paths.index(p) for p in paths]

    def state():
        pos, quat = bodies.get_world_poses(indices=indices)
        rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
        joint_points = pos[:2] + rot[:2].apply(anchors)
        return (
            pos,
            rot[0].inv() * rot[1],
            float(np.linalg.norm(joint_points[0] - joint_points[1])),
        )

    p0, q0, _ = state()
    excursion = 0.0
    anchor_error = 0.0
    for i in range(hz // 2):
        if i < hz // 5:
            bodies.apply_forces_and_torques_at_pos(
                torques=np.array([[0.065, 0.0, 0.0]]), indices=[indices[1]]
            )
        if i < hz // 10:
            bodies.apply_forces(np.array([[1.2, 0.0, 0.0]]), indices=[indices[2]])
        world.step(render=False)
        pos, q, err = state()
        excursion = max(excursion, float(np.degrees((q0.inv() * q).magnitude())))
        anchor_error = max(anchor_error, err)
    return {
        "lid_torque_Nm": 0.065,
        "torque_duration_s": 0.2,
        "lid_excursion_deg": excursion,
        "max_hinge_anchor_separation_m": anchor_error,
        "spare_force_N": 1.2,
        "force_duration_s": 0.1,
        "spare_box_displacement_m": (pos[2] - p0[2]).tolist(),
        "docked_box_displacement_m": (pos[0] - p0[0]).tolist(),
    }


def physics(args, attempts):
    from isaacsim.core.api import World
    from isaacsim.core.prims import Articulation, RigidPrim
    from isaacsim.core.utils.stage import open_stage
    from motion import Piper, pose
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics

    if not open_stage(str(args.scene.resolve())):
        raise OSError(args.scene)
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    scene_api = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
    body_api = PhysxSchema.PhysxRigidBodyAPI(stage.GetPrimAtPath(ROOT + "/Box_B"))
    if args.hz is None:
        args.hz = scene_api.GetTimeStepsPerSecondAttr().Get()
    if args.position_iterations is None:
        args.position_iterations = body_api.GetSolverPositionIterationCountAttr().Get()
    if args.velocity_iterations is None:
        args.velocity_iterations = body_api.GetSolverVelocityIterationCountAttr().Get()
    dt = 1 / args.hz
    world = World(
        physics_dt=dt,
        rendering_dt=1 / 30,
        stage_units_in_meters=1,
        physics_prim_path="/World/Physics",
        set_defaults=False,
        backend="numpy",
        device="cpu",
    )
    stage = world.stage
    stage.SetEditTarget(stage.GetSessionLayer())
    field = stage.GetPrimAtPath("/World/SDGS")
    if field:
        field.SetActive(
            False
        )  # Render-only volume. Keep all physical participants in contact trials.
    sc = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
    sc.CreateTimeStepsPerSecondAttr(args.hz)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            api.CreateSolverPositionIterationCountAttr(args.position_iterations)
            api.CreateSolverVelocityIterationCountAttr(args.velocity_iterations)
    if args.mode == "mechanisms":
        return check_mechanisms(stage, world, args.hz)
    arm = world.scene.add(
        Articulation(ROOT + "/Robot", name="primary", reset_xform_properties=False)
    )
    model = Piper(stage)
    if args.mode == "drive":
        # The archived retry commands are from the lower physical fixture. Measure free-space hold
        # under gravity at those postures without striking a dock raised in the December derivative.
        for p in list(stage.GetPrimAtPath(ROOT).GetChildren()):
            if p.GetName() not in ("Robot", "RobotMount"):
                p.SetActive(False)
        stage.GetPrimAtPath("/World/Tubes").SetActive(False)
        # Carry the source tube mass at the gripper base during this quasistatic endpoint test.
        from pxr import UsdPhysics as Physics

        palm = Physics.MassAPI(stage.GetPrimAtPath(ROOT + "/Robot/gripper_base"))
        if palm and palm.GetMassAttr().Get():
            palm.GetMassAttr().Set(palm.GetMassAttr().Get() + 0.0035)
        world.reset()
        axes = np.array([arm.dof_names.index(n) for n in model.arm_names])
        kp, kd = arm.get_gains(joint_indices=axes)
        readings = []
        observed = [r for r in attempts if "q_command" in r]
        for scale in args.gain_scales:
            arm.set_gains(kps=kp * scale, kds=kd, joint_indices=axes)
            for case in observed:
                q = np.array(case["q_command"])[None]
                arm.set_joint_positions(q, joint_indices=axes)
                arm.set_joint_velocities(np.zeros_like(q), joint_indices=axes)
                arm.set_joint_position_targets(q, joint_indices=axes)
                for _ in range(round(case["endpoint_elapsed_s"] * args.hz)):
                    world.step(render=False)
                actual = arm.get_joint_positions(joint_indices=axes)[0]
                error_world = model.flange(actual)[:3, 3] - model.flange(q[0])[:3, 3]
                error_base = model.world_from_base[:3, :3].T @ error_world
                readings.append(
                    {
                        "sample_id": case["sample_id"],
                        "group": case["group"],
                        "kp_scale": scale,
                        "simulated_base_error_m": error_base.tolist(),
                        "measured_base_error_m": case["measured_base_error_m"],
                        "simulated_qd_minus_q_rad": (q[0] - actual).tolist(),
                    }
                )
        return {"drive": readings, "kp_native": kp.tolist(), "kd_native": kd.tolist()}

    tests = []
    if args.mode == "attempts":
        for case in attempts:
            # Paired same-group differential, including z. A clear reference defines the XY origin.
            offset = model.world_from_base[:3, :3] @ case["flange_difference_m"]
            tests.append((case["sample_id"], case["slot"], offset, case["obstruction"]))
    else:
        for slot, bias_axis in (("A1", 0), ("K10", 0), ("C10", 0)):
            for label, offset in (
                ("center", 0.0),
                ("inside_gap", 0.000040),
                ("on_divider", 0.012545 / 2),
            ):
                delta = np.zeros(3)
                delta[bias_axis] = offset if slot == "A1" else -offset
                tests.append(
                    (
                        slot + "_" + label,
                        slot,
                        delta,
                        "blocked" if label == "on_divider" else "clear",
                    )
                )
    if args.clamp_target_box:
        fixed_box = stage.GetPrimAtPath(ROOT + "/Box_B")
        fixed_box.GetAttribute("physics:kinematicEnabled").Set(True)
        PhysxSchema.PhysxRigidBodyAPI(fixed_box).CreateEnableCCDAttr(False)
    empty_slots = {test[1] for test in tests}
    if args.mode == "controls":
        empty_slots.update(("A2", "K9", "C9"))
    for slot in empty_slots:
        r = "ABCDEFGHJK".index(slot[0]) + 1
        p = stage.GetPrimAtPath(f"/World/Tubes/Rack_B_R{r:02d}_C{int(slot[1:]):02d}")
        if p:
            p.SetActive(False)
    probe = stage.GetPrimAtPath(PROBE)
    rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(probe)
    rigid.CreateLockedPosAxisAttr(3)
    rigid.CreateLockedRotAxisAttr(7)
    PhysxSchema.PhysxContactReportAPI.Apply(probe).CreateThresholdAttr(0)
    vial = world.scene.add(RigidPrim(PROBE, name="probe", reset_xform_properties=False))
    box = world.scene.add(
        RigidPrim(ROOT + "/Box_B", name="box", reset_xform_properties=False)
    )
    others = [
        str(p.GetPath())
        for p in stage.GetPrimAtPath("/World/Tubes").GetChildren()
        if str(p.GetPath()) != PROBE
    ]
    others.extend(
        ROOT + "/" + v
        for v in ("Box_A", "SpareBox", "Box_ALid", "Box_BLid", "SpareBoxLid")
    )
    inventory = world.scene.add(
        RigidPrim(others, name="remaining_inventory", reset_xform_properties=False)
    )
    # Store CAD-local coordinates before physics starts. During headless simulation
    # USD child transforms can still reflect the preceding trial after a soft reset.
    nominal_box = pose(stage, ROOT + "/Box_B")
    nominal_inv = np.linalg.inv(nominal_box)
    slots = {}
    for slot in {t[1] for t in tests}:
        row = "ABCDEFGHJK".index(slot[0]) + 1
        path = f"{ROOT}/Box_B/Slots/R{row:02d}_C{int(slot[1:]):02d}"
        slots[slot] = (nominal_inv @ pose(stage, path))[:3, 3]
    nominal_floor = (
        UsdGeom.BBoxCache(0, ["default"])
        .ComputeWorldBound(stage.GetPrimAtPath(ROOT + "/Box_B/SlotFloor"))
        .ComputeAlignedRange()
        .GetMax()[2]
    )
    initial_rigids = [
        (view, *(v.copy() for v in view.get_world_poses()))
        for view in ((inventory,) if args.clamp_target_box else (box, inventory))
    ]
    world.reset()
    probeframe = pose(stage, PROBE)
    shaft = UsdGeom.Cylinder.Get(stage, PROBE + "/Body")
    shaft_base = (
        pose(stage, PROBE + "/Body")[2, 3]
        - shaft.GetHeightAttr().Get() / 2
        - probeframe[2, 3]
    )
    skin = float(
        probe.GetChild("Body").GetAttribute("physxCollision:contactOffset").Get()
    )
    material = PhysxSchema.PhysxMaterialAPI(
        stage.GetPrimAtPath("/World/Materials/M1DividerContact")
    )
    prior = material.GetCompliantContactStiffnessAttr().Get()
    material.GetCompliantContactStiffnessAttr().Set(prior * args.divider_scale)
    contacts = {}

    def receive(headers, points):
        for h in headers:
            paths = [
                str(PhysicsSchemaTools.intToSdfPath(v))
                for v in (h.collider0, h.collider1)
            ]
            if (
                not any(p.startswith(PROBE + "/") for p in paths)
                or not h.num_contact_data
            ):
                continue
            other = next(p for p in paths if not p.startswith(PROBE + "/"))
            metrics = contacts.setdefault(other, [0, 0.0, 0.0])
            for i in range(
                h.contact_data_offset, h.contact_data_offset + h.num_contact_data
            ):
                metrics[0] += 1
                metrics[1] = min(metrics[1], float(points[i].separation))
                metrics[2] += float(np.linalg.norm(points[i].impulse))

    sub = get_physx_simulation_interface().subscribe_contact_report_events(receive)
    results = []
    # Restore the whole inventory and box poses before each independent trial.
    # Use photographed local neighbors for measured trials and isolate the straddled wall in controls.
    if args.only:
        selected = set(args.only)
        if not selected.issubset(t[0] for t in tests):
            raise ValueError(
                "Unknown trial names " + str(selected - {t[0] for t in tests})
            )
        tests = [t for t in tests if t[0] in selected]
    for name, slot, offset, expected in tests:
        for view, positions, orientations in initial_rigids:
            view.set_world_poses(positions, orientations)
            view.set_velocities(np.zeros((len(positions), 6)))
        r = "ABCDEFGHJK".index(slot[0]) + 1
        group = next((a["group"] for a in attempts if a["sample_id"] == name), None)
        if group:
            park = []
            for i in range(max(0, r - 2), min(10, r + 1)):
                for j in range(max(0, int(slot[1:]) - 2), min(10, int(slot[1:]) + 1)):
                    leaf = f"/World/Tubes/Rack_B_R{i + 1:02d}_C{j + 1:02d}"
                    label = "ABCDEFGHJK"[i] + str(j + 1)
                    if label in NEIGHBOR_CAPS[group]:
                        if leaf not in inventory.prim_paths:
                            raise ValueError(
                                f"Missing photographed neighbor {label} in {group}"
                            )
                    elif leaf in inventory.prim_paths:
                        park.append(inventory.prim_paths.index(leaf))
            if park:
                # A reset-only parking area, clear of the station and other probes.
                inventory.set_world_poses(
                    positions=np.array(
                        [[2.0 + i * 0.025, 2.0, 0.01] for i in range(len(park))]
                    ),
                    indices=park,
                )
        local = slots[slot]
        initial_pos, initial_quat = box.get_world_poses()
        initial_rot = Rotation.from_quat(initial_quat[0][[1, 2, 3, 0]]).as_matrix()
        cell = initial_pos[0] + initial_rot @ local
        top = cell[2]
        floor_rel = (
            nominal_floor - (nominal_box[:3, :3] @ local + nominal_box[:3, 3])[2]
        )
        data_floor = top + floor_rel
        start = cell + offset + [0, 0, 0.024]
        vial.set_world_poses(start[None], np.array([[1.0, 0.0, 0.0, 0.0]]))
        vial.set_velocities(np.zeros((1, 6)))
        contacts.clear()
        trace = []
        for j in range(round(1.35 * args.hz)):
            xyz = vial.get_world_poses()[0][0]
            vz = vial.get_velocities()[0, 2]
            # Diagnostic axial carriage. Measured XY is held; contact determines Z.
            # The free axial DOF is released at 1.1 s. Both phases run under gravity.
            if j < round(1.1 * args.hz):
                target = max(data_floor - 0.0002, start[2] - 0.050 * (j + 1) * dt)
                force = np.clip(170 * (target - xyz[2]) - 0.8 * vz, -0.25, 0.25)
                vial.apply_forces(np.array([[0.0, 0.0, force]]))
            world.step(render=False)
            bpos, bquat = box.get_world_poses()
            rot = Rotation.from_quat(bquat[0][[1, 2, 3, 0]]).as_matrix()
            relative = (vial.get_world_poses()[0][0] - bpos[0]) @ rot - local
            # Record coordinates in world-aligned rack axes for the slot's square opening.
            rel = nominal_box[:3, :3] @ relative
            trace.append([*rel, vz])
        trace = np.asarray(trace)
        floor_contact = any(
            p.endswith("/SlotFloor") and v[2] > 0 for p, v in contacts.items()
        )
        shaft_below = trace[:, 2] + shaft_base < 0
        clearance = (
            0.012095 / 2
            - shaft.GetRadiusAttr().Get()
            - np.abs(trace[:, :2]).max(axis=1)
        )
        floor_gap = float(trace[-1, 2] - floor_rel)
        signed_overlap = any(v[1] < 0 for v in contacts.values())
        seated = (
            floor_contact
            and 0 <= floor_gap <= 0.0000475
            and shaft_below.any()
            and clearance[shaft_below].min() >= 0
            and not signed_overlap
        )
        summary = {
            "name": name,
            "slot": slot,
            "hardware_or_control": expected,
            "offset_m": offset.tolist(),
            "floor_contact": floor_contact,
            "observed": "clear" if seated else "blocked",
            "final_floor_clearance_um": floor_gap * 1e6,
            "min_floor_clearance_um": float((trace[:, 2].min() - floor_rel) * 1e6),
            "min_shaft_clearance_um": float(clearance[shaft_below].min() * 1e6)
            if shaft_below.any()
            else None,
            "final_depth_mm": float(-trace[-1, 2] * 1000),
            "contacts": contacts.copy(),
        }
        results.append(summary)
        np.save(args.output / (name + ".npy"), trace)
        print(name, summary["observed"], summary["final_depth_mm"], flush=True)
    del sub
    return {
        "trials": results,
        "profile": {
            "hz": args.hz,
            "position_iterations": args.position_iterations,
            "velocity_iterations": args.velocity_iterations,
            "contact_skin_m": skin,
            "divider_stiffness_N_m": prior * args.divider_scale,
            "target_box_clamped": args.clamp_target_box,
        },
        "source_attempts": attempts,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("controls", "attempts", "drive", "mechanisms"))
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "insertion_training/insertion_training",
    )
    p.add_argument(
        "--only",
        nargs="+",
        help="Run selected trial names with the same fixture inventory",
    )
    p.add_argument("--hz", type=int)
    p.add_argument("--position-iterations", type=int)
    p.add_argument("--velocity-iterations", type=int)
    p.add_argument("--divider-scale", type=float, default=1.0)
    p.add_argument(
        "--clamp-target-box",
        action="store_true",
        help="Diagnostic control for drift of the normally movable box relative to the carriage",
    )
    p.add_argument(
        "--experience",
        help="Optional Isaac Sim Kit experience for headless numerical checks",
    )
    p.add_argument(
        "--gain-scales", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.25, 2.0]
    )
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "limit_cpu_threads": 6,
            "extra_args": ["--/renderer/multiGpu/enabled=false"],
        },
        experience=args.experience or "",
    )
    try:
        result = physics(
            args, read_attempts(args.data) if args.mode != "mechanisms" else []
        )
        import hashlib

        result["scene_sha256"] = hashlib.sha256(args.scene.read_bytes()).hexdigest()
        (args.output / "report.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n"
        )
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        import sys

        from simulation import close_app

        close_app(app, int(sys.exc_info()[0] is not None))
