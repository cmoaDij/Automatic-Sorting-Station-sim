"""Passive, single-station GPU contact check from the very first fetched step."""

import argparse
import json
import sys
import time
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
from m2_layout import PROJECT, ROOT, SLOTS, slot_path
from m2_physics import CONTROL_HZ, PHYSICS_HZ
from m2_sort import prepare_sort_world, sort_steps, tube_path
from scipy.spatial.transform import Rotation

BOXES = [ROOT + "/Box_" + rack for rack in "AB"]
# Reproduce the original 2 reset, 12 settling and 36 uncommanded ticks.
STEPS = 2 + PHYSICS_HZ // 10


def install_stock(stage, mode, *, source_key="A/F5", vacancy="B/F6"):
    """Select stock before contact creation. Optical orders supply a labelled stage."""
    from m3_box_setup import set_world_pose
    from motion import pose

    source = tube_path(SLOTS[0])
    seated = np.linalg.solve(pose(stage, slot_path("A", 0, 0)), pose(stage, source))
    paths = {}
    for address in SLOTS:
        rack, i, j, slot = address
        key = f"{rack}/{slot}"
        path = tube_path(address)
        vial = stage.GetPrimAtPath(path)
        if (mode == "sparse" and key != source_key) or (
            mode == "dense" and key == vacancy
        ):
            if vial:
                vial.SetActive(False)
            continue
        if mode == "dense" and not vial:
            # Reference the prepared shaft, foot and cap without recooking the cylinder.
            vial = stage.OverridePrim(path)
            vial.GetReferences().AddInternalReference(source)
            seat = slot_path(rack, i, j)
            set_world_pose(stage, path, pose(stage, seat) @ seated)
            vial.GetRelationship("tube:initialSlot").SetTargets([seat])
        if vial and vial.IsActive():
            paths[key] = path
    active = {
        str(p.GetPath()) for p in stage.GetPrimAtPath("/World/Tubes").GetChildren()
    }
    if len(paths) != {"mixed": 115, "sparse": 1, "dense": 199}[mode] or active != set(
        paths.values()
    ):
        raise ValueError("Unexpected stock in the 11.8 mm passive fixture")
    return paths


def floor_heights(stage):
    """Surface heights relative to each live box origin, in metres."""
    from motion import pose
    from pxr import UsdGeom

    heights = []
    for box in BOXES:
        floor = stage.GetPrimAtPath(box + "/SlotFloor")
        local = np.linalg.solve(pose(stage, box), pose(stage, floor.GetPath()))
        heights.append(
            (local @ [0, 0, UsdGeom.Cube(floor).GetSizeAttr().Get() / 2, 1])[2]
        )

    return np.array(heights)


def geometry(stage, paths, racks):
    from pxr import PhysxSchema, UsdGeom

    floors = [stage.GetPrimAtPath(path + "/SlotFloor") for path in BOXES]
    vertices = None
    bands = []
    for path, r in zip(paths, racks, strict=True):
        vial = stage.GetPrimAtPath(path)
        PhysxSchema.PhysxContactReportAPI.Apply(vial).CreateThresholdAttr(0.0)
        foot = vial.GetChild("Foot")
        xyz = np.asarray(UsdGeom.Mesh(foot).GetPointsAttr().Get())
        tf = np.asarray(UsdGeom.Xformable(foot).GetLocalTransformation()).T
        points = xyz @ tf[:3, :3].T + tf[:3, 3]
        if vertices is None:
            vertices = points
        elif not np.array_equal(vertices, points):
            raise ValueError(f"Different foot contour at {path}")
        bands.append(
            sum(
                p.GetAttribute("physxCollision:contactOffset").Get()
                for p in (foot, floors[r])
            )
        )
    return vertices, floor_heights(stage)[racks], np.array(bands)


def gap_um(vials, boxes, vertices, heights):
    """Minimum signed distance of every authored foot vertex to its live support plane."""
    up = Rotation.from_quat(boxes[:, 3:]).as_matrix()[:, :, 2]
    local_up = Rotation.from_quat(vials[:, 3:]).inv().apply(up)
    center = np.einsum("ij,ij->i", vials[:, :3] - boxes[:, :3], up)
    return 1e6 * (center - heights + (local_up @ vertices.T).min(axis=1))


def reactions(raw, order, boxes, heights, bands):
    """Project reported normal impulses in the pre-integration box frames."""
    force, point, normal, distance, count, start = raw
    if count.sum() >= len(force):
        raise RuntimeError("Contact data capacity reached")
    sizes = count[order, 0].astype(int)
    owners = np.repeat(np.arange(len(sizes)), sizes)
    indices = np.repeat(start[order, 0] - sizes.cumsum() + sizes, sizes) + np.arange(
        len(owners)
    )
    up = Rotation.from_quat(boxes[:, 3:]).as_matrix()[owners, :, 2]
    height = np.einsum("ij,ij->i", point[indices] - boxes[owners, :3], up)
    at_floor = abs(height - heights[owners]) <= bands[owners]
    load = np.einsum("ij,ij->i", normal[indices], up) * force[indices, 0]
    support = at_floor & (load > 0)
    loads = np.bincount(owners[support], weights=load[support], minlength=len(sizes))
    separation = np.full(len(sizes), np.inf)
    np.minimum.at(separation, owners[at_floor], distance[indices[at_floor], 0] * 1e6)
    return loads.tolist(), [float(s) if np.isfinite(s) else None for s in separation]


def observe(world, paths, capacity, stream):
    import carb.settings
    from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager
    from omni.physics import tensors

    racks = np.array([int(label.startswith("B/")) for label in paths])
    vertices, heights, bands = geometry(world.stage, paths.values(), racks)
    history = []
    bodies = sensor = simulation = stock = box_ids = order = None

    def sample():
        step = world.current_time_step_index
        state = bodies.get_transforms()
        if not state.is_cuda or step != len(history) + 1:
            raise RuntimeError("Expected uninterrupted CUDA samples from warmup")
        poses = state.cpu().numpy().astype(float)
        velocity = bodies.get_velocities().cpu().numpy()
        boxes = poses[box_ids]
        gaps = gap_um(poses[stock], boxes[racks], vertices, heights)
        frame = {
            "step": step,
            "boxes": boxes.tolist(),
            "box_velocity": velocity[box_ids].tolist(),
            "vials": poses[stock].tolist(),
            "vz_mm_s": (velocity[stock, 2] * 1000).tolist(),
            "foot_um": gaps.tolist(),
            "floor_N": None,
            "pre_step": None,
            "separation_um": None,
        }
        if history:
            pre = history[-1]
            raw = [a.cpu().numpy() for a in sensor.get_contact_data(dt=1 / PHYSICS_HZ)]
            frame["pre_step"] = pre["step"]
            frame["floor_N"], frame["separation_um"] = reactions(
                raw,
                order,
                np.array(pre["boxes"])[racks],
                heights,
                bands,
            )
        stream.write(json.dumps(frame, allow_nan=False) + "\n")
        history.append(frame)
        print("Passive", step, list(paths)[gaps.argmin()], gaps.min(), flush=True)

    def warmup(_event):
        nonlocal simulation, bodies, stock, box_ids, sensor, order
        simulation = tensors.create_simulation_view("torch")
        simulation.set_subspace_roots("/")
        bodies = simulation.create_rigid_body_view([*paths.values(), *BOXES])
        indices = {p: i for i, p in enumerate(bodies.prim_paths)}
        box_ids = np.array([indices[p] for p in BOXES])
        stock = np.array([indices[p] for p in paths.values()])
        # Step one has already integrated when views first become available.
        sample()
        sensor = simulation.create_rigid_contact_view(
            list(paths.values()),
            [[BOXES[r]] for r in racks],
            max_contact_data_count=512 * len(paths),
        )
        by_sensor = {p: i for i, p in enumerate(sensor.sensor_paths)}
        order = np.array([by_sensor[p] for p in paths.values()])

    key = SimulationManager.register_callback(
        warmup, IsaacEvents.PHYSICS_WARMUP, order=-1000
    )
    try:
        world.reset()
    finally:
        SimulationManager.deregister_callback(key)
    carb.settings.get_settings().set_bool("/physics/updateToUsd", False)
    while min(history[-1]["foot_um"]) >= 0 and len(history) < STEPS:
        if len(history) > 1:
            world.step(render=False)
        capacity.sample()
        sample()
    return history


def run(args, mode):
    """Exercise the sort reset without sending an arm or gripper command."""
    if args.envs != 1:
        raise ValueError("Use --envs 1 for the single stationary fixture")
    started = time.monotonic()
    args.grip_routes = (
        PROJECT / "MyResults/M2/corner_grip_20261210/registered_sort_route.json"
    )
    args.contact_rack, args.contact_slot = "A", "F5"
    opts = SimpleNamespace(
        backend="gpu-pgs",
        destination="A/G5",
        cases=None,
        scanner_checkpoint=None,
        checkpoint_at_reader=False,
        transport_hz=None,
    )
    world, api, colliders, capacity, [(ns, origin)] = prepare_sort_world(args, opts)
    with ExitStack() as stack:
        tx = sort_steps(
            args, opts, world, api, colliders, capacity, ns, origin, started, stack
        )
        stack.callback(tx.close)
        next(tx)
        # The sort view targets the mixed stock. Measure only active native bodies after composition.
        world.scene.remove_object("vials_World", registry_only=True)
        paths = install_stock(world.stage, mode)
        trace = stack.enter_context(
            (args.output / "trace.jsonl").open("x", buffering=1)
        )
        history = observe(world, paths, capacity, trace)
        if (
            api.GetTimeStepsPerSecondAttr().Get() != PHYSICS_HZ
            or api.GetSolverTypeAttr().Get() != "PGS"
            or not api.GetEnableGPUDynamicsAttr().Get()
            or api.GetEnableCCDAttr().Get()
        ):
            raise RuntimeError("Expected CUDA PGS at 480 Hz without CCD")
        gaps = np.array([frame["foot_um"] for frame in history])
        loads = history[-1]["floor_N"]
        report = {
            "scene": str(args.scene),
            "stock": mode,
            "addresses": list(paths),
            "paths": paths,
            "physics_hz": PHYSICS_HZ,
            "control_hz": CONTROL_HZ,
            "partitions": api.GetGpuMaxNumPartitionsAttr().Get(),
            "position_min": api.GetMinPositionIterationCountAttr().Get(),
            "last_step": len(history),
            "crossings": [
                k for k, gap in zip(paths, gaps.min(axis=0), strict=True) if gap < 0
            ],
            "min_gap_um": gaps.min(),
            "final_range_um": [gaps[-1].min(), gaps[-1].max()],
            "final_supported": None if loads is None else sum(f > 0 for f in loads),
            "gpu_buffers": capacity.buffers,
            "elapsed_s": time.monotonic() - started,
        }
        (args.output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    from m2_run import execute

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stock", required=True, choices=("sparse", "mixed", "dense"))
    options, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    execute(lambda args: run(args, options.stock), pgs_trials=True)
