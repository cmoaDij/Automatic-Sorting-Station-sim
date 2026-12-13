"""Verify continuous EW-3200 sorting transactions on the registered M2 fixture."""

import argparse
import hashlib
import itertools
import json
import sys
import time
from contextlib import ExitStack
from copy import copy
from pathlib import Path

import numpy as np
from m2_jaw import LostCarriedTube, set_width_target, smooth_fraction
from m2_layout import LIGHTS, PROJECT, ROOT, SLOTS, positions, vision_geometry
from m2_physics import (
    CONTROL_HZ,
    PHYSICS_HZ,
    GpuCapacityMonitor,
    configure_gpu_contacts,
    prepare_colliders,
)
from m2_retention import MIN_FINGER_NORMAL_N
from m2_sort_batch import SCAN_OFFSETS, replica_case
from scipy.spatial.transform import Rotation
from simulation.config import ARM_RAMP_TIME_S, ramped_path_times


def tube_path(address):
    rack, row, col, _ = address
    return f"/World/Tubes/Rack_{rack}_R{row + 1:02d}_C{col + 1:02d}"


def scanner_return_index(model, plan, outbound, scene, destination):
    """Stop the reverse leg at the CAD-checked waypoint above the transfer."""
    qualification = plan.get("sort_qualification", {})
    if "scanner_departure" not in qualification:
        origins = np.array([model.flange(q)[:3, 3] for q in outbound])
        rise = np.flatnonzero(np.linalg.norm(origins[:, :2] - origins[0, :2], axis=1) <= 0.0005)
        return int(rise[np.argmax(origins[rise, 2])])

    departure = qualification["scanner_departure"]
    local = Path(departure["route"]).read_bytes()
    [source_route] = json.loads(local)
    [reference] = json.loads((PROJECT / qualification["reference_route"]).read_bytes())
    entry = next(row["stop"] for row in reference["observation_moves"] if row["phase"] == "scanner_entry")
    corridor = reference["return_path"][departure["reference_clearance_index"]:entry + 1]
    end = departure["end"]
    prefix = source_route["return_path"][:end + 1]
    index = qualification["rack_clearance_index"]
    if (qualification["status"] != "cad_route_verified" or qualification["destination"] != destination
            or qualification["source"] != f"{plan['rack']}/{plan['slot']}"
            or qualification["scene_sha256"] != hashlib.sha256(scene.read_bytes()).hexdigest()
            or departure["route_sha256"] != hashlib.sha256(local).hexdigest()
            or not 0 <= end < index < len(outbound)
            or not np.array_equal(outbound[:end + 1], prefix)
            or not np.array_equal(outbound[index:], corridor)
            or not np.array_equal(outbound[end:index + 1], np.linspace(prefix[-1], corridor[0], index - end + 1))
            or not np.array_equal(plan["return_path"][len(outbound):], outbound[index:-1][::-1])):
        raise ValueError("Scanner departure, reverse corridor or order differs from the checked route")
    return index


def world_matrix(position, quaternion):
    matrix = np.eye(4)
    matrix[:3, 3] = position
    matrix[:3, :3] = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
    return matrix


def sort_light_readback(stage, namespace, intensities):
    """Read the live USD light values without reapplying the requested gain."""
    from pxr import UsdLux

    readback = {path: UsdLux.LightAPI(stage.GetPrimAtPath(path)).GetIntensityAttr().Get()
                for path in intensities}
    diffuser = stage.GetAttributeAtPath(namespace + "/Materials/LampDiffuser/Preview.inputs:emissiveColor")
    return {"intensities": readback, **({"diffuser_emissive_rgb": list(diffuser.Get())} if diffuser else {})}


def commands(model, path, linear_speed, joint_speed, rate=240):
    path = np.asarray(path)
    xyz = np.array([model.flange(q)[:3, 3] for q in path])
    duration = np.maximum(
        np.linalg.norm(np.diff(xyz, axis=0), axis=1) / linear_speed,
        np.max(abs(np.diff(path, axis=0)), axis=1) / joint_speed,
    )
    keep = np.r_[True, duration > 1e-10]
    path, duration = path[keep], duration[keep[1:]]
    if not len(duration):
        return path
    times = np.r_[0.0, np.cumsum(duration)]
    progress = ramped_path_times(times[-1], 1 / rate, ARM_RAMP_TIME_S)
    return np.column_stack([np.interp(progress, times, axis) for axis in path.T])


def prepare_sort_world(args, options):
    import carb.settings
    from isaacsim.core.api import World
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.utils.stage import (
        create_new_stage,
        get_current_stage,
        open_stage,
    )
    from pxr import PhysxSchema, UsdGeom

    gpu = options.backend == "gpu-pgs"
    hz = PHYSICS_HZ if gpu else 3840
    scene_path = str(args.scene.resolve())
    replicas = len(options.cases or ())
    if replicas:
        from m2_native import clone_replicas

        if not create_new_stage():
            raise OSError("Could not create the cloned workstation stage.")
        stage = get_current_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = "/World/envs"
        first = root + "/env_0"
        UsdGeom.Xform.Define(stage, first).GetPrim().GetReferences().AddReference(scene_path, "/World")
        for path in ("/Physics", "/SDGS", "/Lighting/Ambient", "/Lighting/Key"):
            stage.GetPrimAtPath(first + path).SetActive(False)
        for path in ("/Physics", "/Lighting/Ambient", "/Lighting/Key"):
            stage.DefinePrim("/World" + path).GetReferences().AddReference(scene_path, "/World" + path)
        collider_record = prepare_colliders(stage, first)

        # Physics replication uses the source lane's contact report settings.
        sources = {source for source, _, _ in options.cases}
        for address in SLOTS:
            path = first + tube_path(address).removeprefix("/World")
            vial = stage.GetPrimAtPath(path)
            if vial:
                rack, _, _, slot = address
                if f"{rack}/{slot}" in sources:
                    PhysxSchema.PhysxContactReportAPI.Apply(vial).CreateThresholdAttr(0.)
                elif vial.HasAPI(PhysxSchema.PhysxContactReportAPI):
                    vial.RemoveAPI(PhysxSchema.PhysxContactReportAPI)
    elif not open_stage(scene_path):
        raise OSError(args.scene)

    SimulationManager.enable_fabric(True)
    settings = carb.settings.get_settings()
    settings.set_bool("/physics/fabricUpdateTransformations", True)
    # Preserve more scanner pixels for the small printed QR modules.
    settings.set_int("/rtx/post/dlss/execMode", 2)
    world = World(physics_dt=1 / hz, rendering_dt=1 / 30, stage_units_in_meters=1,
                  physics_prim_path="/World/Physics", set_defaults=False,
                  backend="torch" if gpu else "numpy", device="cuda:0" if gpu else "cpu")
    stage = world.stage
    stage.SetEditTarget(stage.GetSessionLayer())
    api = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
    if not replicas:
        stage.GetPrimAtPath("/World/SDGS").SetActive(False)
    if gpu:
        configure_gpu_contacts(api, replicas=max(1, replicas), max_velocity_iterations=args.max_velocity_iterations)
        if replicas:
            # Keep the first lane at the registered origin and the second outside its room.
            offsets = np.zeros((replicas, 3))
            offsets[:, 1] = 10.0 * np.arange(replicas)
            paths, origins = clone_replicas(stage, root, replicas, spacing=0.0, position_offsets=offsets)
        else:
            collider_record = prepare_colliders(stage)
    elif (api.GetTimeStepsPerSecondAttr().Get() != hz or not api.GetEnableCCDAttr().Get()
          or api.GetEnableGPUDynamicsAttr().Get()):
        raise ValueError("Use the calibrated 3,840 Hz CPU CCD scene.")

    lanes = list(zip(paths, origins, strict=True)) if replicas else [("/World", np.zeros(3))]
    capacity = GpuCapacityMonitor(stage) if gpu else None
    return world, api, (collider_record if gpu else None), capacity, lanes


def step_transactions(world, transactions):
    """Resume each active transaction once per shared PhysX step."""
    active = list(enumerate(transactions))
    results = [None] * len(active)
    elapsed = 0.
    while active:
        waiting = []
        for lane, transaction in active:
            try:
                transaction.send(elapsed)
            except StopIteration as completed:
                results[lane] = completed.value
            else:
                waiting.append((lane, transaction))
        if waiting:
            start = time.perf_counter()
            world.step(render=False)
            elapsed = time.perf_counter() - start
        active = waiting
    return results


def run(args, options):
    import carb.settings
    from motion import MotionError
    from simulation.results import write_json

    started = time.perf_counter()
    exchange_assets = None
    stock_mode = getattr(options, "m4_placement_stock", None)
    if stock_mode:
        from m2_layout import INSTALLATIONS
        from m4_curriculum import PICKUP_SCENE
        from m4_place_inventory import VACATE_TARGET_ONLY, author_placement_inventory

        base = args.scene.resolve()
        nominal = PROJECT / PICKUP_SCENE
        translated = base != nominal
        if translated and base not in {nominal.with_name(f"{name}.usda") for name in INSTALLATIONS if name != "observed"}:
            raise ValueError("Placement inventory trials require a registered station installation")
        options = copy(options)
        options.m4_overview_scene = args.scene
        source = f"{args.contact_rack}/{args.contact_slot}"
        options.m4_placement_fixture = author_placement_inventory(
            args.output / "placement_fixture", source, options.destination, mode=stock_mode, base_scene=base,
        )
        if getattr(options, "m4_case", None):
            from m4_stock_grid import verify_fixture

            verify_fixture(options.m4_case, options.m4_placement_fixture)
        if translated or stock_mode != VACATE_TARGET_ONLY:
            [route] = json.loads(args.grip_routes.read_text())
            checked = route["sort_qualification"]
            if (checked["status"] != "cad_route_verified" or checked["source"] != source
                    or checked["destination"] != options.destination
                    or checked["scene_sha256"] != options.m4_placement_fixture["scene_sha256"]):
                raise ValueError("The checked placement route belongs to a different stock fixture or order")
        args = copy(args)
        args.scene = Path(options.m4_placement_fixture["scene"])
    elif getattr(options, "m4_exchange_plan", None):
        from m3_exchange import create_exchange_scene
        from m4_exchange_route import build_exchange_sort_route

        if not args.grip_routes:
            raise ValueError("The shared chain requires the registered pickup and scanner route")
        exchange_assets = create_exchange_scene(
            args.scene, args.output / "exchange_station.usda", options.m4_exchange_plan,
            load="partial" if options.m4_exchange_vials else "empty",
            vial_count=options.m4_exchange_vials or None,
        )
        options = copy(options)
        options.m4_overview_scene = args.scene
        args = copy(args)
        args.scene = exchange_assets.scene
        route = getattr(options, "m4_development_exchange_route", None)
        if route is None:
            [route] = json.loads(args.grip_routes.read_text())
        if "exchange_transit" in route:
            if route["exchange_transit"]["scene_sha256"] != hashlib.sha256(args.scene.read_bytes()).hexdigest():
                raise ValueError("The prepared exchange route names different scene assets")
            bridge = [route]
        else:
            bridge = build_exchange_sort_route(args.scene, route_path=args.grip_routes)
        args.grip_routes = args.output / "exchange_sort_route.json"
        write_json(args.grip_routes, bridge)
    world, api, colliders, capacity, lanes = prepare_sort_world(args, options)
    transactions = []
    # Deleting a render product can invalidate active physics views in Isaac Sim.
    with ExitStack() as camera_cleanup:
        for lane, (namespace, origin) in enumerate(lanes):
            lane_args, lane_options = args, options
            if options.cases:
                lane_args, lane_options = copy(args), copy(options)
                source, lane_options.destination, scan_offset = options.cases[lane]
                lane_args.contact_rack, lane_args.contact_slot = source.split("/")
                if scan_offset is not None:
                    lane_options.scan_offset = scan_offset
                lane_args.output = args.output / f"station_{lane:02d}"
                lane_args.output.mkdir()
            transactions.append(sort_steps(lane_args, lane_options, world, api, colliders, capacity,
                                           namespace, origin, started, camera_cleanup))
        try:
            # Each lane first registers its own views. The shared reset initializes all of them.
            for transaction in transactions:
                next(transaction)
            if exchange_assets:
                from m3_exchange import register_exchange

                primary = world.scene.get_object("sort_arm_World")
                exchange = register_exchange(world, exchange_assets, primary=primary)
            world.reset()
            if exchange_assets:
                exchange_start = shared_start_sha256(exchange)
            carb.settings.get_settings().set_bool("/physics/updateToUsd", False)
            try:
                results = step_transactions(world, transactions)
            except (LostCarriedTube, MotionError):
                if not (exchange_assets or getattr(options, "m4_case", None)):
                    raise
                results = [json.loads((args.output / "report.json").read_text())]
                if results[0]["status"] != "blocked":
                    raise
            if exchange_assets and results[0]["status"] != "m4_ready":
                finish_shared_chain(args.output, results[0], exchange, capacity, colliders, exchange_start)
        finally:
            for transaction in transactions:
                transaction.close()

    if getattr(options, "m4_case", None) and not options.m4_preflight:
        write_m4_sort_case(args.output, options.m4_case, results[0], exchange_assets is not None)

    if options.cases:
        elapsed = time.perf_counter() - started
        verified = sum(result["status"] == "placed_verified" for result in results)
        write_json(args.output / "replicas.json", {
            "replicas": len(results), "wall_s": elapsed, "physics_steps": world.current_time_step_index,
            "verified": verified, "verified_sorts_per_hour": 3600 * verified / elapsed,
            "gpu_buffers": capacity.buffers,
            "runs": [{"report": f"station_{lane:02d}/report.json", "status": result["status"],
                      "source": result["source"], "destination": result["destination"],
                      "last_step": result["phases"][-1]["step"]} for lane, result in enumerate(results)],
        })


def write_m4_sort_case(output, case, sort, shared_exchange):
    from m4_curriculum import digest
    from m4_evaluate import case_actors
    from simulation.results import write_json

    chain = json.loads((output / "chain.json").read_text()) if shared_exchange else None
    success = sort["status"] == "placed_verified" and (chain is None or chain["status"] == "chain_verified")
    actors = sort["m4"]["actors_sha256"]
    initial = sort["m4"]["initial_state_sha256"]
    result = {
        "case_id": case["case_id"], "success": success, "split": case["split"],
        "source": case["source"], "destination": case["destination"], "load": case["load"],
        "address": case["destination"], "phase": sort["phases"][-1]["phase"] if chain is None else chain["status"],
        "reason": None if success else sort.get("reason", chain and chain.get("reason", chain["status"])),
        "backend": sort["backend"], "physics_hz": sort["physics_hz"], "control_hz": sort["control_hz"],
        "initial_state_sha256": digest([initial, chain["exchange_initial_state_sha256"]]) if chain else initial,
        "reset_count": 1,
        "effective_heatmap_bias_mm": sort["m4"]["heatmap_bias_mm"],
        "actor_sha256": case_actors(case, actors),
    }
    if shared_exchange:
        from m4_chain_campaign import exchange_plan_for_case

        result["exchange_plan_sha256"] = hashlib.sha256(exchange_plan_for_case(case).read_bytes()).hexdigest()
    if case.get("panel") == "switch":
        switch = sort["m4"].get("placement_switch", {})
        result.update({
            key: switch.get(key)
            for key in ("initial_state_sha256", "approach_sha256", "initial_public_without_heatmap_sha256",
                        "initial_heatmap_sha256", "selected_address")
        })
    if case.get("panel") in ("drift", "grid") and case.get("skill") == "place":
        result["placement_start_sha256"] = sort["m4"].get("placement_start_sha256")
    if "placement_grid" in sort:
        from m4_stock_grid import native_files

        result["native_files_sha256"] = native_files(output, sort)
        result["stock_paths"] = sort["placement_grid"]["stock_paths"]
    write_json(output / "case_result.json", result)


def shared_start_sha256(exchange):
    from m4_switch import tensor_sha256

    values = [exchange.opposite.get_joint_positions(), exchange.opposite.get_joint_velocities()]
    for box in exchange.boxes:
        views = (box.body, box.lid) if box.tube_view is None else (box.body, box.lid, box.tube_view)
        for view in views:
            values.extend((*view.get_world_poses(), view.get_velocities()))
    return tensor_sha256(*values)


def finish_shared_chain(output, sort, exchange, capacity, colliders, initial_sha256):
    from m3_exchange import execute_exchange
    from simulation.results import write_json

    receipt = {"status": "sort_blocked", "reset_count": 1, "sort": "report.json",
               "sort_final_step": sort["phases"][-1]["step"], "exchange": None,
               "exchange_initial_state_sha256": initial_sha256}
    if sort["status"] == "placed_verified":
        folder = output / "exchange"
        folder.mkdir()
        result = execute_exchange(exchange, folder, capacity, colliders=colliders, shared=True)
        receipt.update(
            status="chain_verified" if result["status"] == "exchange_verified" else "exchange_blocked",
            exchange="exchange/report.json",
            exchange_entry_step=result["entry_world_step"],
            exchange_final_step=exchange.world.current_time_step_index,
        )
        if result["status"] == "blocked":
            receipt["reason"] = result["reason"]
    write_json(output / "chain.json", receipt)


def sort_steps(args, options, world, api, collider_record, capacity, namespace, origin, started, camera_cleanup):
    import cv2
    from isaacsim.core.prims import Articulation, RigidPrim
    from m2_cycle import cycle_steps
    from m2_demonstration import joint_sample
    from m2_demonstration import save as save_demonstration
    from m2_pick import dense_scene
    from m2_seated_height import top
    from m2_slot_faces import box_local_bounds
    from motion import MotionError, Planner, pose
    from omni.physx import get_physx_simulation_interface
    from omni.physx.bindings._physx import ContactEventType
    from piper_eaik import AnalyticPiper
    from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdUtils
    from simulation.results import write_json
    from simulation.scene import prepare_scanner

    gpu = options.backend == "gpu-pgs"
    rate = CONTROL_HZ if gpu else 240
    hz = PHYSICS_HZ if gpu else 3840
    if gpu:
        import torch

        def command_array(values):
            return torch.as_tensor(values, device="cuda:0", dtype=torch.float32)

        def host(values):
            return values.cpu().numpy()

        clip = torch.clamp
    else:
        command_array = host = np.asarray
        clip = np.clip

    if not args.grip_routes:
        raise ValueError("Supply a checked grip and scanner approach with --grip-routes.")
    plans = json.loads(args.grip_routes.read_text())
    plan = next(row for row in plans if (row["rack"], row["slot"]) == (args.contact_rack, args.contact_slot))
    source = next((r, i, j, name) for r, i, j, name in SLOTS if (r, name) == (plan["rack"], plan["slot"]))
    destination = next((slot for slot in SLOTS if f"{slot[0]}/{slot[3]}" == options.destination), None)
    if destination is None or destination == source:
        raise ValueError("Choose a distinct destination in rack/slot format, such as A/G5.")
    placement_fixture = getattr(options, "m4_placement_fixture", None)
    transfer_profile = None
    if getattr(options, "m4_place_transfer", None):
        from m4_place_transfer import checked_profile, plan_transfer

        base_scene = Path(placement_fixture["base_scene"]) if placement_fixture else args.scene
        removed = placement_fixture["destination_vial_prim"] if placement_fixture and placement_fixture["deactivated_addresses"] else None
        transfer_profile = checked_profile(
            options.m4_place_transfer, PROJECT, base_scene, args.grip_routes, options.destination,
            source_address=f"{source[0]}/{source[3]}", removed_destination_vial_prim=removed,
        )
        if "scan_offset_deg" in transfer_profile and transfer_profile["scan_offset_deg"] != options.scan_offset:
            raise ValueError("The checked transfer requires its recorded live scanner angle")
    checkpoint = None
    if options.scanner_checkpoint:
        [record] = json.loads(options.scanner_checkpoint.read_text())
        if (record["rack"], record["slot"]) != (source[0], source[3]):
            raise ValueError("The recorded scanner checkpoint must belong to the requested vial.")
        checkpoint = next(s for s in record["jaw_cycle"]["observation_replay"] if s["phase"] == "scanner_entry")
    elif options.checkpoint_at_reader:
        raise ValueError("A reader initialization requires a recorded scanner checkpoint.")

    authored = getattr(options, "authored_stage", None) or Usd.Stage.Open(str(args.scene.resolve()))
    source_prim, dest_prim = tube_path(source), tube_path(destination)
    source_vial, dest_vial = (authored.GetPrimAtPath(path) for path in (source_prim, dest_prim))
    if not source_vial or not source_vial.IsActive() or (dest_vial and dest_vial.IsActive()):
        raise ValueError("The source must be authored and the destination must be vacant.")
    place_switch = getattr(options, "m4_place_switch", None)
    development_switch = False
    if place_switch:
        from m4_place_switch import (
            DEVELOPMENT_PAIR,
            DEVELOPMENT_STOCK,
            PAIR,
            SOURCE,
            cell_floor_loads,
            decide,
            plan_branches,
            save_postscan_state,
        )

        development_switch = place_switch in DEVELOPMENT_PAIR
        pair = DEVELOPMENT_PAIR if development_switch else PAIR
        trains_switch = options.m4_train_chain == "place"
        if (not gpu or f"{source[0]}/{source[3]}" != SOURCE or place_switch not in pair
                or options.destination != place_switch or not (options.m4_place_actor or trains_switch)
                or options.scan_only or args.lift_only or checkpoint or options.cases
                or any(options.m4_heatmap_bias_mm)):
            raise ValueError("Placement switch needs a continuous, unbiased F5 sort and a placement policy.")
        pair_addresses = {f"{slot[0]}/{slot[3]}": slot for slot in SLOTS if f"{slot[0]}/{slot[3]}" in pair}
        if any(authored.GetPrimAtPath(tube_path(slot)) for slot in pair_addresses.values()):
            raise ValueError("Both CAD cells must be vacant at the placement switch start.")
    model = AnalyticPiper(authored)
    cells = positions(authored)
    guard, _, _ = dense_scene(authored, model, cells, source_prim, full_stock=False)
    guard.target_box = box_path = f"{ROOT}/Box_{destination[0]}"
    guard.source_floor = f"{ROOT}/Box_{source[0]}/SlotFloor"
    planner = Planner(model, guard)
    floor_path = box_path + "/SlotFloor"
    floor_height = top(authored, floor_path)
    cell = cells[SLOTS.index(destination)]
    box = pose(authored, box_path)
    rack_geometry = vision_geometry(authored)["rack"]
    radius = rack_geometry["shaft_radius_m"]
    inner_lo, inner_hi = box_local_bounds(authored, box_path, cell, rack_geometry["clear_width_m"], rack_geometry["pitch_m"])
    opening = model.opening(plan["entry_gap_m"])
    closing = model.opening(plan["closed_gap_m"])
    scanner_stop = next(view["stop"] for view in plan["observation_moves"] if view["phase"] == "scanner_entry")
    outbound = np.asarray(plan["return_path"][: scanner_stop + 1])
    rack_clear = scanner_return_index(model, plan, outbound, args.scene, options.destination)

    stage = world.stage
    transport_hz = options.transport_hz or hz

    def stage_path(path):
        return namespace + path.removeprefix("/World")

    suffix = namespace.rsplit("/", 1)[1]
    arm = world.scene.add(Articulation(stage_path(ROOT + "/Robot"), name=f"sort_arm_{suffix}",
                                       reset_xform_properties=False))
    stock_paths = stage_path("/World/Tubes/Rack_.*")
    authored_stock = authored.GetPrimAtPath("/World/Tubes")
    inactive_stock = any(prim.GetName().startswith("Rack_") and not prim.IsActive()
                         for prim in authored_stock.GetAllChildren())
    if placement_fixture or getattr(options, "m4_exchange_plan", None) or inactive_stock:
        # Derivatives deactivate selected vials. Register only their active bodies.
        stock_paths = [stage_path(str(prim.GetPath())) for prim in authored_stock.GetChildren()
                       if prim.GetName().startswith("Rack_")]
    tubes = world.scene.add(RigidPrim(stock_paths, name=f"vials_{suffix}",
                                      reset_xform_properties=False))
    finger_paths = sorted(model.fingers)
    source_box = f"{ROOT}/Box_{source[0]}"
    filter_paths = [*finger_paths, *dict.fromkeys((source_box, box_path))]
    if not options.cases:
        for vial in stage.GetPrimAtPath("/World/Tubes").GetChildren():
            if str(vial.GetPath()) == source_prim and not gpu:
                PhysxSchema.PhysxContactReportAPI.Apply(vial).CreateThresholdAttr(0.0)
            elif vial.HasAPI(PhysxSchema.PhysxContactReportAPI):
                vial.RemoveAPI(PhysxSchema.PhysxContactReportAPI)
    if gpu:
        target_view = world.scene.add(RigidPrim(
            stage_path(source_prim), name=f"sort_contact_{suffix}", reset_xform_properties=False,
            track_contact_forces=True, contact_filter_prim_paths_expr=[stage_path(path) for path in filter_paths],
            max_contact_count=512,
        ))
    target_id = PhysicsSchemaTools.sdfPathToInt(source_prim)
    floor_id = PhysicsSchemaTools.sdfPathToInt(floor_path)
    fingers = {PhysicsSchemaTools.sdfPathToInt(path): path.rsplit("/", 1)[1] for path in model.fingers}
    force = {}
    support = set()
    step_hz = hz

    def on_contact(headers, points):
        for h in headers:
            for actor, other, own_shape, other_shape in (
                (h.actor0, h.actor1, h.collider0, h.collider1),
                (h.actor1, h.actor0, h.collider1, h.collider0),
            ):
                if actor != target_id:
                    continue
                data = points[h.contact_data_offset : h.contact_data_offset + h.num_contact_data]
                lost = h.type == ContactEventType.CONTACT_LOST
                if other in fingers and "/InnerPad_" in str(PhysicsSchemaTools.intToSdfPath(other_shape)):
                    key = (fingers[other], own_shape, other_shape)
                    if lost:
                        force.pop(key, None)
                    elif data:
                        force[key] = step_hz * sum(abs(np.dot(p.impulse, p.normal)) for p in data)
                if other_shape == floor_id:
                    if lost or not any(np.dot(p.impulse, p.impulse) > 0 for p in data):
                        support.discard(own_shape)
                    else:
                        support.add(own_shape)

    physics = get_physx_simulation_interface()
    subscription = None if gpu else physics.subscribe_contact_report_events(on_contact)
    yield
    paths = ["/World" + path.removeprefix(namespace) for path in tubes._physics_view.prim_paths]
    if development_switch:
        expected = {str(prim.GetPath()) for prim in authored_stock.GetChildren() if prim.GetName().startswith("Rack_")}
        if len(paths) != DEVELOPMENT_STOCK or set(paths) != expected:
            raise RuntimeError("The registered B placement switch requires all 115 authored vials")
    if placement_fixture:
        from m4_place_inventory import VIAL_PATHS

        if set(paths) != {VIAL_PATHS[address] for address in placement_fixture["occupied_after"]}:
            raise RuntimeError("The live inventory differs from the vacated fixture record")
    target_index = [paths.index(source_prim)]
    axes = [arm.dof_names.index(name) for name in model.arm_names]
    jaws = [arm.dof_names.index(name) for name in ("gripper", "gripper_joint1", "gripper_joint2")]
    driven = axes + jaws
    control_axes, control_jaws, control_driven = axes, jaws, driven
    if gpu:
        control_axes = torch.tensor(axes, device="cuda:0")
        control_jaws = torch.tensor(jaws, device="cuda:0")
        control_driven = torch.tensor(driven, device="cuda:0")
    closed = command_array([[closing]])
    report = {"scene": str(args.scene.resolve()), "source": f"{source[0]}/{source[3]}",
              "destination": options.destination, "stock": len(paths), "physics_hz": hz,
              "backend": options.backend, "control_hz": rate,
              "free_transport_hz": transport_hz,
              "mode": "scanner_checkpoint" if checkpoint else "continuous", "status": "started", "phases": []}
    side_light = getattr(options, "m4_side_light", None)
    if side_light is not None:
        from simulation.lighting import apply_light_scale

        profile = apply_light_scale(stage, 1.0, LIGHTS[side_light], root=namespace)
        report["illumination"] = {"light": side_light, "applied_at_step": world.current_time_step_index,
                                  **profile}
    if placement_fixture:
        report["placement_fixture"] = {
            "receipt": "placement_fixture/inventory.json",
            "scene_sha256": placement_fixture["scene_sha256"],
            "deactivated_addresses": placement_fixture["deactivated_addresses"],
        }
        if getattr(options, "m4_case", None):
            from m4_campaign import file_sha256

            report["placement_grid"] = {
                "case_id": options.m4_case["case_id"], "reset_count": 1, "stock_paths": paths,
                "schedule_file_sha256": file_sha256(options.m4_case_file),
                "route_sha256": file_sha256(args.grip_routes),
            }
    if gpu:
        if not target_view.get_world_poses()[0].is_cuda or not api.GetEnableGPUDynamicsAttr().Get():
            raise RuntimeError("The M2 GPU sort requires PhysX GPU dynamics and CUDA tensors.")
        report["gpu"] = torch.cuda.get_device_name()
        report["station_prim"] = namespace
        report["station_origin_m"] = list(origin)
        report["max_velocity_iterations"] = api.GetMaxVelocityIterationCountAttr().Get()
        report["colliders"] = collider_record
        report["gpu_buffers"] = capacity.buffers
        report["contact_source"] = "PhysX Direct GPU contact tensors with CUDA pad filtering"

    for _ in range(hz // 40):
        yield
    sleeping = 0
    if not gpu:
        # The CPU fixture can sleep correctly seated neighboring vials.
        stock_pos, _ = tubes.get_world_poses()
        stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        stock_floor = {rack: top(authored, f"{ROOT}/Box_{rack}/SlotFloor") for rack in "AB"}
        for path, xyz in zip(paths, stock_pos, strict=True):
            if path != source_prim and abs(xyz[2] - stock_floor[path.split("_")[1]]) <= 0.0000475:
                physics.put_to_sleep(stage_id, PhysicsSchemaTools.sdfPathToInt(path))
                sleeping += 1
    report["resting_stock_sleep_count"] = sleeping
    report["timing_s"] = timing = {"load_and_reset": time.perf_counter() - started, "physics": 0.,
                                  "route_precheck": 0., "render": 0., "decode": 0.}

    def phase(name, **data):
        if gpu:
            capacity.sample()
        row = {"phase": name, "step": world.current_time_step_index, "simulation_s": world.current_time,
               "elapsed_wall_s": time.perf_counter() - started, **data}
        if side_light is not None:
            row["illumination_readback"] = sort_light_readback(stage, namespace, profile["intensities"])
        report["phases"].append(row)
        print(name, {key: value for key, value in data.items() if key != "sample"}, flush=True)
        write_json(args.output / "report.json", report)

    def q():
        return host(arm.get_joint_positions(joint_indices=axes)[0])

    def tube():
        pos, rot = tubes.get_world_poses(indices=target_index)
        return world_matrix(host(pos[0]) - origin, host(rot[0]))

    def box_pose(view=None):
        pos, rot = (box_view if view is None else view).get_world_poses()
        return world_matrix(host(pos[0]) - origin, host(rot[0]))

    def sample():
        pos = tube()
        if gpu:
            positions = gpu_contact.joint_positions()
            pad_load = gpu_contact.pad_loads(positions)
            measured = host(positions[0])
            joints, sliders = measured[axes], measured[jaws]
        else:
            joints, sliders = q(), host(arm.get_joint_positions(joint_indices=jaws)[0])
            pad_load = {name: sum(v for (finger, _, _), v in force.items() if finger == name)
                        for name in sorted(fingers.values())}
        active = ([finger for finger, load in pad_load.items() if load >= MIN_FINGER_NORMAL_N]
                  if gpu else [finger for finger, load in pad_load.items() if load > 0])
        return {"tube_z_m": float(pos[2, 3]), "tube_world_xyz_m": pos[:3, 3].tolist(),
                "tube_axis": pos[:3, 2].tolist(), "q_rad": joints.tolist(),
                "jaw_positions_m": sliders.tolist(), "contact_fingers": active,
                "contact_pad_fingers": active, "bottom_over_mouth_m": float(pos[2, 3] - cells[SLOTS.index(source), 2]),
                "pad_normal_load_N": pad_load,
                "destination_box_world_xyz_m": box_pose()[:3, 3].tolist()}

    def gripping():
        if gpu:
            return gpu_contact.gripping()
        return any(value > 0 for value in force.values())

    # The fixture is a live rigid body. Read its settled transform for final alignment.
    box_view = RigidPrim(stage_path(box_path), name=f"destination_box_{suffix}", reset_xform_properties=False)
    box_view.initialize()
    if gpu:
        from m2_sort_contacts import SortContacts

        gpu_contact = SortContacts(authored, model, arm, target_view, filter_paths, source_prim, hz, origin)
        if not checkpoint:
            source_view = box_view if source_box == box_path else RigidPrim(
                stage_path(source_box), name=f"source_box_{suffix}", reset_xform_properties=False,
            )
            if source_view is not box_view:
                source_view.initialize()
            report["initial_vial_floor_load_N"] = gpu_contact.floor_load(source_box, box_pose(source_view))
    demo = []

    def record_control():
        observation, action = joint_sample(arm, axes, jaws, model.closed_gap)
        demo.append((world.current_time_step_index, len(report["phases"]) - 1, observation, action))

    scanner = prepare_scanner(authored if options.cases else stage, source_prim, report)
    report["scan"]["read_camera"] = stage_path(scanner.reader.SCANNER_CAMERA)

    def scan_approach(start, payload):
        at = model.flange(start)
        band = (np.linalg.solve(scanner.world_from_scanner, at @ payload) @ [0, 0, 0.0172, 1])[:3]
        advance_m = max(0.0, -band[2] - scanner.distance - 0.015)
        point = at[:3, 3] + advance_m * scanner.world_from_scanner[:3, 2]
        path = planner.cartesian(start, point, at[:3, :3], closing, holding=payload)
        return path, advance_m

    overlay = None
    pickup_overlay = None
    clearance_profile = getattr(options, "m4_clearance_profile", None)

    def training_measure(kind, address, horizon):
        target_cell = cells[SLOTS.index(address)]
        selected_box_path = f"{ROOT}/Box_{address[0]}"
        initial_box = pose(authored, selected_box_path)
        selected_box = source_view if kind == "pick" else box_view
        if clearance_profile:
            from m4_chain_train import clearance_potential

            cell_local = np.linalg.solve(initial_box, np.r_[target_cell, 1.])[:3]
            drift = np.asarray(clearance_profile["observed_release_drift_box_xy_m"])

        def measure(nominal):
            live_box = box_pose(selected_box)
            offset = live_box[:3, 3] - initial_box[:3, 3]
            measured = sample()
            tip = np.asarray(measured["tube_world_xyz_m"])
            flange = model.flange(np.asarray(measured["q_rad"]))[:3, 3]
            next_flange = model.flange(nominal)[:3, 3]
            relative = tip - target_cell - offset
            stock, _ = tubes.get_world_poses()
            movement = host(stock[neighbor_indices]) - origin - starting_stock[neighbor_indices] - offset
            neighbor = np.linalg.norm(movement, axis=1).max(initial=0.0)
            pad_loads = measured["pad_normal_load_N"]
            feature = overlay.tensor(np.r_[
                relative / 0.05, (tip - flange) / 0.10, list(pad_loads.values()),
                neighbor / 0.01, min(overlay.tick / horizon, 1.0), (next_flange - flange)[:2] / 0.01,
            ])[None]
            if kind == "pick":
                lift = (tip[2] - starting_stock[target_index[0], 2] - offset[2]) / 0.036
                progress = np.clip(lift, 0.0, 1.0)
                potential = progress * (1.0 + np.exp(-np.linalg.norm(relative[:2]) / 0.001))
            else:
                absolute_goal = np.r_[target_cell[:2], floor_height + 0.002] + offset
                potential = -np.linalg.norm(tip - absolute_goal) / 0.036
                if clearance_profile:
                    rotation = live_box[:3, :3].T
                    foot = rotation @ (tip - live_box[:3, 3]) - cell_local
                    axis = rotation @ measured["tube_axis"]
                    potential += clearance_potential(foot, axis, inner_lo, inner_hi, radius, drift)
            return feature, overlay.tensor([potential - 0.05 * neighbor / 0.001])

        return measure

    def finish_training(placed):
        report["m4"]["training"]["result"] = overlay.training.finish(placed, args.output)
        write_json(args.output / "report.json", report)

    try:
        preset = None
        if checkpoint:
            start = np.asarray(checkpoint["q_rad"])
            target_pose = world_matrix(checkpoint["tube_world_xyz_m"], checkpoint["tube_world_quat_wxyz"])
            if options.checkpoint_at_reader:
                payload = np.linalg.solve(model.flange(start), target_pose)
                preset = scan_approach(start, payload)
                start = preset[0][-1]
                target_pose = model.flange(start) @ payload
                report["checkpoint_prepared_at_reader"] = True
            arm.set_joint_positions(command_array(start[None]), joint_indices=axes)
            arm.set_joint_positions(command_array([checkpoint["jaw_positions_m"]]), joint_indices=jaws)
            arm.set_joint_velocities(command_array(np.zeros((1, len(driven)))), joint_indices=driven)
            rot = Rotation.from_matrix(target_pose[:3, :3]).as_quat(scalar_first=True)
            tubes.set_world_poses(command_array(target_pose[None, :3, 3]), command_array(rot[None]), indices=target_index)
            tubes.set_velocities(command_array(np.zeros((1, 6))), indices=target_index)
        else:
            if (getattr(options, "m4_zero_residual", False) or getattr(options, "m4_pick_actor", None)
                    or getattr(options, "m4_place_actor", None) or getattr(options, "m4_train_chain", None)):
                from m4_sort_policy import SortResidual

                overview_scene = getattr(options, "m4_overview_scene", args.scene)
                overlay = SortResidual(world, arm, axes, jaws, model, authored, stage_path, overview_scene,
                                       options, args.output, args.render_scale, jaw_bounds=(closing, opening),
                                       overview_path=args.overview_catalog, light=side_light or "reference")
                camera_cleanup.callback(overlay.close)

                start_state = hashlib.sha256()
                for array in (
                    arm.get_joint_positions(), arm.get_joint_velocities(), *tubes.get_world_poses(),
                    tubes.get_velocities(), *box_view.get_world_poses(), box_view.get_velocities(),
                ):
                    start_state.update(host(array).tobytes())
                report["m4"] = {"actors_sha256": overlay.actor_hashes, "trace": overlay.trace.name,
                                "heatmap_bias_mm": options.m4_heatmap_bias_mm,
                                "initial_state_sha256": start_state.hexdigest()}
                if side_light is not None or args.overview_catalog is not None:
                    report["m4"]["survey_overview"] = overlay.overview_record
                if overlay.training is not None:
                    checkpoints = {"pick": options.m4_pick_checkpoint, "place": options.m4_place_checkpoint}
                    report["m4"]["training"] = {
                        "skills": list(overlay.training.trainers), "seed": options.m4_training_seed,
                        "input_checkpoints_sha256": {skill: hashlib.sha256(checkpoints[skill].read_bytes()).hexdigest()
                                                     if checkpoints[skill] else None
                                                     for skill in overlay.training.trainers},
                    }
                    if clearance_profile:
                        overlay.training.adapt_placement_y()
                        report["m4"]["training"].update(split="train", clearance_profile=clearance_profile)
                    stock, _ = tubes.get_world_poses()
                    starting_stock = host(stock).copy() - origin
                    neighbor_indices = [i for i, path in enumerate(paths) if path != source_prim]
                survey = overlay.overviews[0]
                pregrasp = np.asarray(plan["pregrasp_joints"])
                if "survey_to_pick" in plan:
                    bridge = np.asarray(plan["survey_to_pick"])
                    if not (np.allclose(bridge[0], survey) and np.allclose(bridge[-1], pregrasp)):
                        raise MotionError("The M4 checked bridge does not connect survey to pickup")
                    route = np.vstack([survey, *(planner.joint(a, b, opening)[1:]
                                                 for a, b in itertools.pairwise(bridge))])
                else:
                    route = planner.joint(survey, pregrasp, opening)
                for node in route:
                    jacobian = np.vstack(model.point_jacobians(node, model.flange(node)[:3, 3]))
                    if np.linalg.cond(jacobian) > 30:
                        raise MotionError("The M4 survey-to-pick route is ill-conditioned.")
                # Initialize only the unladen arm at the episode's survey start.
                # The subsequent approach, pickup, scanner and release share live contact history.
                arm.set_joint_positions(command_array(survey[None]), joint_indices=control_axes)
                arm.set_joint_positions(command_array([[opening, opening / 2, -opening / 2]]),
                                        joint_indices=control_jaws)
                arm.set_joint_velocities(command_array(np.zeros((1, len(driven)))), joint_indices=control_driven)
                arm.set_joint_position_targets(command_array(survey[None]), joint_indices=control_axes)
                set_width_target(arm, control_jaws, command_array([[opening]]), model.padded_jaw)
                approach_limits = arm.get_max_efforts(joint_indices=control_driven)

                def approach_drive(target):
                    arm.set_joint_position_targets(target[None], joint_indices=control_axes)
                    gravity = arm.get_generalized_gravity_forces(joint_indices=control_driven)
                    arm.set_joint_efforts(clip(gravity, -approach_limits, approach_limits), joint_indices=control_driven)
                    for _ in range(hz // rate):
                        yield

                for _ in range(round(0.6 * rate)):
                    yield from approach_drive(command_array(survey))
                phase("m4_registered", **overlay.register())
                if getattr(options, "m4_preflight", False):
                    report["status"] = "m4_ready"
                    phase("m4_preflight_complete")
                    return report
                for target in command_array(commands(model, route, 0.072, 0.54, rate)):
                    yield from approach_drive(target)
                for _ in range(rate // 8):
                    yield from approach_drive(command_array(pregrasp))
                pickup_measure = None
                if overlay.training is not None and overlay.training.active("pick"):
                    from m4_live import pickup_program

                    schedule, _, _ = pickup_program(model, plan, rate, args.hold_seconds)
                    pickup_measure = training_measure("pick", source, len(schedule))
                overlay.begin("pick", source, pregrasp, pickup_measure)
                pickup_payload = None

                def pickup_overlay(target, width, stage):
                    nonlocal pickup_payload
                    lifting = stage == "lift"
                    if lifting and pickup_payload is None:
                        pickup_payload = np.linalg.solve(model.flange(q()), tube())
                    return overlay.command(target, width, refine=not lifting,
                                           adjust_jaw=stage in ("descent", "settle"),
                                           check=lambda candidate, gap: guard.first_collision(
                                               candidate, gap, holding=pickup_payload, fingers_touch=not lifting))

            phase("pickup")
            pickup_plan = {**plan, "observation_moves": ()}
            pickup_time = time.perf_counter()
            pickup = yield from cycle_steps(world, arm, model, pickup_plan, hz, sample, arm_gravity_control=True,
                           lift_only=True, hold_s=args.hold_seconds, control_hz=rate,
                           command_array=command_array,
                           record_control=record_control if options.record_demo else None,
                           pickup_overlay=pickup_overlay, at_pregrasp=overlay is not None)
            timing["pickup"] = time.perf_counter() - pickup_time
            report["pickup"] = pickup
            if not pickup["cleared_mouth_while_gripped"]:
                raise LostCarriedTube("The vial did not clear its source slot under opposed pad contact.")
            phase("lift_verified", sample=sample())
            if args.lift_only:
                report["status"] = "lift_verified"
                phase("pickup_complete")
                return report

        arm.set_max_efforts(command_array(np.full((1, 2), model.padded_jaw.slider_effort_limit_n)),
                            joint_indices=control_jaws[1:])
        limits = arm.get_max_efforts(joint_indices=control_driven)
        set_width_target(arm, control_jaws, closed, model.padded_jaw)
        report["drive_timing"] = drive_timing = {"physics_step_s": 0., "grip_check_s": 0., "grip_checks": 0}

        def drive(target, carrying, physics_hz=hz):
            nonlocal step_hz
            step_hz = physics_hz
            arm.set_joint_position_targets(target[None], joint_indices=control_axes)
            gravity = arm.get_generalized_gravity_forces(joint_indices=control_driven)
            arm.set_joint_efforts(clip(gravity, -limits, limits), joint_indices=control_driven)
            if options.record_demo:
                record_control()
            for _ in range(physics_hz // rate):
                step_started = time.perf_counter()
                if physics_hz == hz:
                    elapsed = yield
                else:
                    physics.simulate(1.0 / physics_hz, world.current_time)
                    physics.fetch_results()
                    elapsed = time.perf_counter() - step_started
                stepped = time.perf_counter()
                drive_timing["physics_step_s"] += elapsed
                if carrying:
                    retained = gripping()
                    drive_timing["grip_check_s"] += time.perf_counter() - stepped
                    drive_timing["grip_checks"] += 1
                    if not retained:
                        raise LostCarriedTube(f"Lost carrying contact at step {world.current_time_step_index}.")
            timing["physics"] = drive_timing["physics_step_s"] + drive_timing["grip_check_s"]
            if gpu:
                capacity.sample()

        def move(path, carrying=True, speed=0.072, free_transport=True):
            targets = command_array(commands(model, path, speed, 0.54, rate))
            for i, target in enumerate(targets, 1):
                yield from drive(target, carrying, transport_hz if free_transport else hz)
                if i % rate == 0:
                    write_json(args.output / "progress.json", {"phase": report["phases"][-1]["phase"],
                               "motion_s": i / rate, "planned_s": len(targets) / rate,
                               "step": world.current_time_step_index})

        def hold(target, seconds, carrying):
            target = command_array(target)
            for _ in range(round(seconds * rate)):
                yield from drive(target, carrying)

        def held():
            return np.linalg.solve(model.flange(q()), tube())

        def checked(path, width, payload):
            check_started = time.perf_counter()
            path = np.asarray(path)
            for a, b in itertools.pairwise(path):
                count = max(1, int(np.ceil(np.max(abs(b - a)) / 0.007)))
                for node in np.linspace(a, b, count + 1)[1:]:
                    tip = model.flange(node)[:3, 3]
                    if np.linalg.cond(np.vstack(model.point_jacobians(node, tip))) > 30:
                        raise MotionError("The selected route is ill-conditioned.")
                    guard.require_clear(node, width, holding=payload)
            timing["route_precheck"] += time.perf_counter() - check_started
            return path

        entry = outbound[-1]
        if checkpoint:
            yield from hold(start if preset else entry, 0.125, False)
        else:
            phase("scanner_approach", sample=sample())
            yield from move(checked(np.vstack((q(), outbound)), closing, held()))
            yield from hold(entry, 0.125, True)
        if len(sample()["contact_pad_fingers"]) != 2:
            raise LostCarriedTube("The scanner-entry pose did not retain opposed pad contact.")

        if preset:
            presentation, advance_m = preset
        else:
            presentation, advance_m = scan_approach(q(), held())
            phase("scanner_presentation", scanner_advance_mm=1000 * advance_m)
            yield from move(checked(presentation, closing, held()), speed=0.040)
        read_pose = presentation[-1]
        if not preset:
            yield from hold(read_pose, 0.125, True)
        from simulation.cameras import Camera

        camera = Camera(world, report["scan"]["read_camera"], scanner.resolution)
        camera_cleanup.callback(camera.close)
        detector = cv2.QRCodeDetector()
        report["scan"]["observations"] = []
        phase("scan", sample=sample())
        scan_offsets = SCAN_OFFSETS if options.scan_offset is None else (options.scan_offset,)
        report["scan"]["offsets_deg"] = list(scan_offsets)
        for angle in scan_offsets:
            stop = read_pose + np.array([0, 0, 0, 0, 0, np.deg2rad(angle)])
            if angle:
                yield from move(checked((q(), stop), closing, held()))
                yield from hold(stop, 0.125, True)
            render_count = camera.rendered_frames
            attempts = []
            initial_renders = min(6, options.scan_frames)
            for renders in (initial_renders, options.scan_frames - initial_renders):
                if renders <= 0:
                    break
                render_started = time.perf_counter()
                frame = camera.capture(renders)
                timing["render"] += time.perf_counter() - render_started
                decode_started = time.perf_counter()
                payload = scanner.reader.decode_frame(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), detector, scanner.contrast)
                timing["decode"] += time.perf_counter() - decode_started
                attempts.append({"rendered_frames": camera.rendered_frames - render_count, "code": payload})
                if payload == scanner.expected_qr:
                    break
            filename = f"scanner_{angle:+03d}.png"
            if not cv2.imwrite(str(args.output / filename), frame):
                raise OSError(f"Could not save {filename}.")
            report["scan"]["observations"].append({"offset_deg": angle, "code": payload, "frame": filename,
                                                   "requested_renders": options.scan_frames,
                                                   "rendered_frames": camera.rendered_frames - render_count,
                                                   "attempts": attempts, "physics_step": world.current_time_step_index})
            if payload == scanner.expected_qr:
                report["scan"].update(code=payload, matched_offset_deg=angle, frame=filename)
                break
            write_json(args.output / "report.json", report)
        else:
            raise MotionError("The scanner found no matching code from the checked nominal presentation.")
        camera.pause()
        phase("read_verified", code=payload, offset_deg=angle, sample=sample())
        if development_switch:
            report["m4"]["postscan_state"] = save_postscan_state(
                args.output, world.current_time_step_index, paths, arm, tubes, source_view, box_view,
            )
        if options.scan_only:
            report["status"] = "scan_verified"
            phase("scan_complete")
            return report

        if angle:
            yield from move(checked((q(), read_pose), closing, held()))
        current = q()
        payload_at_reader = held()
        phase("return", sample=sample())
        back = np.vstack((current, presentation[::-1], outbound[rack_clear:][::-1]))
        yield from move(checked(back, closing, held()))
        phase("return_clear", sample=sample(),
              flange_relative_base_shift_mm=1000 * float(np.linalg.norm(
                  (held() - payload_at_reader)[:3, 3],
              )))

        def target_bottom(height):
            live = box_pose()
            reference = np.r_[alignment_cell[:2], floor_height + height]
            return (live @ np.linalg.solve(box, np.r_[reference, 1.0]))[:3]

        alignment_cell = cell
        if place_switch:
            pair_centers = {address: cells[SLOTS.index(slot)] for address, slot in pair_addresses.items()}
            alignment_cell = np.mean(list(pair_centers.values()), axis=0)
        carried = held()
        if transfer_profile:
            source_hash = transfer_profile["report_sha256"]
            geometry = {key: transfer_profile[key] for key in ("pitch_deg", "yaw_deg", "alignment_over_mouth_m")}
            xyz, rotations = tubes.get_world_poses()
            guard.update_tubes({path: world_matrix(point - origin, rotation)
                                for path, point, rotation in zip(paths, host(xyz), host(rotations), strict=True)})
            transfer = plan_transfer(
                planner, checked, q(), carried, target_bottom(cell[2] - floor_height),
                box_pose()[:3, 2], closing, **geometry,
            )
            report["m4"]["placement_transfer"] = {
                "geometry_report_sha256": source_hash, **geometry,
                "checked_path_knots": [len(path) for path in transfer[:3]],
            }
            phase("placement_transfer", sample=sample())
            yield from move(transfer.source_pitch, speed=0.018)
            yield from move(transfer.transfer, speed=0.035)
            phase("align", sample=sample())
            yield from move(transfer.coupled_alignment, speed=0.018)
            q_above = transfer.coupled_alignment[-1]
        else:
            near = model.flange(q())
            shift = target_bottom(0) - tube()[:3, 3]
            hover = near[:3, 3] + np.r_[shift[:2], 0.0]
            hover_path = planner.cartesian(q(), hover, near[:3, :3], closing, holding=carried)
            yield from move(hover_path, speed=0.035)
            yield from hold(q(), 0.15, True)

            # The live tensor transform is a simulation reference for this feasibility run.
            carried = held()
            current_tube = tube()
            up = box_pose()[:3, 2]
            correction, _ = Rotation.align_vectors(up[None], current_tube[:3, 2][None])
            attitude = correction.as_matrix() @ model.flange(q())[:3, :3]
            above = target_bottom(current_tube[2, 3] - floor_height)
            q_above = model.solve(above - attitude @ carried[:3, 3], attitude, q())
            phase("align", sample=sample())
            align_path = checked((q(), q_above), closing, carried)
            yield from move(align_path, speed=0.018)
        yield from hold(q_above, 0.15, True)
        carried = held()
        attitude = model.flange(q())[:3, :3]
        if gpu or transport_hz != hz:
            mouth_xyz = target_bottom(cell[2] - floor_height + 0.002) - attitude @ carried[:3, 3]
            entry_path = planner.cartesian(q(), mouth_xyz, attitude, closing, holding=carried)
            phase("above_slot", sample=sample())
            yield from move(checked(entry_path, closing, carried), speed=0.025)
            yield from hold(entry_path[-1], 0.125, True)
            carried = held()
            attitude = model.flange(q())[:3, :3]
        if place_switch:
            stock_xyz, stock_rotation = tubes.get_world_poses()
            guard.update_tubes({path: world_matrix(xyz - origin, rotation)
                                for path, xyz, rotation in zip(paths, host(stock_xyz), host(stock_rotation), strict=True)})
            live_box = box_pose()
            live_from_authored = live_box @ np.linalg.inv(box)
            mouth_z = cell[2] + 0.002
            goals = {address: (live_from_authored @ np.r_[center[:2], mouth_z, 1.0])[:3]
                     for address, center in pair_centers.items()}
            midpoint = np.mean(list(goals.values()), axis=0)
            branches = plan_branches(planner, checked, q(), carried, attitude, closing, midpoint, goals)
            physical_state = (stock_xyz, stock_rotation, tubes.get_velocities(),
                              *box_view.get_world_poses(), box_view.get_velocities())
            features = None
            if trains_switch:
                overlay.begin("place", destination, q())
                features = training_measure("place", destination, 1)(entry_path[-1])
            placement = decide(overlay, place_switch, entry_path[-1], branches, physical_state=physical_state,
                               approach=[path.tolist() for path in (back, hover_path, align_path, entry_path)],
                               training_features=features)
            report["m4"]["placement_switch"] = placement
            phase("placement_switch", requested=place_switch, branch=placement["branch_address"], sample=sample())
            branch = placement["branch_address"]
            if branch is None:
                raise MotionError("The placement actor did not choose a forward lateral branch.")
            bridge_path = np.asarray(branches["branches"][branch]["joints_rad"])
            yield from move(bridge_path, speed=0.012, free_transport=False)
            yield from hold(bridge_path[-1], 0.125, True)
            carried = held()
            attitude = model.flange(q())[:3, :3]
            alignment_cell = pair_centers[branch]
        release_xyz = target_bottom(0.002) - attitude @ carried[:3, 3]
        insertion = planner.cartesian(q(), release_xyz, attitude, closing, fine=True, holding=carried)
        checked(insertion, closing, carried)
        scheduled = getattr(options, "m4_case", None)
        if scheduled and scheduled.get("panel") in ("drift", "grid") and scheduled.get("skill") == "place":
            from m4_switch import tensor_sha256

            report["m4"]["placement_start_sha256"] = tensor_sha256(
                arm.get_joint_positions(), arm.get_joint_velocities(),
                *tubes.get_world_poses(), tubes.get_velocities(),
                *box_view.get_world_poses(), box_view.get_velocities(),
            )
        phase("insert", sample=sample())
        insertion_goal = insertion[-1]
        if overlay is None or place_switch:
            yield from move(insertion, speed=0.012, free_transport=False)
        else:
            placement_targets = commands(model, insertion, 0.012, 0.54, rate)
            placement_measure = None
            if overlay.training is not None and overlay.training.active("place"):
                placement_measure = training_measure("place", destination, len(placement_targets))
            overlay.begin("place", destination, q(), placement_measure)
            for requested in placement_targets:
                insertion_goal, _ = overlay.command(
                    requested, closing, refine=True, adjust_jaw=False,
                    check=lambda candidate, gap: guard.first_collision(candidate, gap, holding=carried),
                )
                yield from drive(command_array(insertion_goal), True)
        yield from hold(insertion_goal, 0.125, True)
        before = sample()
        if len(before["contact_pad_fingers"]) != 2:
            raise LostCarriedTube("The vial reached the release pose without opposed contact.")
        if transfer_profile:
            carried = held()
            release_pose = q()
            for width in np.linspace(closing, opening, 9):
                guard.require_clear(release_pose, width, holding=carried)
        phase("release", sample=before)
        release_target = command_array(insertion_goal)
        for fraction in np.linspace(0, 1, rate // 4 + 1)[1:]:
            width = closing + (opening - closing) * smooth_fraction(fraction)
            set_width_target(arm, control_jaws, command_array([[width]]), model.padded_jaw)
            yield from drive(release_target, False)
        yield from hold(insertion_goal, 0.15, False)
        guard.update_tubes({path: pose(authored, path) for path in paths} | {source_prim: tube()})
        withdraw = planner.cartesian(q(), model.flange(q_above)[:3, 3], attitude, opening)
        checked(withdraw, opening, None)
        yield from move(withdraw, carrying=False, speed=0.020, free_transport=False)
        phase("withdrawn", sample=sample())

        def seating_frame(center, lower, upper):
            target_frame = box.copy()
            target_frame[:3, 3] = center
            return np.linalg.solve(box, target_frame), lower, upper

        seating_cells = {options.destination: seating_frame(cell, inner_lo, inner_hi)}
        if place_switch:
            seating_cells = {
                address: seating_frame(center, *box_local_bounds(authored, box_path, center,
                                                                    rack_geometry["clear_width_m"], rack_geometry["pitch_m"]))
                for address, center in pair_centers.items()
            }
        steady_by_cell = {address: [] for address in seating_cells}
        for _ in range(20):
            yield from hold(withdraw[-1], 1 / 30, False)
            live_box = box_pose()
            if place_switch:
                floors = cell_floor_loads(gpu_contact, box_path, live_box, seating_cells)
            else:
                floor_load = gpu_contact.floor_load(box_path, live_box) if gpu else float(bool(support))
                floors = {options.destination: floor_load}
            observed_tube = tube()
            for address, (slot_in_box, lower, upper) in seating_cells.items():
                rel = np.linalg.solve(live_box @ slot_in_box, observed_tube)
                foot, axis = rel[:3, 3], rel[:3, 2]
                slope = axis[:2] / axis[2]
                at_mouth = foot[:2] - foot[2] * slope
                extent = radius * np.sqrt(1 + slope * slope)
                margin = np.minimum(np.minimum(at_mouth, foot[:2]) - extent - lower,
                                    upper - np.maximum(at_mouth, foot[:2]) - extent).min()
                steady_by_cell[address].append((foot, foot + 0.0436 * axis, float(margin), floors[address], float(axis[2])))

        def seating_result(steady):
            motion = np.linalg.norm(np.ptp(np.array([[a, b] for a, b, _, _, _ in steady]), axis=0), axis=1).max()
            score = {"observed_s": len(steady) / 30, "minimum_cad_wall_margin_mm": 1000 * min(row[2] for row in steady),
                     "floor_contact_samples": sum(row[3] > 0 for row in steady), "motion_mm": float(1000 * motion),
                     "final_shaft_axis": tube()[:3, 2].tolist()}
            if gpu:
                score["mean_floor_load_N"] = float(np.mean([row[3] for row in steady]))
            stable = motion < 0.0000475 and all(margin >= 0 and supported and dz > 0
                                                for _, _, margin, supported, dz in steady)
            return score, stable

        measured_seats = {address: seating_result(steady) for address, steady in steady_by_cell.items()}
        report["seating"], seated = measured_seats[options.destination]
        if place_switch:
            supported_cells = [address for address, (_, stable) in measured_seats.items() if stable]
            selected = supported_cells[0] if len(supported_cells) == 1 else None
            placement.update(selected_address=selected, success=selected == branch == place_switch,
                             seats={address: score for address, (score, _) in measured_seats.items()})
            if selected is not None and not placement["success"]:
                raise MotionError(f"The placement switch seated the vial at {selected}, with {place_switch} ordered.")
            if seated and selected is None:
                raise MotionError("Placement seating did not identify one supporting CAD cell.")
        if not seated:
            raise MotionError("The released vial did not meet supported stable seating in the addressed CAD slot.")
        if options.record_demo:
            save_demonstration(args.output / "demonstration.npz", demo, hz)
            report["demonstration"] = {
                "file": "demonstration.npz", "samples": len(demo), "arm_joint_order": model.arm_names,
                "observation": ["joint_position_rad", "joint_velocity_rad_s", "jaw_width_m"],
                "action": ["joint_position_target_rad", "jaw_width_target_m"],
                "scanner_frames": report["scan"]["observations"],
            }
        report["status"] = "placed_verified"
        timing["total"] = time.perf_counter() - started
        write_json(args.output / "inventory.json", {"code": payload, "source": report["source"],
                                                   "destination": options.destination, "status": "placed_verified"})
        phase("verified")
        if overlay is not None and overlay.training is not None:
            finish_training(True)
        return report
    except (LostCarriedTube, MotionError) as error:
        report["status"] = "blocked"
        report["reason"] = str(error)
        phase("blocked", reason=str(error), sample=sample())
        if place_switch and "placement_switch" in report.get("m4", {}):
            report["m4"]["placement_switch"]["reason"] = str(error)
            write_json(args.output / "report.json", report)
            if trains_switch:
                finish_training(False)
            return report
        if overlay is not None and overlay.training is not None and overlay.training.has_decisions():
            finish_training(False)
            return report
        if getattr(options, "m4_case", None) or (options.cases and overlay is not None):
            return report
        raise
    finally:
        del subscription


if __name__ == "__main__":
    from m2_run import execute
    from m4_exchange_route import DEVELOPMENT_FIXTURE, load_development_exchange_route

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--destination", default="A/G5")
    parser.add_argument("--scanner-checkpoint", type=Path)
    parser.add_argument("--checkpoint-at-reader", action="store_true",
                        help="Initialize the recorded grasp at the checked reading pose for a short trial.")
    parser.add_argument("--transport-hz", type=int, choices=(480, 960),
                        help="Use fewer CPU CCD substeps on checked free-space motions only.")
    parser.add_argument("--backend", choices=("gpu-pgs", "cpu-ccd"))
    parser.add_argument("--scan-frames", type=int, default=24, choices=range(1, 25), metavar="1..24")
    parser.add_argument("--scan-offset", type=int, choices=SCAN_OFFSETS,
                        help="Try one live scanner pose at the requested wrist offset for a timing comparison.")
    parser.add_argument("--case", dest="cases", action="append", type=replica_case,
                        metavar="SOURCE:DESTINATION[@DEGREES]",
                        help="Run one or two independent cloned stations on one GPU.")
    parser.add_argument("--scan-only", action="store_true", help="Stop after a verified live scanner read.")
    parser.add_argument("--record-demo", action="store_true", help="Save encoder feedback and targets from a verified GPU sort.")
    parser.add_argument("--m4-zero-residual", action="store_true", help="Run the state-matched M4 scripted control.")
    parser.add_argument("--m4-pick-actor", type=Path, help="Frozen M4 pickup actor for the local descent and grip.")
    parser.add_argument("--m4-place-actor", type=Path, help="Frozen M4 placement actor for the final insertion.")
    parser.add_argument("--m4-train-chain", choices=("pick", "place", "both"),
                        help="Collect one continuous transaction with the current policies and update the selected skills.")
    parser.add_argument("--m4-pick-checkpoint", type=Path, help="Resume the M4 pickup optimizer and actor.")
    parser.add_argument("--m4-place-checkpoint", type=Path, help="Resume the M4 placement optimizer and actor.")
    parser.add_argument("--m4-training-seed", type=int, default=0, help="Seed fresh M4 continuous policies.")
    parser.add_argument("--m4-heatmap-bias-mm", type=float, nargs=2, metavar=("X", "Y"), default=(0.0, 0.0),
                        help="Apply a fixed in-rack wrist target offset to both M4 phases.")
    parser.add_argument("--m4-side-light", choices=tuple(LIGHTS),
                        help="Use the measured side-lamp gain and its archived wrist survey views.")
    parser.add_argument("--m4-exchange-plan", type=Path,
                        help="After nominal sorting, run the M3 exchange on the same live station.")
    parser.add_argument("--m4-exchange-vials", type=int, choices=(0, 6), default=0)
    parser.add_argument("--m4-exchange-fixture", choices=(DEVELOPMENT_FIXTURE,),
                        help="Use the checked A/F6 to A/G6 empty development exchange fixture.")
    parser.add_argument("--m4-case-file", type=Path, help="An M4 evaluation schedule")
    parser.add_argument("--m4-case-id", help="Case ID in the M4 evaluation schedule")
    parser.add_argument("--m4-place-switch", choices=("A/G5", "A/G6", "B/F5", "B/F6"),
                        help="Select between two vacant cells from a common live post-scan pose.")
    parser.add_argument("--m4-adapt-place-heatmap", action="store_true",
                        help="Adapt only the place actor's heatmap readout using the live seating verdict.")
    parser.add_argument("--m4-place-clearance-from", type=Path, nargs=2, metavar=("PLAN", "RECEIPT"),
                        help="Continue placement PPO on verified stock with a private wall-clearance reward.")
    parser.add_argument("--m4-place-transfer", type=Path,
                        help="Use a CAD-checked alternate approach from the live scanner-return grasp.")
    stock = parser.add_mutually_exclusive_group()
    stock.add_argument("--m4-vacate-destination", dest="m4_placement_stock", action="store_const", const="vacate_target_only",
                       help="Create a fresh development fixture with the ordered target empty.")
    stock.add_argument("--m4-placement-stock", choices=("sparse_destination", "dense_destination"),
                       help="Create a checked development fixture with sparse or dense target neighbors.")
    parser.add_argument("--m4-preflight", action="store_true",
                        help="Stop after the registered survey and checked start of the M4 transaction.")
    parser.add_argument("--m4-record-observations", action="store_true",
                        help="Save the public survey, wrist RGB and paired encoders for offline policy replay.")
    options, sys.argv[1:] = parser.parse_known_args()
    if options.backend == "gpu-pgs" and options.transport_hz:
        parser.error("--transport-hz is only available with the CPU CCD profile.")
    options.backend = options.backend or ("cpu-ccd" if options.transport_hz else "gpu-pgs")
    if options.cases and (len(options.cases) > 2 or options.backend != "gpu-pgs" or options.scanner_checkpoint):
        parser.error("Supply one or two --case routes with the continuous GPU PGS backend.")
    m4_actor = options.m4_pick_actor or options.m4_place_actor
    m4 = options.m4_zero_residual or m4_actor or options.m4_train_chain
    if options.m4_record_observations and not (
        options.m4_pick_actor and options.m4_place_actor and not options.m4_place_switch
    ):
        parser.error("Wrist replay requires both inference actors on a continuous development sort")
    if options.m4_zero_residual and (m4_actor or options.m4_train_chain):
        parser.error("Specify the M4 scripted control or the frozen actors for one run.")
    if m4 and (options.backend != "gpu-pgs" or options.scanner_checkpoint):
        parser.error("M4 requires a continuous GPU PGS sort from a live pickup.")
    if options.m4_side_light is not None and not m4:
        parser.error("A measured M4 side-light setting requires an M4 sort.")
    if not np.linalg.norm(options.m4_heatmap_bias_mm) < 6.0 or (any(options.m4_heatmap_bias_mm) and not m4):
        parser.error("M4 heatmap bias must have length below 6 mm and requires an M4 sort.")
    if options.m4_train_chain and (options.scan_only or options.cases):
        parser.error("M4 continuous training requires a single complete sorting transaction.")
    if options.m4_exchange_plan and (not m4 or options.scan_only or options.cases):
        parser.error("Shared exchange requires one complete M4 sort")
    if options.m4_exchange_vials and not options.m4_exchange_plan:
        parser.error("Provide --m4-exchange-plan to select an exchange load")
    if options.m4_exchange_fixture and (
        not options.m4_exchange_plan or options.m4_case_file or options.m4_train_chain
        or options.checkpoint_at_reader or options.record_demo
    ):
        parser.error("The exchange fixture requires one unscheduled continuous development sort and its exchange plan")
    if bool(options.m4_case_file) != bool(options.m4_case_id):
        parser.error("Provide both --m4-case-file and --m4-case-id")
    if options.m4_case_file and (not m4 or options.m4_train_chain or options.scan_only or options.cases):
        parser.error("An M4 evaluation case requires one complete inference transaction")
    if options.m4_place_switch and (
        not (options.m4_place_actor or options.m4_train_chain == "place")
        or options.destination != options.m4_place_switch or options.m4_train_chain in ("pick", "both")
        or options.scan_only or options.cases or options.m4_exchange_plan or any(options.m4_heatmap_bias_mm)
    ):
        parser.error("Use a placement actor or nominal placement training on the matching switch job")
    development_switch = bool(options.m4_place_switch and options.m4_place_switch.startswith("B/"))
    if development_switch and (
        not options.m4_place_actor or options.m4_pick_actor or options.m4_train_chain
        or options.m4_side_light is not None or options.scan_offset != 0 or options.scan_frames != 24
        or not (options.m4_case_file or options.m4_preflight)
    ):
        parser.error("The B/F5–B/F6 switch needs a scheduled development order or preflight with the reference scan")
    if options.m4_adapt_place_heatmap and not (
        options.m4_place_switch and options.m4_train_chain == "place" and options.m4_place_checkpoint
    ):
        parser.error("Heatmap readout adaptation requires switch training from a place checkpoint")
    if options.m4_place_clearance_from and not (
        options.m4_train_chain == "place" and options.m4_place_checkpoint and options.m4_pick_actor
        and options.m4_placement_stock in ("sparse_destination", "dense_destination")
    ):
        parser.error("Clearance training requires a placement checkpoint, a frozen pickup actor and checked stock")
    if options.m4_place_transfer and (
        not m4 or options.m4_place_switch or options.m4_exchange_plan or options.m4_case_file
        or options.scan_only or options.cases
    ):
        parser.error("Use the checked transfer in a single continuous M4 development sort")
    if options.m4_placement_stock and (
        not m4 or options.m4_place_switch or options.m4_exchange_plan
        or options.scan_only or options.cases
    ):
        parser.error("Use derivative stock in a single continuous M4 sort")
    if options.m4_place_transfer and options.m4_placement_stock not in (None, "vacate_target_only"):
        parser.error("Use the checked direct route for a sparse or dense destination fixture")
    if options.m4_preflight and (not m4 or options.scan_only
                                 or options.m4_train_chain and not options.m4_place_clearance_from
                                 or options.m4_case_file and not options.m4_placement_stock):
        parser.error("The M4 preflight runs before training or evaluation")
    for skill, actor, checkpoint in (("pick", options.m4_pick_actor, options.m4_pick_checkpoint),
                                     ("place", options.m4_place_actor, options.m4_place_checkpoint)):
        trains = options.m4_train_chain in (skill, "both")
        if (checkpoint and not trains) or (actor and trains):
            parser.error(f"Use a training checkpoint when updating the M4 {skill} policy and an actor when evaluating it.")

    def operation(args):
        if options.m4_place_switch and ((args.contact_rack, args.contact_slot) != ("A", "F5") or args.lift_only):
            raise ValueError("The placement switch requires a fresh live scan of A/F5")
        if development_switch:
            from m4_campaign import file_sha256
            from m4_place_switch import development_binding

            binding = development_binding(options.m4_case_file)
            if (args.envs != 1 or args.render_scale != 1 or args.hold_seconds != 0.5
                    or args.overview_catalog is not None or args.max_velocity_iterations is not None
                    or args.scene.resolve() != (PROJECT / binding["scene"]).resolve()
                    or not args.grip_routes or args.grip_routes.resolve() != (PROJECT / binding["route_file"]).resolve()
                    or file_sha256(args.scene) != binding["scene_sha256"]
                    or file_sha256(args.grip_routes) != binding["route_file_sha256"]
                    or file_sha256(options.m4_place_actor) != binding["actor_sha256"]):
                raise ValueError("The B placement switch requires the registered authored fixture, route and actor")
        if (options.m4_place_transfer or options.m4_placement_stock) and (
            args.lift_only or not (args.contact_rack and args.contact_slot and args.grip_routes)
        ):
            raise ValueError("The placement trial needs its checked route, explicit source and complete live sort")
        if options.m4_place_clearance_from:
            from m4_chain_train import clearance_training_profile

            options.m4_clearance_profile = clearance_training_profile(args, options)
        if options.m4_case_file:
            from m4_campaign import read_schedule, scheduled_case
            from m4_stock_grid import bind_launch, is_stock_case

            schedule = read_schedule(options.m4_case_file)
            selected = scheduled_case(schedule, options.m4_case_id)
            if options.m4_record_observations and selected["split"] != "development":
                raise ValueError("Wrist replay capture is restricted to development")
            stock_grid = is_stock_case(selected)
            if bool(options.m4_placement_stock) != stock_grid:
                raise ValueError("Only placement grid cases use scheduled derivative stock")
            expected_load = ("six-vial-box" if options.m4_exchange_vials else "empty-box"
                             ) if options.m4_exchange_plan else "authored"
            if options.m4_place_switch:
                expected_load = "paired-vacant"
            allowed_kind = ("place",) if options.m4_place_switch or stock_grid else ("sort", "sort-exchange")
            if (args.lift_only or selected["kind"] not in allowed_kind
                    or selected["source"] != f"{args.contact_rack}/{args.contact_slot}"
                    or selected["destination"] != options.destination
                    or (not stock_grid and selected["load"] != expected_load)
                    or selected["heatmap_bias_mm"] != list(options.m4_heatmap_bias_mm)
                    or (options.m4_side_light is not None and selected["light"] != options.m4_side_light)
                    or (selected["controller"] == "scripted") != options.m4_zero_residual):
                raise ValueError("The execution arguments differ from the scheduled M4 sorting case")
            if options.m4_exchange_plan:
                from m4_chain_campaign import exchange_plan_for_case

                if options.m4_exchange_plan.resolve() != exchange_plan_for_case(selected).resolve():
                    raise ValueError("The exchange plan differs from the scheduled M4 case")
            if stock_grid:
                if options.m4_preflight and selected["split"] != "development":
                    raise ValueError("Preflight is restricted to development stock")
                bind_launch(args, options, selected, schedule)
            if selected["light"] != "reference":
                options.m4_side_light = selected["light"]
            if selected.get("panel") == "drift" and selected.get("skill") == "place" and options.m4_pick_actor:
                raise ValueError("Matched placement drift uses the same scripted pickup and live scanner prefix")
            options.m4_case = selected
        if options.m4_exchange_fixture:
            options.m4_development_exchange_route = load_development_exchange_route(args, options)
        elif options.m4_exchange_plan and (args.lift_only or (args.contact_rack, args.contact_slot,
                                                              options.destination) != ("A", "F5", "A/G5")):
            raise ValueError("Shared exchange uses the verified A/F5 to A/G5 sort before exchanging Rack B")
        if options.m4_train_chain and args.lift_only:
            raise ValueError("M4 continuous training requires verified placement or a physical transaction stop.")
        if args.max_velocity_iterations is not None and options.backend != "gpu-pgs":
            raise ValueError("A velocity iteration override requires the GPU PGS sort backend.")
        if options.cases and (args.contact_rack or args.contact_slot):
            raise ValueError("Pass the source slots through --case for cloned stations.")
        if options.record_demo and (options.backend != "gpu-pgs" or options.scanner_checkpoint
                                    or options.scan_only or args.lift_only):
            raise ValueError("Demonstrations require a continuous GPU sorting transaction.")
        run(args, options)

    execute(operation, pgs_trials=True)
