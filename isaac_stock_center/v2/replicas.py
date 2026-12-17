"""Co-located, physics-only M2 clones. Environment IDs isolate full collision inventories."""

import carb.settings
import numpy as np
from isaacsim.core.api import World
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.utils.stage import create_new_stage, get_current_stage
from m2_native import clone_replicas
from m2_physics import (
    PHYSICS_HZ,
    GpuCapacityMonitor,
    configure_gpu_contacts,
    prepare_colliders,
)
from pxr import PhysxSchema, UsdGeom


def prepare_parallel(args):
    if not create_new_stage():
        raise OSError("Cannot create replica stage")
    scene = str(args.scene.resolve())
    stage = get_current_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = "/World/envs"
    first = root + "/env_0"
    UsdGeom.Xform.Define(stage, first).GetPrim().GetReferences().AddReference(scene, "/World")
    stage.GetPrimAtPath(first + "/Physics").SetActive(False)
    stage.GetPrimAtPath(first + "/SDGS").SetActive(False)
    stage.DefinePrim("/World/Physics").GetReferences().AddReference(scene, "/World/Physics")
    colliders = prepare_colliders(stage, first)
    SimulationManager.enable_fabric(True)
    carb.settings.get_settings().set_bool("/physics/fabricUpdateTransformations", True)
    world = World(
        physics_dt=1 / PHYSICS_HZ,
        rendering_dt=1 / 30,
        stage_units_in_meters=1,
        physics_prim_path="/World/Physics",
        set_defaults=False,
        backend="torch",
        device="cuda:0",
    )
    api = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
    configure_gpu_contacts(api, replicas=args.envs)
    paths, origins = clone_replicas(stage, root, args.envs, spacing=0.0)
    # GridCloner defaults to four bits. Give each station its own broadphase
    # partition beyond 16 so co-located bounds do not alias in GPU sorting.
    bits = max(4, (args.envs - 1).bit_length())
    stage.GetPrimAtPath("/World/Physics").GetAttribute("physxScene:envIdInBoundsBitCount").Set(bits)
    if np.any(origins):
        raise ValueError("Use the same local origin to preserve micrometre precision")
    return (
        world,
        api,
        colliders,
        GpuCapacityMonitor(stage),
        list(zip(paths, origins, strict=True)),
    )
