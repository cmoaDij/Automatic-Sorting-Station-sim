"""The shared PhysX GPU PGS profile for the registered M2 workstation."""

import numpy as np


PHYSICS_HZ = 480
CONTROL_HZ = 120

CAPACITIES = {
    "GpuMaxRigidPatchCount": (262144, 32768, "gpu_mem_rigid_patch_count"),
    "GpuMaxRigidContactCount": (1048576, 131072, "gpu_mem_rigid_contact_count"),
    "GpuFoundLostPairsCapacity": (1048576, 65536, "gpu_mem_found_lost_pairs"),
    "GpuFoundLostAggregatePairsCapacity": (262144, 32768, "gpu_mem_found_lost_aggregate_pairs"),
    "GpuTotalAggregatePairsCapacity": (262144, 32768, "gpu_mem_total_aggregate_pairs"),
}
BOXES = ("Box_A", "Box_ALid", "Box_B", "Box_BLid", "SpareBox", "SpareBoxLid")


def configure_gpu_contacts(api, solver="PGS", replicas=1, max_velocity_iterations=None):
    api.CreateEnableGPUDynamicsAttr().Set(True)
    api.CreateBroadphaseTypeAttr().Set("GPU")
    api.CreateEnableCCDAttr().Set(False)
    api.CreateSolverTypeAttr().Set(solver)
    if max_velocity_iterations is not None:
        api.CreateMaxVelocityIterationCountAttr().Set(max_velocity_iterations)
    for attribute, (minimum, per_replica, _) in CAPACITIES.items():
        getattr(api, f"Create{attribute}Attr")().Set(max(minimum, replicas * per_replica))


def gpu_shafts(stage, tubes_root="/World/Tubes"):
    """Use a circumscribed 32-sided prism with the source cylinder's height."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    sides = 32
    angles = (np.arange(sides) + 0.5) * (2 * np.pi / sides)
    ring = np.column_stack((np.cos(angles), np.sin(angles))) / np.cos(np.pi / sides)
    # Separate top and bottom rings give PhysX 64 vertices, its GPU hull limit.
    faces = [list(range(sides - 1, -1, -1)), list(range(sides, 2 * sides))]
    for i in range(sides):
        j = (i + 1) % sides
        faces.append([i, j, j + sides, i + sides])
    counts = [len(face) for face in faces]
    indices = [index for face in faces for index in face]
    radii = set()
    n = 0
    for vial in stage.GetPrimAtPath(tubes_root).GetChildren():
        if not vial.GetName().startswith("Rack_"):
            continue
        shaft = UsdGeom.Cylinder(vial.GetChild("Body"))
        if shaft.GetAxisAttr().Get() != "Z":
            raise ValueError(f"Expected a Z-axis M2 shaft at {shaft.GetPath()}.")
        source = shaft.GetPrim()
        radius = shaft.GetRadiusAttr().Get()
        height = shaft.GetHeightAttr().Get()
        radii.add(radius)
        hull = UsdGeom.Mesh.Define(stage, str(vial.GetPath()) + "/GpuShaft")
        # Cook at millimetre scale to preserve small CAD features.
        points = np.column_stack((np.tile(ring * radius, (2, 1)),
                                  np.repeat([-height / 2, height / 2], sides))) * 1000
        hull.CreatePointsAttr(points.tolist())
        hull.CreateFaceVertexCountsAttr(counts)
        hull.CreateFaceVertexIndicesAttr(indices)
        hull.CreateSubdivisionSchemeAttr("none")
        hull.CreateVisibilityAttr("invisible")
        hull.MakeMatrixXform().Set(shaft.GetLocalTransformation())
        hull.AddScaleOp().Set(Gf.Vec3f(.001))
        target = hull.GetPrim()
        UsdPhysics.CollisionAPI.Apply(target)
        UsdPhysics.MeshCollisionAPI.Apply(target).CreateApproximationAttr("convexHull")
        cooking = PhysxSchema.PhysxConvexHullCollisionAPI.Apply(target)
        cooking.CreateHullVertexLimitAttr(sides * 2)
        cooking.CreateMinThicknessAttr(0.)
        original = PhysxSchema.PhysxCollisionAPI(source)
        collision = PhysxSchema.PhysxCollisionAPI.Apply(target)
        collision.CreateContactOffsetAttr(original.GetContactOffsetAttr().Get())
        collision.CreateRestOffsetAttr(original.GetRestOffsetAttr().Get())
        material, binding = UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial("physics")
        if material:
            UsdShade.MaterialBindingAPI.Apply(target).Bind(
                material, binding.GetMetadata("bindMaterialAs") or "weakerThanDescendants", "physics",
            )
        source.RemoveAPI(UsdPhysics.CollisionAPI)
        n += 1
    return {
        "shafts": n,
        "shaft_hull_sides": sides,
        "authored_prism_max_radial_overestimate_mm": 1000 * max(radii) * (1 / np.cos(np.pi / sides) - 1),
    }


def _divide_hull(points, axis, cut):
    from scipy.spatial import ConvexHull

    hull = ConvexHull(points)
    triangles = hull.simplices
    edges = np.unique(np.sort(np.concatenate(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]),
    ), axis=1), axis=0)
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    da, db = a[:, axis] - cut, b[:, axis] - cut
    crossing = da * db < 0
    fraction = (da[crossing] / (da[crossing] - db[crossing]))[:, None]
    rim = a[crossing] + fraction * (b[crossing] - a[crossing])
    distance = points[:, axis] - cut
    return tuple(np.unique(np.vstack((points[sign * distance >= 0], rim)), axis=0) for sign in (-1, 1))


def gpu_handling_shells(stage, box_paths):
    """Split the wide, thin CAD handling hulls along their longest axes for GPU cooking."""
    from pxr import PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    from scipy.spatial import ConvexHull

    from m2_contact_geometry import write_hull

    records = {}
    for path in box_paths:
        root = stage.GetPrimAtPath(path + "/HandlingCollisions")
        for source in root.GetChildren():
            mesh = UsdGeom.Mesh(source)
            local = np.asarray(mesh.GetLocalTransformation()).T
            vertices = np.asarray(mesh.GetPointsAttr().Get()) @ local[:3, :3].T + local[:3, 3]
            original = ConvexHull(vertices)
            pieces = [vertices[original.vertices]]
            extent = np.ptp(vertices, axis=0)
            # Shorten the longest dimensions relative to the slab thickness
            # before cooking, retaining the original flat contact faces.
            limit = 40 * extent.min()
            for axis in np.flatnonzero(extent > limit):
                edges = np.linspace(vertices[:, axis].min(), vertices[:, axis].max(),
                                    int(np.ceil(extent[axis] / limit)) + 1)
                if source.GetName() in ("YLow", "YHigh") and axis == 0 and len(edges) == 4:
                    # Keep the two fingers on one uninterrupted slab at the
                    # center of the wall. All tiles still share the CAD plane.
                    edges[1:3] = edges.mean() + np.array([-0.5, 0.5]) * limit
                tiles = []
                for piece in pieces:
                    tail = piece
                    for cut in edges[1:-1]:
                        head, tail = _divide_hull(tail, axis, cut)
                        tiles.append(head)
                    tiles.append(tail)
                pieces = tiles
            material, binding = UsdShade.MaterialBindingAPI(source).ComputeBoundMaterial("physics")
            for index, points in enumerate(pieces):
                child_path = f"{source.GetPath()}Gpu{index:02d}"
                write_hull(stage, child_path, points * 1000., source)
                child = stage.GetPrimAtPath(child_path)
                cooking = PhysxSchema.PhysxConvexHullCollisionAPI(child)
                cooking.GetHullVertexLimitAttr().Set(64)
                if material:
                    UsdShade.MaterialBindingAPI.Apply(child).Bind(
                        material, binding.GetMetadata("bindMaterialAs") or "weakerThanDescendants", "physics",
                    )
            source.RemoveAPI(UsdPhysics.CollisionAPI)
            records[str(source.GetPath())] = len(pieces)
    return records


def prepare_colliders(stage, root="/World"):
    record = gpu_shafts(stage, root + "/Tubes")
    record["handling_hull_tiles"] = gpu_handling_shells(
        stage, [f"{root}/Workstation/{name}" for name in BOXES],
    )
    return record


class GpuCapacityMonitor:
    """Record the native PhysX utilization peaks during a development run."""

    def __init__(self, stage):
        from omni.physx import get_physx_statistics_interface
        from omni.physx.bindings._physx import PhysicsSceneStats
        from pxr import PhysicsSchemaTools, PhysxSchema, UsdUtils

        self.interface = get_physx_statistics_interface()
        self.stats = PhysicsSceneStats()
        self.stage_id = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
        path = "/World/Physics"
        self.scene_id = PhysicsSchemaTools.sdfPathToInt(path)
        api = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath(path))
        self.buffers = {
            name: {"capacity": getattr(api, f"Get{name}Attr")().Get(), "peak": 0}
            for name in CAPACITIES
        }

    def sample(self):
        if not self.interface.get_physx_scene_statistics(self.stage_id, self.scene_id, self.stats):
            raise RuntimeError("PhysX did not return GPU buffer statistics.")
        for name, (_, _, field) in CAPACITIES.items():
            record = self.buffers[name]
            peak = record["peak"] = max(record["peak"], getattr(self.stats, field))
            if peak >= record["capacity"]:
                raise RuntimeError(f"PhysX reached {name} capacity ({peak}/{record['capacity']}).")
