"""Single-GPU PhysX replicas of the M1 station for M2 development screening."""

import json

import numpy as np


class ParallelStation:
    """State and joint commands are batched CUDA tensors. GPU contacts are preliminary."""

    def __init__(self, scene, count, *, local_stock=False, fixed_optical_stock=False):
        import carb.settings
        import omni.usd
        import torch
        from isaacsim.core.api import World
        from isaacsim.core.cloner import GridCloner
        from isaacsim.core.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

        SimulationManager.enable_fabric(True)
        carb.settings.get_settings().set_bool(
            "/physics/fabricUpdateTransformations", True
        )

        self.device = "cuda:0"
        self.count = count
        scene = str(scene.resolve(strict=True))
        stage = omni.usd.get_context().get_stage()
        root = "/World/envs"
        first = root + "/env_0"
        UsdGeom.Xform.Define(stage, first).GetPrim().GetReferences().AddReference(
            scene, "/World"
        )
        self.inventory_paths = [root + "/env_.*/Tubes/Rack_.*"]
        if fixed_optical_stock:
            # The wrist snapshots restore the inventory to its authored pose
            # before each frame. Keep all rendered surfaces while excluding
            # the static stock from the contact solver for this optical pass.
            stock = list(Usd.PrimRange(stage.GetPrimAtPath(first + "/Tubes")))
            with Sdf.ChangeBlock():
                for prim in stock:
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
                        prim.RemoveAPI(UsdPhysics.MassAPI)
                    if prim.HasAPI(UsdPhysics.CollisionAPI):
                        if (
                            UsdGeom.Imageable(prim).GetVisibilityAttr().Get()
                            == "invisible"
                        ):
                            prim.SetActive(False)
                        else:
                            prim.RemoveAPI(UsdPhysics.CollisionAPI)
                            if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                                prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        if local_stock:
            # The discrete prescreen uses one target and at most eight neighbors.
            # Exclude distant inventory before physics starts, so unused free
            # bodies cannot launch the measured rack during the reset step.
            inventory = sorted(
                (
                    p
                    for p in stage.GetPrimAtPath(first + "/Tubes").GetChildren()
                    if p.GetName().startswith("Rack_")
                ),
                key=lambda p: p.GetName(),
            )
            if len(inventory) < 9 or inventory[0].GetName() != "Rack_A_R01_C01":
                raise ValueError(
                    "The local GPU prescreen needs the reference vial and eight neighbor bodies"
                )
            for prim in inventory[9:]:
                prim.SetActive(False)
            self.inventory_paths = [
                root + "/env_.*/Tubes/" + prim.GetName() for prim in inventory[:9]
            ]
        stage.GetPrimAtPath(first + "/Physics").SetActive(False)
        stage.GetPrimAtPath(first + "/SDGS").SetActive(
            False
        )  # The tiled wrist checks that its task views exclude the door hardware.
        for name in ("Ambient", "Key"):
            light = "/Lighting/" + name
            stage.DefinePrim("/World" + light).GetReferences().AddReference(
                scene, "/World" + light
            )
            stage.GetPrimAtPath(first + light).SetActive(False)
        stage.DefinePrim("/World/Physics").GetReferences().AddReference(
            scene, "/World/Physics"
        )
        api = PhysxSchema.PhysxSceneAPI(stage.GetPrimAtPath("/World/Physics"))
        # Allocate broad-phase pairs for the full articulated and densely stocked scene.
        # A 16-station bank with the scanned cap needed 186,832 simultaneous
        # aggregate pairs and 494,974 changed broad-phase pairs during a reset.
        api.CreateGpuTotalAggregatePairsCapacityAttr(max(262144, count * 32768))
        api.CreateGpuFoundLostAggregatePairsCapacityAttr(max(262144, count * 32768))
        fine_cap = stage.GetPrimAtPath(first + "/Tubes/Rack_A_R01_C01/Cap")
        # The 144-piece scan generated 407,984 patches and 1,226,060 contact
        # points in 29 replicas. Smaller original caps use the original pools.
        detailed = len(fine_cap.GetChildren()) >= 144
        patches = 32768 if detailed else 4096
        contacts = 131072 if detailed else 16384
        api.CreateGpuMaxRigidPatchCountAttr(max(262144, count * patches))
        api.CreateGpuMaxRigidContactCountAttr(max(1048576, count * contacts))
        api.CreateGpuFoundLostPairsCapacityAttr(max(1048576, count * 65536))
        api.CreateEnableCCDAttr(False)
        self.hz = api.GetTimeStepsPerSecondAttr().Get()
        self.world = World(
            physics_dt=1 / self.hz,
            rendering_dt=1 / 30,
            physics_prim_path="/World/Physics",
            set_defaults=False,
            stage_units_in_meters=1,
            backend="torch",
            device=self.device,
        )
        # The physics-only pockets need micrometre precision. Give them the
        # same local origin and let PhysX environment IDs isolate interactions.
        cloner = GridCloner(spacing=0.0 if local_stock else 10.0)
        cloner.define_base_env(root)
        paths = cloner.generate_paths(root + "/env", count)
        origins = cloner.clone(
            first, paths, replicate_physics=True, enable_env_ids=True
        )
        self.origins = torch.tensor(origins, device=self.device, dtype=torch.float32)
        self.arms = {
            name: self.world.scene.add(
                Articulation(
                    root + "/env_.*/Workstation/" + leaf,
                    name=name,
                    reset_xform_properties=False,
                )
            )
            for name, leaf in (("primary", "Robot"), ("opposite", "RobotOpposite"))
        }
        self.tubes = (
            None
            if fixed_optical_stock
            else self.world.scene.add(
                RigidPrim(
                    root + "/env_.*/Tubes/Rack_A_R01_C01",
                    name="source_probes",
                    reset_xform_properties=False,
                )
            )
        )
        print("reset native replicas", count, flush=True)
        self.world.reset()
        self.ccd = bool(api.GetEnableCCDAttr().Get())
        self.gpu_dynamics = bool(api.GetEnableGPUDynamicsAttr().Get())
        if (
            not self.gpu_dynamics
            or any(a.count != count for a in self.arms.values())
            or (self.tubes is not None and self.tubes.count != count)
        ):
            raise RuntimeError(
                "The requested GPU station replicas were not instantiated"
            )
        self.initial = {
            n: arm.get_joint_positions().clone() for n, arm in self.arms.items()
        }
        self.axes = {
            n: [a.dof_names.index("joint" + str(i)) for i in range(1, 7)]
            for n, a in self.arms.items()
        }
        self.scene = scene

        def lanes(view):
            return torch.tensor(
                [
                    int(path.split("/")[3].removeprefix("env_"))
                    for path in view._physics_view.prim_paths
                ],
                device=self.device,
            )

        # World.reset takes a warm-up physics step. A loose box can already move by
        # millimetres during that step. Seed each episode from the authored fixture.
        reference_stage = Usd.Stage.Open(scene)
        xforms = UsdGeom.XformCache()
        authored = {}

        def reference_pose(path):
            leaf = "/World/" + path.split("/", 4)[4]
            if leaf not in authored:
                matrix = xforms.GetLocalToWorldTransform(
                    reference_stage.GetPrimAtPath(leaf)
                )
                orientation = Gf.Transform(matrix).GetRotation().GetQuat()
                authored[leaf] = (
                    list(matrix.ExtractTranslation()),
                    [orientation.GetReal(), *orientation.GetImaginary()],
                )
            return authored[leaf]

        self.props = []
        for path in (
            *(("Tubes/Rack_.*",) if not fixed_optical_stock else ()),
            *(
                "Workstation/" + item
                for item in (
                    "Box_A",
                    "Box_B",
                    "Box_ALid",
                    "Box_BLid",
                    "SpareBox",
                    "SpareBoxLid",
                )
            ),
        ):
            view = RigidPrim(
                self.inventory_paths
                if path.startswith("Tubes/")
                else root + "/env_.*/" + path,
                name="reset_" + path.split("/")[-1],
                reset_xform_properties=False,
            )
            view.initialize()
            replica_ids = lanes(view)
            positions, orientations = zip(
                *(reference_pose(path) for path in view._physics_view.prim_paths),
                strict=True,
            )
            xyz = (
                torch.tensor(positions, device=self.device, dtype=torch.float32)
                + self.origins[replica_ids]
            )
            quat = torch.tensor(orientations, device=self.device, dtype=torch.float32)
            self.props.append((view, replica_ids, xyz, quat))
        self.arm_lanes = {name: lanes(view) for name, view in self.arms.items()}
        self.reset(torch.arange(count, device=self.device))

    def step(self, name, targets, substeps=None):
        self.arms[name].set_joint_position_targets(
            targets.contiguous(), joint_indices=self.axes[name]
        )
        for _ in range(self.hz // 30 if substeps is None else substeps):
            self.world.step(render=False)
        return self.arms[name].get_joint_positions(joint_indices=self.axes[name])

    def reset(self, env_ids):
        """Reset only the requested physical replica IDs, including both arms and loose inventory."""
        import torch

        selected = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        for view, lanes, p, q in self.props:
            prop = torch.nonzero(torch.isin(lanes, selected)).flatten()
            view.set_world_poses(p[prop], q[prop], indices=prop)
            view.set_velocities(
                torch.zeros((len(prop), 6), device=self.device), indices=prop
            )
        for name, arm in self.arms.items():
            indices = torch.nonzero(
                torch.isin(self.arm_lanes[name], selected)
            ).flatten()
            q = self.initial[name][indices]
            arm.set_joint_positions(q, indices=indices)
            arm.set_joint_velocities(torch.zeros_like(q), indices=indices)
            arm.set_joint_position_targets(q, indices=indices)


def probe(args):
    import torch

    station = ParallelStation(args.scene, args.envs, local_stock=args.local_stock)
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(station.scene)
    xforms = UsdGeom.XformCache()
    offsets = {}
    origins = station.origins.cpu().numpy()
    for view, lanes, _, _ in station.props:
        measured, _ = view.get_world_poses()
        local = measured.cpu().numpy() - origins[lanes.cpu().numpy()]
        reference = np.array(
            [
                xforms.GetLocalToWorldTransform(
                    stage.GetPrimAtPath("/World/" + path.split("/", 4)[4])
                ).ExtractTranslation()
                for path in view._physics_view.prim_paths
            ]
        )
        error = np.linalg.norm(local - reference, axis=1) * 1000
        offsets[view.name] = {
            "median_mm": float(np.median(error)),
            "max_mm": float(error.max()),
        }
    arm = station.arms["primary"]
    q = arm.get_joint_positions(joint_indices=station.axes["primary"]).clone()
    sign = torch.where(torch.arange(args.envs, device=q.device) % 2 == 0, 1.0, -1.0)
    target = q.clone()
    target[:, 0] += sign * 0.01
    actual = station.step("primary", target)
    torch.cuda.synchronize()
    motion = (actual[:, 0] - q[:, 0]) * sign
    before = actual.clone()
    station.reset([0])
    after = arm.get_joint_positions(joint_indices=station.axes["primary"])
    selected = station.arm_lanes["primary"] == 0
    unchanged = torch.equal(before[~selected], after[~selected])
    restored = torch.allclose(after[selected], q[selected])
    if not unchanged or not restored:
        raise RuntimeError(
            "Subset reset changed another lane or failed to restore the selected arm"
        )
    result = {
        "subset_reset_other_arms_unchanged": unchanged,
        "selected_arm_restored": restored,
        "initial_position_difference_from_usd": offsets,
        "resettable_bodies": sum(v.count for v, *_ in station.props),
        "scene": str(args.scene),
        "gpu": torch.cuda.get_device_name(),
        "replicas": args.envs,
        "inventory": "target and eight neighboring bodies"
        if args.local_stock
        else "authored inventory",
        "primary_arms": arm.count,
        "opposite_arms": station.arms["opposite"].count,
        "hz": station.hz,
        "gpu_dynamics": station.gpu_dynamics,
        "ccd": station.ccd,
        "tensor_device": str(actual.device),
        "joint_response_rad": motion.tolist(),
        "contact_qualification": "requires M1 CPU CCD confirmation",
    }
    (args.output / "parallel.json").write_text(json.dumps(result, indent=2) + "\n")
    if not actual.is_cuda or not bool(
        torch.isfinite(actual).all() and (motion > 0).all()
    ):
        raise RuntimeError(
            "Replica response failed the independent alternating command check"
        )


if __name__ == "__main__":
    from m2_run import execute

    execute(probe)
