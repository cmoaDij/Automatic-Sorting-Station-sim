"""PhysX GPU state, contact buffers and arm drives for complete V4 replicas."""

from time import perf_counter

import carb.settings
import numpy as np
import torch
from isaacsim.core.simulation_manager import IsaacEvents, SimulationManager
from m2_physics import CONTROL_HZ, PHYSICS_HZ
from m2_startup import BOXES, STEPS, gap_um, geometry, reactions
from motion import ARM, GRIPPER_JOINTS, pose
from omni.physics import tensors
from pxr import PhysxSchema, Usd, UsdPhysics
from scipy.spatial.transform import Rotation

DT = 1 / PHYSICS_HZ
SUBSTEPS = PHYSICS_HZ // CONTROL_HZ
LIDS = [p + "Lid" for p in BOXES]


def host(tensor):
    return tensor.cpu().numpy()


def path_at(ns, path):
    return ns + path.removeprefix("/World")


def permutation(actual, expected):
    indices = {p: i for i, p in enumerate(actual)}
    if len(actual) != len(expected) or indices.keys() != set(expected):
        raise RuntimeError(
            f"PhysX path mismatch: {len(actual)} vs {len(expected)}. "
            f"Missing {list(set(expected) - indices.keys())[:3]}, extra {list(indices.keys() - set(expected))[:3]}"
        )
    return np.array([indices[p] for p in expected])


def matrices(poses):
    out = np.broadcast_to(np.eye(4), (*poses.shape[:-1], 4, 4)).copy()
    out[..., :3, 3] = poses[..., :3]
    out[..., :3, :3] = (
        Rotation.from_quat(poses.reshape(-1, 7)[:, 3:]).as_matrix().reshape(*poses.shape[:-1], 3, 3)
    )
    return out


def collision_actors(stage):
    """Each collider reports against its owning rigid actor or its own static path."""
    actors = set()
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World"), Usd.TraverseInstanceProxies()):
        if (
            not prim.HasAPI(UsdPhysics.CollisionAPI)
            or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        ):
            continue
        owner = prim
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        actors.add(str((owner or prim).GetPath()))
    return actors


class Rig:
    """The only inputs after reset are actuator targets and limited gravity compensation."""

    def __init__(self, world, lanes, plan, reference, capacity):
        self.world, self.plan, self.capacity = world, plan, capacity
        self.prefixes = [ns for ns, _ in lanes]
        self.origins = np.array([xyz for _, xyz in lanes])
        self.n = len(lanes)
        self.labels = [plan.src, *(key for key in plan.paths if key != plan.src)]
        self.paths = [plan.paths[key] for key in self.labels]
        self.rack = np.array([int(label[0] == "B") for label in self.labels])
        self.stock = len(self.paths)
        self.verts, self.heights, self.bands = geometry(reference, self.paths, self.rack)
        self.baselines = np.array(
            [
                pose(reference, path)
                for path in [
                    *BOXES,
                    *LIDS,
                    ARM + "/base_link",
                    ARM + "Opposite/base_link",
                ]
            ]
        )
        self.arm_links = [
            str(p.GetPath())
            for p in reference.GetPrimAtPath(ARM).GetChildren()
            if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() != "base_link"
        ]
        self.hand = sorted(plan.model.fingers)
        self.slider_mass = reference.GetPrimAtPath(self.hand[0]).GetAttribute("physics:mass").Get()
        self.filters = [
            self.paths[0],
            *sorted(collision_actors(reference) - {self.paths[0]}),
        ]
        self.target_filters = [*self.hand, *BOXES, *self.paths[1:]]
        self.fixture_start = len(self.target_filters)
        self.target_filters.extend(sorted(set(self.filters[1:]) - set(self.target_filters)))
        self.clock = {
            "physics_s": 0.0,
            "read_s": 0.0,
            "drive_s": 0.0,
            "steps": 0,
            "drive_writes": 0,
        }
        self.step = 0
        stage = world.stage
        for ns in self.prefixes:
            found = {str(p.GetPath()) for p in stage.GetPrimAtPath(ns + "/Tubes").GetChildren()}
            if found != {path_at(ns, p) for p in self.paths}:
                raise ValueError("Wrong live inventory")
            for path in [*self.paths, *self.arm_links]:
                body = stage.GetPrimAtPath(path_at(ns, path))
                PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
        self.startup = []

    def all_paths(self, paths):
        return [path_at(ns, p) for ns in self.prefixes for p in paths]

    def warmup(self, event):
        sim = self.sim = tensors.create_simulation_view("torch")
        sim.set_subspace_roots("/")
        bodies = self.all_paths([*self.paths, *BOXES, *LIDS])
        self.bodies = sim.create_rigid_body_view(bodies)
        self.body_idx = permutation(self.bodies.prim_paths, bodies).reshape(self.n, -1)
        articulations = self.all_paths([ARM + "/root_joint", ARM + "Opposite/root_joint"])
        self.arms = arms = sim.create_articulation_view(articulations)
        print(
            "ARM",
            arms.count,
            arms.prim_paths[:2],
            arms.shared_metatype.dof_names,
            arms.shared_metatype.link_names,
        )
        self.arm_idx = permutation(arms.prim_paths, articulations).reshape(self.n, 2)
        self.indices = torch.arange(2 * self.n, device="cuda:0", dtype=torch.int32)
        self.dofs = [*self.plan.model.arm_names, *GRIPPER_JOINTS]
        self.axis_idx = permutation(arms.shared_metatype.dof_names, self.dofs)
        self.links = list(arms.shared_metatype.link_names)
        self.link_idx = [
            self.links.index(p) for p in ("base_link", "link6", "gripper_link1", "gripper_link2")
        ]
        self.fetch()
        self.initial = self.snapshot()
        self.passive_sample()
        target = self.all_paths(self.paths[:1])
        filters = [[path_at(ns, p) for p in self.target_filters] for ns in self.prefixes]
        self.contacts = sim.create_rigid_contact_view(target, filters, max_contact_data_count=512 * self.n)
        self.target_idx = permutation(self.contacts.sensor_paths, target)
        sensors = self.all_paths(self.paths[1:])
        floors = [[path_at(ns, BOXES[r])] for ns in self.prefixes for r in self.rack[1:]]
        self.floors = sim.create_rigid_contact_view(sensors, floors, max_contact_data_count=32 * len(sensors))
        self.floor_idx = permutation(self.floors.sensor_paths, sensors)
        active = self.all_paths(self.arm_links)
        robot_filters = [
            [path_at(ns, p) for p in self.filters] for ns in self.prefixes for _ in self.arm_links
        ]
        self.robot = sim.create_rigid_contact_view(active, robot_filters, max_contact_data_count=512 * self.n)
        print("ARM FILTERS", len(self.filters), self.robot.filter_count)
        for view, groups in [(self.robot, robot_filters), (self.contacts, filters)]:
            if view.filter_paths != groups:
                raise RuntimeError("Contact filters did not match the authored actor paths")
        self.robot_idx = permutation(self.robot.sensor_paths, active).reshape(self.n, -1)
        print(
            "SENSORS",
            self.contacts.sensor_count,
            self.contacts.filter_count,
            str(self.contacts.filter_paths)[:180],
            len(sensors),
            len(active),
        )

    def reset(self):
        begin = perf_counter()
        key = SimulationManager.register_callback(self.warmup, IsaacEvents.PHYSICS_WARMUP, order=-1000)
        try:
            self.world.reset()
        finally:
            SimulationManager.deregister_callback(key)
        carb.settings.get_settings().set_bool("/physics/updateToUsd", False)
        self.world.set_simulation_dt(rendering_dt=1 / 30)
        self.clock["reset_s"] = perf_counter() - begin
        arms = self.arms
        self.limits = arms.get_dof_max_forces().to("cuda:0")
        self.targets = arms.get_dof_position_targets().clone()
        self.drive_row = torch.as_tensor(self.arm_idx[:, 0], device="cuda:0")[:, None]
        self.drive_col = torch.as_tensor(self.axis_idx, device="cuda:0")
        self.config = {
            "names": self.dofs,
            "links": self.links,
            "paths": self.labels,
            "arm_indices": self.arm_idx,
            "robot_filters": self.filters,
            "target_filters": self.target_filters,
            "active_bodies": self.bodies.count,
            "gravity": list(self.sim.get_gravity()),
            "effort": host(self.limits)[self.arm_idx][:, :, self.axis_idx],
            "speed": host(arms.get_dof_max_velocities())[self.arm_idx][:, :, self.axis_idx],
            "lower_upper": host(arms.get_dof_limits())[self.arm_idx][:, :, self.axis_idx],
            "targets": host(self.targets)[self.arm_idx][:, :, self.axis_idx],
            "stiffness": host(arms.get_dof_stiffnesses())[self.arm_idx][:, :, self.axis_idx],
            "damping": host(arms.get_dof_dampings())[self.arm_idx][:, :, self.axis_idx],
            "masses": host(self.bodies.get_masses())[self.body_idx],
            "physics_dt": self.world.get_physics_dt(),
            "render_dt": self.world.get_rendering_dt(),
            "expected": self.baselines,
            "step1": self.initial,
            "origins": self.origins,
        }
        print(
            "RATES",
            self.config["physics_dt"],
            self.config["render_dt"],
            self.config["gravity"],
        )
        self.fetch()
        self.passive_sample()

    def fetch(self):
        t = perf_counter()
        self.step += 1
        raw = self.bodies.get_transforms()
        if not raw.is_cuda or self.world.current_time_step_index != self.step:
            raise RuntimeError(
                f"Discontinuous GPU state at {self.step} vs {self.world.current_time_step_index}"
            )
        data = host(raw)[self.body_idx].astype(float)
        self.vials, self.boxes, self.lids = (
            data[:, : self.stock],
            data[:, -4:-2],
            data[:, -2:],
        )
        self.q = host(self.arms.get_dof_positions())[self.arm_idx][:, :, self.axis_idx].astype(float)
        links = host(self.arms.get_link_transforms())[self.arm_idx][:, :, self.link_idx].astype(float)
        self.bases = links[:, :, 0]
        self.flange = matrices(links[:, 0, 1]) @ self.plan.model.end_from_flange
        self.fingers = matrices(links[:, 0, 2:])
        self.capacity.sample()
        self.clock["read_s"] += perf_counter() - t

    def advance(self):
        self.previous_box, self.previous_hand = self.boxes, self.fingers
        t = perf_counter()
        self.world.step(render=False)
        self.clock["physics_s"] += perf_counter() - t
        self.clock["steps"] += 1
        self.fetch()

    def slider_effort(self, load):
        """Command the two slider effort ceilings in N within the registered 6 N range."""
        if not (np.min(load) > 0 and np.max(load) <= self.plan.model.padded_jaw.slider_effort_limit_n):
            raise ValueError("Slider effort exceeds the stock drive range")
        limits = self.arms.get_dof_max_forces()
        arms = torch.tensor(self.arm_idx[:, 0], dtype=torch.int32)
        sliders = torch.tensor(self.axis_idx[-2:])
        limits[arms[:, None], sliders] = torch.as_tensor(load, dtype=limits.dtype)
        self.arms.set_dof_max_forces(limits, arms)
        actual = self.arms.get_dof_max_forces()
        self.limits = actual.to("cuda:0")
        return host(actual[arms[:, None], sliders]).copy()

    def drive(self, q, width):
        t = perf_counter()
        cmd = np.empty((self.n, 9), dtype=np.float32)
        cmd[:, :6] = q
        cmd[:, 6] = width
        cmd[:, 7] = cmd[:, 6] * 0.5
        cmd[:, 8] = -cmd[:, 7]
        self.targets[self.drive_row, self.drive_col] = torch.as_tensor(cmd, device="cuda:0")
        self.arms.set_dof_position_targets(self.targets, self.indices)
        gravity = self.arms.get_gravity_compensation_forces()
        self.arms.set_dof_actuation_forces(torch.clamp(gravity, -self.limits, self.limits), self.indices)
        self.clock["drive_writes"] += 1
        self.clock["drive_s"] += perf_counter() - t

    def snapshot(self):
        return {
            "step": self.step,
            "sim_s": self.world.current_time,
            "q": self.q,
            "boxes": self.boxes,
            "lids": self.lids,
            "bases": self.bases,
            "flange": self.flange,
            "fingers": self.fingers,
            "target": self.vials[:, 0],
        }

    def floor_reactions(self, boxes):
        raw = [host(a) for a in self.floors.get_contact_data(dt=DT)]
        return reactions(
            raw,
            self.floor_idx,
            boxes[:, self.rack[1:]].reshape(-1, 7),
            np.tile(self.heights[1:], self.n),
            np.tile(self.bands[1:], self.n),
        )

    def passive_sample(self):
        gaps = gap_um(
            self.vials.reshape(-1, 7),
            self.boxes[:, self.rack].reshape(-1, 7),
            self.verts,
            np.tile(self.heights, self.n),
        ).reshape(self.n, self.stock)
        row = dict(**self.snapshot(), foot_um=gaps, vials=self.vials)
        if self.step > 1:
            pre = self.startup[-1]["boxes"]
            force, sep = self.floor_reactions(pre)
            raw = [host(a) for a in self.contacts.get_contact_data(dt=DT)]
            if raw[4].sum() >= len(raw[0]):
                raise RuntimeError("Target contact data capacity reached")
            row["startup_finger_points"] = raw[4][self.target_idx, :2].sum(axis=1)
            if row["startup_finger_points"].any():
                row["offending_finger_points"] = [
                    {
                        "lane": n,
                        "finger": f,
                        "force_N": raw[0][idx, 0],
                        "separation_um": raw[3][idx, 0] * 1e6,
                    }
                    for n, f in np.argwhere(raw[4][:, :2])
                    for idx in range(raw[5][n, f], raw[5][n, f] + raw[4][n, f])
                ]
                self.startup.append(row)
                raise RuntimeError("Finger contact before the diagnostic clamp")
            col = 2 + self.rack[0]
            raw[4:] = [a[:, col : col + 1] for a in raw[4:]]
            source, source_sep = reactions(
                raw,
                self.target_idx,
                pre[:, self.rack[0]],
                np.repeat(self.heights[0], self.n),
                np.repeat(self.bands[0], self.n),
            )
            row["floor_N"] = np.column_stack((source, np.reshape(force, (self.n, -1))))
            row["separation_um"] = np.column_stack((source_sep, np.reshape(sep, (self.n, -1))))
        self.startup.append(row)
        if gaps.min() < 0:
            raise RuntimeError(f"Foot crossed floor at {self.step}, gap {gaps.min()} um")

    def settle(self, hold_initial=False):
        while self.step < STEPS:
            if hold_initial:
                # Use the unloaded part of the diagnostic squeeze during
                # settling. No finger candidate may exist in this interval.
                t = max(0, (self.step - 10) / SUBSTEPS)
                width = self.plan.squeeze(10 + t)
                self.drive(self.plan.initial, width)
            self.advance()
            self.passive_sample()
        last = self.startup[-1]
        self.config["settled"] = self.snapshot()
        self.config["settled_support"] = (last["floor_N"] > 0).sum(axis=1)
        self.config["min_passive_gap_um"] = min(s["foot_um"].min() for s in self.startup)
        print(
            "SETTLED",
            self.config["settled_support"],
            self.config["min_passive_gap_um"],
            self.q[0],
            self.clock,
        )
        if not (last["floor_N"] > 0).all():
            raise RuntimeError("Incomplete settled support")
