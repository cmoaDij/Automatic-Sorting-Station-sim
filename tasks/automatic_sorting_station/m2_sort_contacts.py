"""Localize GPU contact points to the authored pads and slot floor."""

import numpy as np
import torch
import warp as wp
from pxr import UsdGeom
from scipy.spatial import ConvexHull

from motion import GRIPPER_JOINTS, apply, pose
from m2_retention import MIN_FINGER_NORMAL_N
from m2_seated_height import top


@wp.kernel
def measure_pads(
    positions: wp.array2d(dtype=wp.float32),
    loads: wp.array2d(dtype=wp.float32),
    points: wp.array(dtype=wp.vec3f),
    counts: wp.array2d(dtype=wp.int32),
    starts: wp.array2d(dtype=wp.int32),
    base: wp.mat44d,
    joint_offsets: wp.array(dtype=wp.int32),
    parent_frames: wp.array(dtype=wp.mat44d),
    child_frames: wp.array(dtype=wp.mat44d),
    axes: wp.array(dtype=wp.vec3d),
    dofs: wp.array(dtype=wp.int32),
    revolute: wp.array(dtype=wp.bool),
    patch_offsets: wp.array(dtype=wp.int32),
    plane_offsets: wp.array(dtype=wp.int32),
    planes: wp.array(dtype=wp.vec4d),
    tolerances: wp.array(dtype=wp.float64),
    minimum: wp.float64,
    result: wp.array(dtype=wp.float32),
):
    gripping = bool(True)
    for finger in range(2):
        world_from_finger = base
        for i in range(joint_offsets[finger], joint_offsets[finger + 1]):
            joint_motion = wp.identity(4, dtype=wp.float64)
            dof = dofs[i]
            if dof >= 0:
                value = wp.float64(positions[0, dof])
                if revolute[i]:
                    rotation = wp.quat_to_matrix(wp.quat_from_axis_angle(axes[i], value))
                    for row in range(3):
                        for column in range(3):
                            joint_motion[row, column] = rotation[row, column]
                else:
                    translation = axes[i] * value
                    for row in range(3):
                        joint_motion[row, 3] = translation[row]
            world_from_finger = world_from_finger * parent_frames[i] * joint_motion * child_frames[i]
        finger_from_world = wp.inverse(world_from_finger)
        load = wp.float64(0)
        start = starts[0, finger]
        for contact in range(start, start + counts[0, finger]):
            point = wp.transform_point(finger_from_world, wp.vec3d(points[contact]))
            on_pad = bool(False)
            for patch in range(patch_offsets[finger], patch_offsets[finger + 1]):
                inside = bool(True)
                for face in range(plane_offsets[patch], plane_offsets[patch + 1]):
                    plane = planes[face]
                    distance = wp.dot(point, wp.vec3d(plane[0], plane[1], plane[2])) + plane[3]
                    if not distance <= tolerances[patch]:
                        inside = False
                        break
                if inside:
                    on_pad = True
                    break
            if on_pad:
                load += wp.float64(wp.abs(loads[contact, 0]))
        normal_load = wp.float32(load)
        result[finger] = normal_load
        gripping = gripping and wp.float64(normal_load) >= minimum
    result[2] = wp.float32(gripping)


class SortContacts:
    def __init__(self, stage, model, arm, view, filters, vial, hz, origin=(0., 0., 0.)):
        self.view = view
        self.dt = 1 / hz
        self.origin = np.asarray(origin)
        fingers = filters[:2]
        self.finger_names = [finger.rsplit("/", 1)[1] for finger in fingers]
        self.joint_positions = arm._physics_view.get_dof_positions
        device = self.joint_positions().device
        self.stream = wp.stream_from_torch(device)
        self.result = torch.empty(3, dtype=torch.float32, device=device)

        def offset(path):
            return stage.GetPrimAtPath(path).GetAttribute("physxCollision:contactOffset").Get()

        tube_offset = offset(vial + "/Body")
        cache = UsdGeom.XformCache()
        equations, tolerances = [], []
        joint_offsets, patch_offsets, plane_offsets = [0], [0], [0]
        parent_frames, child_frames, axes, dofs, revolute = [], [], [], [], []
        joints_by_child = {joint.child: (name, joint) for name, joint in model.joints.items()}
        for finger in fingers:
            chain = []
            link = finger
            while link != model.base:
                name, joint = joints_by_child[link]
                chain.append((name, joint))
                link = joint.parent
            for name, joint in reversed(chain):
                parent_frames.append(joint.parent_from_joint)
                child_frames.append(joint.joint_from_child)
                axes.append(np.zeros(3) if joint.axis is None else joint.axis)
                dofs.append(arm.dof_names.index(name) if name in (*model.arm_names, *GRIPPER_JOINTS) else -1)
                revolute.append(name in model.arm_names)
            joint_offsets.append(len(dofs))

            inverse = np.linalg.inv(pose(stage, finger, cache))
            for part in stage.GetPrimAtPath(finger + "/FingerCAD").GetChildren():
                if part.GetName().startswith("InnerPad_"):
                    points = np.asarray(UsdGeom.Mesh(part).GetPointsAttr().Get())
                    coordinates = apply(inverse @ pose(stage, part.GetPath(), cache), points)
                    faces = ConvexHull(coordinates).equations
                    equations.append(faces)
                    tolerances.append(tube_offset + offset(part.GetPath()))
                    plane_offsets.append(plane_offsets[-1] + len(faces))
            if len(tolerances) == patch_offsets[-1]:
                raise ValueError(f"Missing authored pads on {finger}.")
            patch_offsets.append(len(tolerances))
        cuda = self.stream.device
        world_from_base = model.world_from_base.copy()
        world_from_base[:3, 3] += self.origin
        self.pad_geometry = [
            wp.mat44d(world_from_base),
            wp.array(joint_offsets, dtype=wp.int32, device=cuda),
            wp.array(parent_frames, dtype=wp.mat44d, device=cuda),
            wp.array(child_frames, dtype=wp.mat44d, device=cuda),
            wp.array(axes, dtype=wp.vec3d, device=cuda),
            wp.array(dofs, dtype=wp.int32, device=cuda),
            wp.array(revolute, dtype=wp.bool, device=cuda),
            wp.array(patch_offsets, dtype=wp.int32, device=cuda),
            wp.array(plane_offsets, dtype=wp.int32, device=cuda),
            wp.array(np.concatenate(equations), dtype=wp.vec4d, device=cuda),
            wp.array(tolerances, dtype=wp.float64, device=cuda),
            MIN_FINGER_NORMAL_N,
        ]
        self.result_view = wp.from_torch(self.result)
        self.floors = {}
        for index, owner in enumerate(filters[2:], 2):
            floor = owner + "/SlotFloor"
            floor_tf = pose(stage, floor, cache)
            world = np.r_[floor_tf[:2, 3], top(stage, floor), 1.]
            local = np.linalg.solve(pose(stage, owner, cache), world)[:3]
            self.floors[owner] = (index, local, tube_offset + offset(floor))

    def _measure(self, positions):
        loads, points, _, _, counts, starts = self.view.get_contact_force_data(dt=self.dt, clone=False)
        inputs = [wp.from_torch(tensor, dtype=dtype, return_ctype=True) for tensor, dtype in
                  ((positions, wp.float32), (loads, wp.float32), (points, wp.vec3f),
                   (counts, wp.int32), (starts, wp.int32))]
        wp.launch(measure_pads, dim=1, inputs=inputs + self.pad_geometry, outputs=[self.result_view],
                  stream=self.stream)

    def pad_loads(self, positions):
        self._measure(positions)
        return dict(zip(self.finger_names, self.result[:2].tolist(), strict=True))

    def gripping(self):
        self._measure(self.joint_positions())
        return bool(self.result[2].item())

    def floor_load(self, owner, box_pose):
        index, location, tolerance = self.floors[owner]
        loads, points, normals, _, counts, starts = self.view.get_contact_force_data(dt=self.dt, clone=False)
        start, count = int(starts[0, index]), int(counts[0, index])
        region = slice(start, start + count)
        loads = loads[region, 0].cpu().numpy()
        points = points[region].cpu().numpy()
        normals = normals[region].cpu().numpy()
        up = box_pose[:3, 2]
        floor = apply(box_pose, location) + self.origin
        contact_height = (points - floor) @ up
        vertical = loads * (normals @ up)
        # The signed scalar and reported normal together give the force on the vial.
        bearing = (np.abs(contact_height) <= tolerance) & (vertical > 0)
        return float(vertical[bearing].sum())
