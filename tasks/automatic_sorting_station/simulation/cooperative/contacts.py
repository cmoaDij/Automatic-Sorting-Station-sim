"""Accumulate PhysX impulses and enforce the cooperative trial's contact guards."""

import numpy as np
from cooperative_scene import ARM_PATHS
from pxr import PhysicsSchemaTools

from . import DT, LOAD_PHASES


class BoxContacts:
    def __init__(self, models):
        self.models = models
        self.normals = np.zeros(2)
        self.vertical_traction = np.zeros(2)
        self.finger_normals = np.zeros((2, 2))
        self.load_contact_forces = {}
        self.dock_contacts = set()
        self.first_lid_contact = None
        self.first_lid_proximity = None
        self.stop = None
        self.reset_tick()

    def reset_tick(self):
        self.normals[:] = 0.0
        self.vertical_traction[:] = 0.0
        self.finger_normals[:] = 0.0
        self.dock_support = 0.0
        self.seat_support = 0.0
        self.seat_support_shear = 0.0
        self.lid_force = 0.0
        self.other_box_contact = 0.0
        self.load_contact_forces.clear()

    def receive(self, headers, points, friction, *, box, lid, source_support, support_path,
                returning, phase, monitor, simulation_s, open_angle):
        for h in headers:
            if not h.num_contact_data:
                continue
            paths = [
                str(PhysicsSchemaTools.intToSdfPath(getattr(h, k)))
                for k in ("actor0", "actor1", "collider0", "collider1")
            ]
            actors = set(paths[:2])
            inds = range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)
            records = [points[i] for i in inds]
            impulse = np.sum([p.impulse for p in records], axis=0) / DT
            magnitude = float(np.linalg.norm(impulse))
            if box in actors:
                sign = 1.0 if paths[0] == box else -1.0
                surface = paths[3] if paths[0] == box else paths[2]
                if returning and not surface.startswith(support_path + "/"):
                    self.other_box_contact += magnitude
                start = h.friction_anchors_offset
                anchor_ids = range(start, start + h.num_friction_anchors_data)
                shear = sign * sum(friction[k].impulse[2] for k in anchor_ids) / DT
                vertical = float(impulse[2]) * sign + shear
                if phase in {"release", "verified"}:
                    self.load_contact_forces[surface] = self.load_contact_forces.get(surface, 0.0) + vertical
                if any(p.startswith(source_support) for p in paths):
                    self.dock_support += vertical
                    self.dock_contacts.update(p for p in paths if p.startswith(source_support))
                if any(p.startswith(support_path) for p in paths):
                    self.seat_support += vertical
                    self.seat_support_shear += shear
                for i, robot in enumerate(self.models):
                    for j, finger in enumerate(sorted(robot.fingers)):
                        if finger in actors:
                            load = abs(float(impulse[1]))
                            self.normals[i] += load
                            self.finger_normals[i, j] += load
                            self.vertical_traction[i] += vertical
            lid_touch = lid in actors and bool(actors & self.models[1].fingers)
            if lid_touch:
                sample = {
                    "simulation_s": simulation_s,
                    "collision_separation_mm": min(p.separation for p in records) * 1000.0,
                    "contact_point_world_m": list(records[0].position),
                    "force_N": magnitude,
                    "colliders": paths[2:],
                    "angle_deg": open_angle(),
                }
                if self.first_lid_proximity is None:
                    self.first_lid_proximity = sample
                if magnitude >= 0.008 and self.first_lid_contact is None:
                    self.first_lid_contact = sample
                self.lid_force += magnitude
            if not monitor or magnitude < 0.30:
                continue
            if phase == "push_lid" and lid_touch:
                if magnitude > 4.0:
                    self.stop = f"Cover pushing force reached {magnitude:.2f} N."
                continue
            if phase in LOAD_PHASES and box in actors and any(actors & robot.fingers for robot in self.models):
                continue
            roots = {
                i for i, prefix in enumerate(ARM_PATHS) if any(item.startswith(prefix + "/") for item in actors)
            }
            if roots:
                registered_base = {model.base for model in self.models}
                if actors & registered_base and len(roots) == 1:
                    continue
                if len(roots) == 2 or any(not any(q.startswith(r + "/") for r in ARM_PATHS) for q in actors):
                    self.stop = f"Unexpected robot contact {paths[:2]} ({magnitude:.2f} N)."
            if (
                lid in actors
                and any(p.startswith("/World/Tubes/Rack_B_") for p in paths)
                and phase == "push_lid"
            ):
                self.stop = f"The cover hit a vial at an opening of {open_angle():.2f} degrees."
