"""PhysX contact monitoring for vials, lids and two-arm box handling."""

from collections import deque

import numpy as np
from motion import FINGERS, MotionError
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType
from place_vial import InsertionTrip
from pxr import PhysicsSchemaTools, PhysxSchema, UsdPhysics

from .config import PHYSICS_DT


class Contacts:
    def __init__(self, scene, watched, *, full_report, lid_path=None, opposite_path=None, replacement=None):
        self.scene = scene
        self.full_report = full_report
        stage = scene.stage
        for body in watched:
            PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(body)).CreateThresholdAttr(0.)
        self.watched = watched
        self.lid_path = lid_path
        self.lid_mode = None
        self.lid_force = 0.0
        self.lid_history = deque(maxlen=6)
        self.lid_fingers = {f"{opposite_path}/gripper_link{i}" for i in (1, 2)} if lid_path else set()
        self.green_lid = replacement["green_lid"] if replacement else None
        self.box_watch = {scene.dest_owner, replacement["white_table"]["green_box"], self.green_lid} if replacement else set()
        self.box_pad_indices = {pad: (arm, finger) for arm, pads in enumerate((FINGERS, self.lid_fingers))
                                for finger, pad in enumerate(sorted(pads))}
        self.box_body = None
        self.box_payload = set()
        self.box_supports = ()
        self.box_forces = np.zeros((2, 2))
        self.box_history = deque(maxlen=12)
        self.box_support_vertical = {}
        self.box_support_history = deque(maxlen=12)
        self.box_pad_forces = np.zeros((2, 2))
        self.box_pad_history = deque(maxlen=12)
        self.actor_paths = {}
        self.opposite_links = set()
        self.lid_watch = set()
        if lid_path:
            self.opposite_links = {str(prim.GetPath()) for prim in stage.GetPrimAtPath(opposite_path).GetChildren()
                                   if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetName() != "base_link"}
            self.lid_watch = self.opposite_links | {lid_path}
            for body in self.lid_watch:
                PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(body)).CreateThresholdAttr(0.)
        self.box_reporters = {
            body: PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(body)).CreateThresholdAttr(20.)
            for body in self.box_watch
        }
        self.box_arm_links = self.watched - {scene.source_path} | self.opposite_links
        self.mode = "free"
        self.max_force = {}
        self.touched_jaws = set()
        self.vial_contacts = {}
        self.blocked = None
        self.transfer_monitor = None
        self.transfer_contacts = {}
        self.insertion_stop = None
        self.divider_contact_n = 0.0
        self.pad_forces = {}
        self.pad_history = deque(maxlen=16)
        self.unfiltered_pads = None
        self.unfiltered_history = deque(maxlen=16)
        interface = get_physx_simulation_interface()
        self.subscription = (interface.subscribe_full_contact_report_events(self.receive) if self.full_report
                             else interface.subscribe_contact_report_events(self.receive))

    def receive(self, headers, points, friction=None):
        scene = self.scene
        for header in headers:
            actor0 = self.actor_path(header.actor0)
            actor1 = self.actor_path(header.actor1)
            pair = {actor0, actor1}
            if scene.source_path in pair:
                key = tuple(sorted((header.collider0, header.collider1)))
                if header.type == ContactEventType.CONTACT_LOST:
                    self.vial_contacts.pop(key, None)
                elif header.num_contact_data:
                    other = actor1 if actor0 == scene.source_path else actor0
                    collider = self.actor_path(header.collider1 if actor0 == scene.source_path else header.collider0)
                    if other in FINGERS:
                        self.vial_contacts[key] = other
                    elif scene.dest_floor in (other, collider):
                        begin = header.contact_data_offset
                        if any(points[i].impulse[2] != 0 for i in range(begin, begin + header.num_contact_data)):
                            self.vial_contacts[key] = scene.dest_floor
            if not header.num_contact_data:
                continue
            if self.box_body is not None and pair <= self.box_payload:
                continue
            if self.box_body is None and not self.lid_mode and pair & self.box_watch and not pair & self.watched:
                if not pair & self.opposite_links:
                    continue
            begin = header.contact_data_offset
            indices = range(begin, begin + header.num_contact_data)
            impulse = sum(float(np.linalg.norm(points[i].impulse)) for i in indices)
            force = impulse / PHYSICS_DT
            if self.unfiltered_pads is not None:
                for finger in pair & FINGERS:
                    self.unfiltered_pads[finger] = self.unfiltered_pads.get(finger, 0.) + force
            if self.box_body is not None and pair & self.box_payload:
                if self.box_body in pair:
                    pad = next((self.box_pad_indices[path] for path in pair if path in self.box_pad_indices), None)
                    if pad is not None:
                        normal = np.sum([points[i].impulse for i in indices], axis=0) / PHYSICS_DT
                        start = header.friction_anchors_offset
                        traction = sum(friction[i].impulse[2] for i in
                                       range(start, start + header.num_friction_anchors_data)) / PHYSICS_DT
                        arm, _ = pad
                        pressure = abs(float(normal[1]))
                        self.box_forces[arm, 0] += pressure
                        self.box_pad_forces[pad] += pressure
                        sign = 1. if actor0 == self.box_body else -1.
                        self.box_forces[arm, 1] += sign * (normal[2] + traction)
                        continue
                if not pair & self.box_arm_links:
                    support = [str(PhysicsSchemaTools.intToSdfPath(part))
                               for part in (header.collider0, header.collider1)]
                    base = next((base for base in self.box_supports
                                 if any(path == base or path.startswith(base + "/") for path in support)), None)
                    if base is not None and self.box_body in pair:
                        vertical = sum(points[i].impulse[2] for i in indices)
                        start = header.friction_anchors_offset
                        vertical += sum(friction[i].impulse[2] for i in
                                        range(start, start + header.num_friction_anchors_data))
                        sign = 1. if actor0 == self.box_body else -1.
                        self.box_support_vertical[base] = self.box_support_vertical.get(base, 0.) + sign * vertical / PHYSICS_DT
                    if base is None and force > .30:
                        self.note_contact(actor0, actor1, force)
                    continue
            opening = self.lid_mode in {"open_approach", "open_press", "seat_approach", "seat_press"}
            active_lid = self.green_lid if opening else self.lid_path
            lid_fingers = FINGERS if opening else self.lid_fingers
            if self.lid_mode and active_lid in pair:
                if pair & lid_fingers and self.lid_mode in {"press", "open_press", "seat_press"}:
                    self.lid_force += force
                    self.max_force["lid"] = max(self.max_force.get("lid", 0.), self.lid_force)
                    if self.lid_force <= (3.0 if opening else 4.0):
                        continue
                if (pair & lid_fingers and force > .008
                        or any(actor.startswith("/World/Tubes/") for actor in pair) and force > .08):
                    self.note_contact(actor0, actor1, force)
                    continue
            if self.box_body is not None:
                if pair & self.box_arm_links and force > .30:
                    self.note_contact(actor0, actor1, force)
                continue
            if pair & self.box_watch and not pair & (self.watched | self.opposite_links):
                continue
            if (pair & self.lid_watch and not pair & self.watched
                    and not ((self.lid_mode or self.box_watch) and pair & self.opposite_links)):
                continue
            if scene.source_path in pair:
                other = actor1 if actor0 == scene.source_path else actor0
                collider = str(PhysicsSchemaTools.intToSdfPath(header.collider1 if actor0 == scene.source_path
                                                              else header.collider0))
                if other == self.insertion_stop and self.mode in {"insert", "recover"}:
                    self.max_force["test_stop"] = max(self.max_force.get("test_stop", 0.), force)
                    if force > 1.0 and self.mode == "insert":
                        self.note_contact(actor0, actor1, force)
                    continue
                if other in FINGERS and self.mode in {"grasp", "hold", "insert", "recover", "release", "press"}:
                    if self.full_report:
                        self.pad_forces[other] = self.pad_forces.get(other, 0.0) + force
                    if force > .04:
                        self.touched_jaws.add(other)
                        self.max_force["pad"] = max(self.max_force.get("pad", 0.), force)
                    if force > 2.:
                        self.note_contact(actor0, actor1, force)
                    continue
                if other in {scene.source_floor, scene.dest_floor} or collider in {scene.source_floor, scene.dest_floor}:
                    continue
                if self.mode in {"insert", "recover", "release"} and collider.startswith(scene.dest_owner + "/Dividers/"):
                    self.divider_contact_n = max(force, self.divider_contact_n)
                    self.max_force["guide"] = max(self.max_force.get("guide", 0.), force)
                    if force <= .8:
                        continue
            if force > .12:
                self.note_contact(actor0, actor1, force)

    def note_contact(self, first, second, force):
        if self.transfer_monitor is None:
            self.blocked = {"actors": [first, second], "normal_force_N": force}
        else:
            pair = tuple(sorted((first, second)))
            self.transfer_contacts[pair] = max(force, self.transfer_contacts.get(pair, 0.))

    def actor_path(self, identifier):
        path = self.actor_paths.get(identifier)
        if path is None:
            path = self.actor_paths[identifier] = str(PhysicsSchemaTools.intToSdfPath(identifier))
        return path

    def watch_box_contacts(self, paths):
        for path, reporter in self.box_reporters.items():
            reporter.Set(0. if path in paths else 20.)

    def check(self):
        if self.transfer_monitor is not None:
            for pair, force in self.transfer_contacts.items():
                self.transfer_monitor.record("physics_contact", "Unexpected PhysX contact",
                                             actors=list(pair), normal_force_N=force)
            self.transfer_contacts.clear()
            return
        if self.blocked:
            collision = self.blocked
            self.blocked = None
            if self.full_report and self.mode == "insert":
                raise InsertionTrip("Insertion reached the independent contact limit.",
                                    {"cause": "unexpected_contact_force_limit", **collision})
            raise MotionError(f"Unexpected PhysX contact: {collision}.")

    def update_jaws(self):
        self.pad_history.append(tuple(self.pad_forces.get(side, 0.0) for side in sorted(FINGERS)))
        if self.unfiltered_pads is not None:
            self.unfiltered_history.append(tuple(self.unfiltered_pads.get(side, 0.) for side in sorted(FINGERS)))
            self.unfiltered_pads.clear()
        if self.lid_mode:
            self.lid_history.append(self.lid_force)
        if self.box_body is not None:
            self.box_history.append(self.box_forces.copy())
            self.box_pad_history.append(self.box_pad_forces.copy())
            self.box_support_history.append(self.box_support_vertical.copy())

    def jaw_force(self):
        return float(np.min(np.mean(self.pad_history, axis=0))) if self.pad_history else 0.0

    def unfiltered_jaw_force(self):
        """Bilateral jaw force from every contacted body, without object identity."""
        return float(np.min(np.mean(self.unfiltered_history, axis=0))) if self.unfiltered_history else 0.

    def lid_feedback(self):
        return float(np.mean(self.lid_history)) if self.lid_history else 0.0

    def box_feedback(self):
        return np.mean(self.box_history, axis=0) if self.box_history else np.zeros((2, 2))

    def box_pad_feedback(self):
        return np.mean(self.box_pad_history, axis=0) if self.box_pad_history else np.zeros((2, 2))
