"""Observation-driven, collision-checked insertion for the full-stock simulation expert."""

import json

import numpy as np
from m2_insertion_plan import choose_insertion
from m2_layout import ROOT, SLOTS, fixture_directory, positions, vision_geometry
from m2_slot_faces import slot_faces
from motion import WRIST
from perception.vision import WristVision, slot_center


class WristInsertionAgent:
    def __init__(
        self,
        scene,
        world,
        index,
        output,
        overview=None,
        bias_xy_mm=(0, 0),
        light="reference",
    ):
        from m2_pick import dense_scene
        from m2_seated_height import top
        from piper_eaik import AnalyticPiper
        from pxr import Usd
        from simulation.cameras import Camera

        stage = Usd.Stage.Open(str(scene.resolve()))
        self.model = AnalyticPiper(stage)
        self.max_joint_speed = np.deg2rad(
            [
                stage.GetPrimAtPath(f"{self.model.root}/joints/{name}")
                .GetAttribute("physxJoint:maxJointVelocity")
                .Get()
                for name in self.model.arm_names
            ]
        )
        self.vision = WristVision(vision_geometry(stage))
        # USD projects to pixel edges. The RTX depth element at [v, u] samples
        # the ray at (u + 0.5, v + 0.5). Keep projections in array coordinates.
        self.vision.K[:2, 2] -= 0.5
        cells = positions(stage)
        self.cell = cells[index]
        self.collision, _, stock = dense_scene(
            stage, self.model, cells, "/World/Tubes/Rack_A_R01_C01"
        )
        stock(index)
        rack, _, _, slot = SLOTS[index]
        if overview is None:
            if light != "reference":
                raise ValueError(
                    "Supply an overview catalog for the selected simulated lamp gain"
                )
            registration = json.loads(
                (
                    fixture_directory(scene)
                    / "overviews"
                    / (scene.stem + "_registration.json")
                ).read_text()
            )
        else:
            catalog = json.loads(overview.read_text())
            registration = next(
                (
                    row
                    for row in catalog
                    if row["passed"]
                    and row["light"] == light
                    and row["visible_slots"] == len(SLOTS)
                    and row.get("world_from_rack") is not None
                ),
                None,
            )
            if registration is None:
                raise ValueError(
                    f"No overview at {light} with all slots visible and central-marker registration"
                )
        frame = np.asarray(registration["world_from_rack"])
        self.registered_axes = frame[:3, :2]
        self.anchor = frame[:3, 3] + frame[:3, :3] @ slot_center(
            self.vision.rack, "Rack_" + rack, slot
        )
        self.bias_m = np.asarray(bias_xy_mm) / 1000
        self.light = light
        start = 100 if rack == "B" else 0
        self.collision.target_box = ROOT + "/Box_" + rack
        self.rim_z = top(stage, self.collision.target_box + "/Shell/Surface")
        self.axes = np.column_stack(
            (cells[start + 10] - cells[start], cells[start + 1] - cells[start])
        )
        self.axes /= np.linalg.norm(self.axes, axis=0)
        self.wall_planes = slot_faces(
            stage,
            self.collision.target_box,
            self.cell,
            self.axes,
            self.vision.rack["clear_width_m"],
            self.vision.rack["pitch_m"],
        )
        self.camera = Camera(world, WRIST, self.vision.resolution, depth=True)
        self.output = output

    def close(self):
        self.camera.close()

    def __call__(self, plan, joints, move):
        return choose_insertion(self, plan, joints, move)
