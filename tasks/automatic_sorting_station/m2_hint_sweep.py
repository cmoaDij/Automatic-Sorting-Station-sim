"""Measure slot membership of the rasterized hint after live central-marker registration."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from m2_layout import (
    CURRENT_SCENE,
    INSTALLATIONS,
    LIGHTS,
    SLOTS,
    positions,
    vision_geometry,
)
from m2_target_check import constrain_bias
from perception.vision import WristVision, slot_center
from pxr import Usd


def measure(scene, records, light):
    stage = Usd.Stage.Open(str(scene))
    vision = WristVision(vision_geometry(stage))
    cells = positions(stage)
    local = np.array(
        [slot_center(vision.rack, "Rack_" + rack, slot) for rack, _, _, slot in SLOTS]
    )
    axes = np.column_stack((cells[10] - cells[0], cells[1] - cells[0]))
    axes /= np.linalg.norm(axes, axis=0)
    physical = np.broadcast_to(axes, (len(cells), 3, 2))
    width = vision.rack["clear_width_m"]
    poses = [row for row in records if row["passed"] and row["light"] == light]
    for surface, h in (("opening", 0), ("cap", vision.rack["tube_top_m"])):
        center = cells + [0, 0, h]
        for dimension in (0, 1):
            for offset in (-5, -3, 0, 3, 5):
                request = np.zeros((len(cells), 2))
                request[:, dimension] = offset / 1000
                smallest = np.full(len(cells), np.inf)
                largest = np.zeros(len(cells))
                margin = np.full(len(cells), np.inf)
                valid = np.ones(len(cells), bool)
                for pose in poses:
                    camera = np.asarray(pose["world_from_camera"])
                    registration = np.asarray(pose["world_from_rack"])
                    anchor = (local + [0, 0, h]) @ registration[
                        :3, :3
                    ].T + registration[:3, 3]
                    registered = np.broadcast_to(registration[:3, :2], physical.shape)
                    bias, centered = constrain_bias(
                        vision.K,
                        np.broadcast_to(camera, (1, len(cells), 4, 4)),
                        center,
                        physical,
                        width,
                        anchor,
                        registered,
                        request,
                    )
                    valid &= centered
                    amplitude = abs(bias[:, dimension]) * 1000
                    smallest = np.minimum(smallest, amplitude)
                    largest = np.maximum(largest, amplitude)
                    point = anchor + bias @ registration[:3, :2].T
                    image = ((point - camera[:3, 3]) @ camera[:3, :3]) @ vision.K.T
                    peak = np.rint(image[:, :2] / image[:, 2:3])
                    for dx, dy in ((-0.5, -0.5), (-0.5, 0.5), (0.5, -0.5), (0.5, 0.5)):
                        ray = (
                            np.c_[peak + [dx, dy], np.ones(len(cells))]
                            @ np.linalg.inv(vision.K).T
                            @ camera[:3, :3].T
                        )
                        xyz = (
                            camera[:3, 3]
                            + ray * ((center[:, 2] - camera[2, 3]) / ray[:, 2])[:, None]
                        )
                        margin = np.minimum(
                            margin, width / 2 - abs((xyz - center) @ axes).max(1)
                        )
                for i, (rack, _, _, slot) in enumerate(SLOTS):
                    yield {
                        "layout": scene.stem,
                        "light": light,
                        "rack": rack,
                        "slot": slot,
                        "surface": surface,
                        "axis": "xy"[dimension],
                        "requested_mm": offset,
                        "views": len(poses),
                        "min_applied_abs_mm": smallest[i] if poses else None,
                        "max_applied_abs_mm": largest[i] if poses else None,
                        "min_pixel_corner_margin_mm": 1000 * margin[i]
                        if poses
                        else None,
                        "passed": bool(poses and valid[i] and margin[i] > 0),
                    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", newline="") as stream:
        writer = None
        for layout in INSTALLATIONS:
            name = "station" if layout == "observed" else layout
            scene = CURRENT_SCENE.with_name(name + ".usda")
            records = json.loads(
                (args.runs / ("registered_" + name) / "overview.json").read_text()
            )
            for light in LIGHTS:
                for row in measure(scene, records, light):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
