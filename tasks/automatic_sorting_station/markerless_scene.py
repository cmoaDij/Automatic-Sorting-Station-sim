"""Derive the RGB-D box geometry and remove visual labels from a scene."""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
from cooperative_scene import BOX, LID
from pxr import Sdf, Usd, UsdGeom
from side_d455 import author_camera
from station_geometry import apply


def bounds(stage, path, reference):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    part = stage.GetPrimAtPath(path)
    if not part:
        raise ValueError(f"The box calibration mesh is missing at {path}.")
    box = cache.ComputeRelativeBound(part, stage.GetPrimAtPath(reference)).ComputeAlignedRange()
    return [list(box.GetMin()), list(box.GetMax())]


def label_paths(stage, params):
    table = params["white_table"]
    boxes = (BOX, LID, table["green_box"], params["green_lid"])
    for path in boxes:
        for item in stage.GetPrimAtPath(path).GetChildren():
            if item.GetName().startswith("D435Tag_") or item.GetName() == "LidPrint":
                yield str(item.GetPath())
    dock = "/World/D435Tag_24"
    if stage.GetPrimAtPath(dock).IsActive():
        yield dock


def remove_labels(stage, params):
    removed = list(label_paths(stage, params))
    for path in removed:
        stage.GetPrimAtPath(path).SetActive(False)
    return removed


def geometry_profile(stage, params, calibrations):
    table = params["white_table"]
    old_dock = np.asarray(calibrations["YellowBox"]["support_poses"]["Dock_B"])
    boxes = {}
    parts = (("YellowBox", BOX, LID, apply(np.linalg.inv(old_dock), np.array(params["world_hinge_pivot_m"]))),
             ("GreenBox", table["green_box"], params["green_lid"], params["green_hinge_pivot_body_m"]))
    for name, body, lid, pivot in parts:
        values = dict(calibrations[name])
        values.pop("body_tags", None)
        values.pop("lid_tags", None)
        boxes[name] = {
            **values,
            "body_bounds_m": bounds(stage, body + "/Shell/Surface", body),
            "lid_bounds_m": bounds(stage, lid + "/CAD/Surface", lid),
            "hinge_pivot_body_m": np.asarray(pivot).tolist(),
        }
    floor = apply(old_dock, np.array([.0625, .0625, boxes["YellowBox"]["body_bounds_m"][0][2]]))
    return {"boxes": boxes, "dock_floor_center_m": floor.tolist(), "dock_floor_half_width_m": .043}


def derive(source, output):
    params = json.loads(source.with_name("model_parameters.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=False)
    layer = Sdf.Layer.CreateNew(str(output))
    layer.subLayerPaths = [os.path.relpath(source, output.parent)]
    stage = Usd.Stage.Open(layer)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    if "box_rgbd_geometry" not in params:
        params["box_rgbd_geometry"] = geometry_profile(stage, params, params["d435_box_tags"]["boxes"])
    params.pop("d435_box_tags", None)
    params["removed_box_labels"] = sorted(set(params.get("removed_box_labels", ())) | set(remove_labels(stage, params)))
    params["side_d455"] = author_camera(stage, pixel_center_intrinsics=True)
    layer.Save()
    output.with_name("model_parameters.json").write_text(json.dumps(params, indent=2) + "\n")
    shutil.copy2(source.with_name("v4_scene_evidence.json"), output.with_name("v4_scene_evidence.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    derive(args.scene.resolve(strict=True), args.output.resolve())
