"""Compose the December station layouts and fit the two supplied STEP solids."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from build_station import add_collision
from import_station_step import read_step, tessellate

SOURCE = Path(__file__).resolve().parents[4] / "RealScene/20261205完善"
BUNDLE = SOURCE / "TubesSortingSim-scenes-2026-12-05"
DOCK = "/World/Workstation/Rack_A/Dock"
MARKER_SIDE = .0225  # Estimated from the printed square in the 30 mm CAD recess.


def mesh_from_step(stage, path, file, transform):
    vertices, faces = tessellate(read_step(file))
    points = transform(np.array(vertices))
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points.tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(np.asarray(faces).ravel().tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([tuple(points.min(axis=0)), tuple(points.max(axis=0))])
    prim = mesh.GetPrim()
    prim.SetCustomDataByKey("cadSourceName", file.name)
    prim.SetCustomDataByKey("cadSourceSHA256", hashlib.sha256(file.read_bytes()).hexdigest())
    add_collision(prim, "none")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material.Get(stage, "/World/Materials/Dock"))


def install_fixture(stage):
    # Rotate the source about its vertical CAD Y axis. The opening faces +world Y
    # and the mounting tab sits on the red dock's edge beside the yellow box.
    def in_dock(points):
        return [.190, 0., 0.] + points * [-1., 1., -1.]

    mesh_from_step(stage, DOCK + "/Surface", SOURCE / "固定基座v3.1-右(1).STEP", in_dock)
    # CAD Y = 99/80 mm and Z = 34.9/60.1 mm locate the four mating holes.
    mount = np.array([.015, .109, .0651])
    mesh_from_step(stage, DOCK + "/CenterHolder", SOURCE / "放置位v2.0(1).STEP",
                   lambda points: in_dock(points + mount))

    center = in_dock(np.array([-.015, -.001, -.0176]) + mount)
    marker = UsdGeom.Xform.Define(stage, DOCK + "/CenterTag")
    marker.AddTranslateOp().Set(Gf.Vec3d(*center))
    marker.GetPrim().CreateAttribute("aruco:id", Sdf.ValueTypeNames.Int).Set(4)
    marker.GetPrim().CreateAttribute("aruco:sideM", Sdf.ValueTypeNames.Double).Set(MARKER_SIDE)

    def tile(name, x, z, width, y, material):
        geom = UsdGeom.Cube.Define(stage, marker.GetPath().AppendChild(name))
        geom.CreateSizeAttr(1)
        geom.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        geom.AddScaleOp().Set(Gf.Vec3f(width, .0001, width))
        UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(UsdShade.Material.Get(stage, "/World/Materials/" + material))

    tile("Paper", 0., 0., .030, .00005, "Paper")
    pattern = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 4, 6)
    width = MARKER_SIDE / 6
    for row, col in np.argwhere(pattern == 0):
        tile(f"Ink_{row}_{col}", (row - 2.5) * width, (2.5 - col) * width, width, .00015, "Ink")


def build(output):
    output.mkdir(parents=True, exist_ok=False)
    placement = BUNDLE / "01-vial-placement"
    layouts = {
        "open": BUNDLE / "02-v31-open/automatic_sorting_station_open.usda",
        "transport": BUNDLE / "03-red-box-transport/red_box_white_table.usda",
        "transport-fill": BUNDLE / "03-red-box-transport/red_box_white_table_fill.usda",
    }
    # Share the same replacement mesh between all three compositions.
    fixture = Usd.Stage.CreateNew(str(output / "fixture.usdc"))
    # Bind materials by path using the actual base stage during authoring.
    fixture.GetRootLayer().subLayerPaths = [os.path.relpath(layouts["open"], output)]
    install_fixture(fixture)
    fixture.GetRootLayer().subLayerPaths = []
    fixture.Save()
    for name, base in layouts.items():
        folder = output / name
        folder.mkdir()
        stage = Usd.Stage.CreateNew(str(folder / "automatic_sorting_station.usda"))
        stage.GetRootLayer().subLayerPaths = ["../fixture.usdc", os.path.relpath(base, folder)]
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        if name == "open":
            # The supplied open stage raises the slots but inherits the lower RackFrame.
            root = "/World/Workstation"
            cache = UsdGeom.XformCache()
            def height(path):
                return cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root + path)).ExtractTranslation()[2]

            grid = height("/Rack_A/Slots/R01_C01")
            frame = UsdGeom.Xformable(stage.GetPrimAtPath(root + "/RackFrame"))
            matrix = frame.GetLocalTransformation()
            t = matrix.ExtractTranslation()
            matrix.SetTranslateOnly(Gf.Vec3d(t[0], t[1], t[2] + grid - height("/RackFrame")))
            frame.MakeMatrixXform().Set(matrix)
            evidence = json.loads((placement / "v4_scene_evidence.json").read_text())
            delta = grid - evidence["world_from_rack"][2][3]
            evidence["world_from_rack"][2][3] = grid
            base_from_world = np.linalg.inv(evidence["world_from_base"])
            evidence["geometry"]["base_from_rack"] = (base_from_world @ evidence["world_from_rack"]).tolist()
            rack = evidence["geometry"]["rack"]
            rack["marker_z_m"] = height("/Markers/Marker_04") - grid
            rack["outer_marker_world_z_m"] = height("/Markers/Marker_04")
            rack["center_marker_world_z_m"] = height("/Rack_A/Dock/CenterTag") + .0002
            rack["center_marker_side_m"] = MARKER_SIDE
            bounds = UsdGeom.BBoxCache(0., ["default"])
            def top(path):
                return bounds.ComputeWorldBound(stage.GetPrimAtPath(root + path)).ComputeAlignedRange().GetMax()[2]

            assembly = evidence["geometry"]["assembly"]
            assembly["marker_holder_top_rack_z_m"] = top("/Markers/Marker_04/Holder") - grid
            assembly["rack_dock_pocket_floor_rack_z_m"] = stage.GetPrimAtPath(
                root + "/Rack_A/Dock/Surface").GetCustomDataByKey("seatWorldZM") - grid
            for marker in ("Marker_04", "Marker_03"):
                corners = stage.GetAttributeAtPath(f"{root}/Markers/{marker}.aruco:cornersInRackM")
                corners.Set([Gf.Vec3d(c[0], c[1], rack["marker_z_m"]) for c in corners.Get()])
            for rack_name in ("Rack_A", "Rack_B"):
                floor = top(f"/{rack_name}/SlotFloor")
                owner = stage.GetPrimAtPath(f"{root}/{rack_name}")
                owner.GetAttribute("tubeRack:floorZLocalM").Set(floor - height("/" + rack_name))
                for slot in owner.GetChild("Slots").GetChildren():
                    z = cache.GetLocalToWorldTransform(slot).ExtractTranslation()[2]
                    slot.GetAttribute("tubeSlot:floorZLocalM").Set(floor - z)
            evidence["teacher_release_shift_m"] += delta
            evidence["f6_center_in_base_m"] = (base_from_world @ np.array([
                *cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root + "/Rack_B/Slots/R06_C06")).ExtractTranslation(), 1.]))[:3].tolist()
            evidence["teacher_geometry_provenance"] = {
                "source_evidence": os.path.relpath(placement / "v4_scene_evidence.json", folder),
                "source_layer": os.path.relpath(base, folder), "grid_top_z_m": grid,
                "marker_z_m": height("/Markers/Marker_04"), "floor_z_m": grid + evidence["slot_floor_rack_z_m"],
            }
            (folder / "v4_scene_evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        stage.Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for the editable V2 layers.")
    build(parser.parse_args().output.resolve())
