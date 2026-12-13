"""Author development placement stock around a vacant destination."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from m2_layout import PROJECT, SLOTS, slot_path
from m2_sort import tube_path
from m4_curriculum import PICKUP_SCENE
from simulation.config import QR_DECODER
from simulation.results import write_json


SLOT_BY_ADDRESS = {f"{rack}/{label}": (rack, row, col, label) for rack, row, col, label in SLOTS}
VIAL_PATHS = {address: tube_path(slot) for address, slot in SLOT_BY_ADDRESS.items()}
SCHEMA = "m4_place_inventory_v1"
VACATE_TARGET_ONLY = "vacate_target_only"
SPARSE_DESTINATION = "sparse_destination"
DENSE_DESTINATION = "dense_destination"
MODES = (VACATE_TARGET_ONLY, SPARSE_DESTINATION, DENSE_DESTINATION)


def _occupied(stage):
    return [address for address, path in VIAL_PATHS.items()
            if (vial := stage.GetPrimAtPath(path)) and vial.IsActive()]


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def adjacent_addresses(destination):
    rack, row, col, _ = SLOT_BY_ADDRESS[destination]
    return {address for address, (r, i, j, _) in SLOT_BY_ADDRESS.items()
            if r == rack and max(abs(i - row), abs(j - col)) == 1}


def vacant_addresses(source, destination, mode):
    neighbors = adjacent_addresses(destination) - {source} if mode == SPARSE_DESTINATION else set()
    return {destination} | neighbors


def _fill_neighbors(stage, output, source, additions):
    import numpy as np
    from pxr import Sdf, UsdGeom, UsdShade

    from m3_box_setup import set_world_pose
    from motion import pose

    spec = importlib.util.spec_from_file_location("station_qr", QR_DECODER)
    qr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qr)
    template_path = VIAL_PATHS[source]
    source_seat = slot_path(*SLOT_BY_ADDRESS[source][:3])
    seat_from_vial = np.linalg.solve(pose(stage, source_seat), pose(stage, template_path))
    template_label = stage.GetPrimAtPath(template_path).GetChild("QRCode")
    label_material, _ = UsdShade.MaterialBindingAPI(template_label).ComputeBoundMaterial()
    atlas_material = UsdShade.Material.Define(stage, "/World/Materials/M4DenseVialLabel")
    atlas_material.GetPrim().GetReferences().AddInternalReference(label_material.GetPath())
    atlas_material.GetPrim().GetChild("Texture").GetAttribute("inputs:file").Set(Sdf.AssetPath("./dense_qr.png"))
    rack = SLOT_BY_ADDRESS[additions[0]][0]
    cells = {(SLOT_BY_ADDRESS[address][1], SLOT_BY_ADDRESS[address][2]) for address in additions}
    occupancy = ["".join("1" if (i, j) in cells else "0" for j in range(10)) for i in range(10)]
    labels = qr.label_atlas({rack: {"occupancy": occupancy}}, output / "dense_qr.png")
    for address in additions:
        box, row, col, _ = SLOT_BY_ADDRESS[address]
        path, seat = VIAL_PATHS[address], slot_path(box, row, col)
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        prim.GetReferences().AddInternalReference(template_path)
        set_world_pose(stage, path, pose(stage, seat) @ seat_from_vial)
        prim.GetRelationship("tube:initialSlot").SetTargets([seat])
        payload = qr.vial_payload(box, row + 1, col + 1)
        prim.GetAttribute("tube:qrPayload").Set(payload)
        label = prim.GetChild("QRCode")
        s0, t0, s1, t1 = labels[payload]
        uv = UsdGeom.PrimvarsAPI(label).GetPrimvar("st")
        vertices = np.asarray(uv.Get())
        normalized = (vertices - vertices.min(axis=0)) / np.ptp(vertices, axis=0)
        uv.Set([tuple(uv_pair) for uv_pair in normalized * [s1 - s0, t1 - t0] + [s0, t0]])
        UsdShade.MaterialBindingAPI(label).Bind(atlas_material)


def author_placement_inventory(output, source, destination, *, mode=VACATE_TARGET_ONLY,
                               base_scene=PROJECT / PICKUP_SCENE):
    """Derive a destination stock pattern while retaining the original pickup vial."""
    from pxr import Ar, Usd

    if source not in VIAL_PATHS or destination not in VIAL_PATHS or source == destination:
        raise ValueError("Choose distinct registered pickup and placement addresses")
    if mode not in MODES:
        raise ValueError(f"Unsupported placement inventory mode {mode!r}")
    base_scene = base_scene.resolve(strict=True)
    base = Usd.Stage.Open(str(base_scene))
    before = _occupied(base)
    if source not in before:
        raise ValueError(f"The base scene has no active source vial at {source}")
    source_path, destination_path = VIAL_PATHS[source], VIAL_PATHS[destination]
    payload = base.GetPrimAtPath(source_path).GetAttribute("tube:qrPayload").Get()
    if not payload:
        raise ValueError(f"The source vial at {source} has no scanner payload")
    layers = sorted({
        Path(Ar.SplitPackageRelativePathOuter(layer.realPath)[0] if Ar.IsPackageRelativePath(layer.realPath)
             else layer.realPath)
        for layer in base.GetUsedLayers() if layer.realPath
    })
    base_hashes = {str(path): _sha256(path) for path in layers}

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scene = output / "station.usda"
    stage = Usd.Stage.CreateNew(str(scene))
    stage.GetRootLayer().subLayerPaths = [str(base_scene)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    vacate = vacant_addresses(source, destination, mode)
    removed = [address for address in before if address in vacate]
    for address in removed:
        stage.GetPrimAtPath(VIAL_PATHS[address]).SetActive(False)
    additions = sorted(adjacent_addresses(destination) - set(before)) if mode == DENSE_DESTINATION else []
    if additions:
        _fill_neighbors(stage, output, source, additions)

    after = _occupied(stage)
    expected_stock = (set(before) - vacate) | set(additions)
    if (set(after) != expected_stock
            or stage.GetPrimAtPath(source_path).GetAttribute("tube:qrPayload").Get() != payload):
        raise RuntimeError(f"The placement derivative does not match its {mode} inventory")
    stage.GetRootLayer().Save()
    report = {
        "schema": SCHEMA,
        "mode": mode,
        "source": source,
        "destination": destination,
        "source_vial_prim": source_path,
        "destination_vial_prim": destination_path,
        "source_qr_payload": payload,
        "base_scene": str(base_scene),
        "base_scene_layers_sha256": base_hashes,
        "scene": str(scene),
        "scene_sha256": _sha256(scene),
        "occupied_before": before,
        "occupied_after": after,
        "deactivated_addresses": removed,
    }
    if mode == DENSE_DESTINATION:
        report["added_addresses"] = additions
        if additions:
            report["dense_qr_atlas_sha256"] = _sha256(output / "dense_qr.png")
    write_json(output / "inventory.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, choices=VIAL_PATHS)
    parser.add_argument("--destination", required=True, choices=VIAL_PATHS)
    parser.add_argument("--mode", choices=MODES, default=VACATE_TARGET_ONLY)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = author_placement_inventory(args.output, args.source, args.destination, mode=args.mode)
    print(json.dumps({key: report[key] for key in ("scene", "scene_sha256", "deactivated_addresses")}))
