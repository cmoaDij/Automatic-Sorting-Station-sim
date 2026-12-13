"""Bind authorized stock-only starts for the standard continuous M4 chain."""

import csv
import hashlib
import json
from pathlib import Path

from m2_layout import LIGHTS, PROJECT, REGISTERED_FIXTURE, SLOTS, overview_catalog
from m4_curriculum import M3, PICKUP_SCENE, RAPP

SCHEMA = "m4_chain_stock_start_v1"
RECIPE_FIELDS = {"schema", "split", "load", "light", "remove_neighbor", "files"}
PINNED_FILES = {
    "stock_scene", "exchange_plan", "prepared_scene", "grip_route", "overview_catalog", "cad_receipt",
}
BOX_LOADS = {"empty-box": "empty", "six-vial-box": "six_vials"}
EXPECTED_ORDER = "A/F5", "A/G5"


def _read(path):
    return json.loads(path.read_bytes())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path):
    return path.resolve().relative_to(PROJECT).as_posix()


def _unpinned_path(name):
    path = (PROJECT / name).resolve(strict=True)
    if _relative(path) != name:
        raise ValueError(f"The chain input must use its canonical workspace-relative path: {name}")
    return path


def _pin(row):
    path = _unpinned_path(row["path"])
    if _sha(path) != row["sha256"]:
        raise ValueError(f"The authorized chain setup file changed: {path}")
    return path


def _tube_address(rack, row, column):
    return f"/World/Tubes/Rack_{rack}_R{row+1:02d}_C{column+1:02d}"


def _stock_only(base, derivative, removed):
    from pxr import Sdf, Usd, UsdPhysics

    station = Usd.Stage.Open(str(derivative))
    layer = station.GetRootLayer()
    allowed = {"/", "/World", "/World/Tubes", removed}
    nodes = []
    layer.Traverse("/", lambda path: nodes.append(str(path)))
    if (layer.subLayerPaths != [str(base)] or layer.defaultPrim != "World"
            or layer.subLayerOffsets != [Sdf.LayerOffset()] or set(nodes) != allowed
            or set(layer.pseudoRoot.ListInfoKeys()) != {"subLayerOffsets", "defaultPrim", "subLayers"}):
        raise ValueError("The chain fixture must be a stock-only derivative of the registered scene")
    for path in allowed - {"/"}:
        spec = layer.GetPrimAtPath(path)
        keys = {"specifier", "active"} if path == removed else {"specifier"}
        if spec.specifier != Sdf.SpecifierOver or set(spec.ListInfoKeys()) != keys or (path == removed and spec.active):
            raise ValueError("The chain fixture authors a change beyond its approved neighbor vacancy")

    def stock(stage):
        return {str(prim.GetPath()) for prim in stage.GetPrimAtPath("/World/Tubes").GetChildren()
                if prim.HasAPI(UsdPhysics.RigidBodyAPI)}

    nominal = stock(Usd.Stage.Open(str(base)))
    observed = stock(station)
    if removed not in nominal or observed != nominal - {removed}:
        raise ValueError("The chain vacancy must remove exactly one real occupied slot")
    return station


def _camera_setup(path, scene, route, light):
    preferred = REGISTERED_FIXTURE / "overviews/station.json"
    if path != preferred:
        raise ValueError("The stock-only chain uses the archived nominal installed overview")
    views = overview_catalog(scene, path)
    survey = next(row for row in views if row["light"] == light and row["passed"] and row["visible_slots"] == 200)
    if survey["q"] != route["survey_to_pick"][0]:
        raise ValueError("The authorized lamp overview must start the checked continuous sort route")
    optical = PROJECT / RAPP / "slots.csv"
    with optical.open(encoding="utf-8") as stream:
        relevant = {f'{row["rack"]}/{row["slot"]}': row for row in csv.DictReader(stream)
                    if row["layout"] == "observed" and row["light"] == light
                    and f'{row["rack"]}/{row["slot"]}' in EXPECTED_ORDER}
    if set(relevant) != set(EXPECTED_ORDER) or any(
        float(row["side_lamp_scale"]) != LIGHTS[light]
        or any(row[key] != "True" for key in ("tag_registration", "in_crop", "correct_address",
                                             "pick_projection", "place_projection"))
        for row in relevant.values()
    ):
        raise ValueError("The chain lamp needs measured optical coverage for both ordered cells")
    return survey, optical


def _scene_asset_inputs(stage):
    from pxr import Ar, Sdf

    assets = {layer.realPath for layer in stage.GetUsedLayers() if layer.realPath}
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            kind = attribute.GetTypeName()
            if kind == Sdf.ValueTypeNames.Asset:
                values = (attribute.Get(),)
            elif kind == Sdf.ValueTypeNames.AssetArray:
                values = attribute.Get() or ()
            else:
                continue
            assets.update(value.resolvedPath for value in values if value and value.resolvedPath)
    files = {Path(Ar.SplitPackageRelativePathOuter(asset)[0] if Ar.IsPackageRelativePath(asset) else asset)
             for asset in assets}
    return {_relative(path): _sha(path) for path in files}


def load_recipe(binding, split):
    """Verify the exact one-vial scene, checked route and unchanged exchange plan."""
    from pxr import Usd

    pathname = _pin(binding)
    recipe = _read(pathname)
    if (set(recipe) != RECIPE_FIELDS or recipe["schema"] != SCHEMA or recipe["split"] != split
            or recipe["load"] not in BOX_LOADS or recipe["light"] not in LIGHTS
            or set(recipe["files"]) != PINNED_FILES):
        raise ValueError("Invalid authorized chain recipe or evaluation split")
    slots = {f"{rack}/{name}": (rack, row, col) for rack, row, col, name in SLOTS}
    address = recipe["remove_neighbor"]
    if address not in slots or address in EXPECTED_ORDER:
        raise ValueError("The source and destination cannot be removed")
    rack, row, col = slots[address]
    if rack != "A" or min(max(abs(row - slots[slot][1]), abs(col - slots[slot][2]))
                          for slot in EXPECTED_ORDER) != 1:
        raise ValueError("The stock-only chain recipe requires an immediate Rack A order neighbor")
    removed = _tube_address(rack, row, col)
    files = {name: _pin(pin) for name, pin in recipe["files"].items()}
    nominal = (PROJECT / PICKUP_SCENE).resolve(strict=True)
    station = _stock_only(nominal, files["stock_scene"], removed)
    prepared = Usd.Stage.Open(str(files["prepared_scene"]))
    layer = prepared.GetRootLayer()
    if layer.subLayerPaths != [str(files["stock_scene"])]:
        raise ValueError("The loaded station was authored against a different stock fixture")

    plan = _read(files["exchange_plan"])
    nominal_plan = _read(PROJECT / M3 / "rack_b_route.json")
    if plan != (nominal_plan | {"source_scene": str(files["stock_scene"])}):
        raise ValueError("A stock-only chain must preserve every registered box exchange path and pose")
    [selected] = _read(files["grip_route"])
    reference = PROJECT / "MyResults/M4/exchange_geometry" / BOX_LOADS[recipe["load"]] / "sort_route.json"
    [registered] = _read(reference)
    transit = selected["exchange_transit"]
    reference_geometry = registered["exchange_transit"] | {"scene": str(files["prepared_scene"]),
                                                            "scene_sha256": _sha(files["prepared_scene"])}
    if selected != (registered | {"exchange_transit": reference_geometry}) or transit != reference_geometry:
        raise ValueError("The prepared sort path differs from its registered load-specific geometry")
    cad = _read(files["cad_receipt"])
    outputs = cad["outputs_sha256"]
    if (cad["status"] != "native_inputs_cpu_verified" or cad["stock_only_change"] != {"path": removed, "active": False}
            or cad["plan_source_scene"] != str(files["stock_scene"]) or cad["cad_route"] != transit
            or any(outputs[path.name] != _sha(path) for name, path in files.items()
                   if name in ("stock_scene", "prepared_scene", "grip_route", "exchange_plan"))):
        raise ValueError("The CPU CAD receipt does not authorize the requested loaded stock geometry")
    survey, optical = _camera_setup(files["overview_catalog"], files["stock_scene"], selected, recipe["light"])
    pins = {name: value for name, value in cad["source_input_sha256"].items()
            if Path(name).suffix in {".usd", ".usda", ".usdc", ".usdz"}}
    for name, expected in pins.items():
        if _sha(_unpinned_path(name)) != expected:
            raise ValueError(f"The underlying chain USD layer changed: {name}")
    observed_assets = _scene_asset_inputs(prepared)
    pins.update(observed_assets)
    pins.update({_relative(path): _sha(path) for path in (pathname, *files.values(), nominal, reference, optical)})
    for slot in EXPECTED_ORDER:
        prim = station.GetPrimAtPath(_tube_address(*slots[slot]))
        if bool(prim and prim.IsActive()) != (slot == EXPECTED_ORDER[0]):
            raise ValueError("The chain recipe must preserve the real source and vacant destination")
    return {**recipe, "files": files, "pins": pins, "cad": cad, "survey": survey,
            "physical_condition": f'{recipe["load"]}/vacate_{address.replace("/", "_")}'}


def recipe_table(bindings, split):
    """Validate the authorized table once and reject aliases of one physical condition."""
    recipes = [(binding, load_recipe(binding, split)) for binding in bindings]
    starts = [row["physical_condition"] for _, row in recipes]
    if len(starts) != len(set(starts)):
        raise ValueError("Chain starts must differ physically; lamp, seed and filename do not create a new start")
    return recipes


def recipe_inputs(table, inputs):
    pins = dict(inputs)
    for _, setup in table:
        for path, sha in setup["pins"].items():
            if path in pins and pins[path] != sha:
                raise ValueError(f"Chain recipes disagree on a shared file digest: {path}")
            pins[path] = sha
    return pins
