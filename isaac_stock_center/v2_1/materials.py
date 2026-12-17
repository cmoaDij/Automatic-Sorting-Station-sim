"""Share equal vial physics materials in a new USD layer before PhysX replication."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from m2_physics import prepare_colliders
from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

TUBES = "/World/Tubes"


def physics(prim):
    """All effective USD physics and PhysX values, including schema defaults."""
    fields = {}
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if name.startswith(("physics:", "physxMaterial:")):
            if attr.GetConnections() or attr.GetNumTimeSamples():
                raise ValueError(f"Variable material at {attr.GetPath()}")
            fields[name] = attr.Get()
    return prim.GetAppliedSchemas(), fields


def compose(source, target):
    if target.exists():
        raise FileExistsError(target)
    layer = Sdf.Layer.CreateNew(str(target))
    layer.subLayerPaths = [os.path.relpath(source, target.parent)]
    stage = Usd.Stage.Open(layer)
    base = Usd.Stage.Open(str(source))
    stage.SetDefaultPrim(stage.GetPrimAtPath(base.GetDefaultPrim().GetPath()))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(base))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(base))
    templates = {}
    replacements = {}
    prims = list(Usd.PrimRange(stage.GetPrimAtPath(TUBES)))
    for prim in prims:
        if prim.HasAPI(UsdPhysics.MaterialAPI):
            name = prim.GetName()
            copy = templates.setdefault(name, prim)
            if physics(copy) != physics(prim):
                raise ValueError(f"Different physical properties at {prim.GetPath()}")
            if prim != copy:
                replacements[prim.GetPath()] = copy.GetPath()
    if set(templates) != {"Cap", "VialBody"} or len(replacements) != 396:
        raise ValueError("Expected two materials on each of 199 vials")
    bindings = []
    for prim in prims:
        rel = prim.GetRelationship("material:binding:physics")
        if rel:
            (path,) = rel.GetTargets()
            if path in replacements:
                bindings.append((rel, replacements[path]))
    with Sdf.ChangeBlock():
        for rel, shared in bindings:
            rel.SetTargets([shared])
        for path in replacements:
            stage.GetPrimAtPath(path).RemoveAPI(UsdPhysics.MaterialAPI)
    layer.Save()
    return {
        "shared_per_station": {k: str(v.GetPath()) for k, v in templates.items()},
        "effective_properties": {k: physics(v)[1] for k, v in templates.items()},
        "replaced_physics_targets": len(bindings),
        "redundant_apis_removed": len(replacements),
    }


def inspect(scene):
    """Resolve every collider after the same conversion as the GPU runner."""
    stage = Usd.Stage.Open(str(scene))
    stage.SetEditTarget(stage.GetSessionLayer())
    colliders = prepare_colliders(stage)
    prims = list(Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()))
    shapes = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
    materials = {p.GetPath(): physics(p) for p in prims if p.HasAPI(UsdPhysics.MaterialAPI)}
    bound, _ = UsdShade.MaterialBindingAPI.ComputeBoundMaterials(shapes, "physics")
    values = {}
    uses = Counter()
    for shape, mat in zip(shapes, bound, strict=True):
        path = mat.GetPath() if mat else None
        values[shape.GetPath()] = materials.get(path)
        if shape.GetPath().HasPrefix(TUBES):
            if path not in materials:
                raise ValueError(f"No physics material at {shape.GetPath()}")
            uses[path.name] += 1
    visual = {
        p.GetPath(): p.GetRelationship("material:binding").GetTargets()
        for p in prims
        if p.HasRelationship("material:binding")
    }
    frame = {
        "root": str(stage.GetDefaultPrim().GetPath()),
        "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
        "up": UsdGeom.GetStageUpAxis(stage),
    }
    details = {
        **frame,
        "materials": len(materials),
        "shapes": len(shapes),
        "vial_shapes": uses,
        "visual_bindings": len(visual),
        "shafts": colliders["shafts"],
    }
    return details, (frame, values, visual, colliders)


def build(source, target):
    record = compose(source, target)
    before, original = inspect(source)
    after, pooled = inspect(target)
    if original != pooled:
        raise ValueError("Changed frame, collider paths, effective material values or visual bindings")
    print(json.dumps(dict(source=str(source), layer=str(target), before=before, after=after, **record), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    build(args.source, args.target)
