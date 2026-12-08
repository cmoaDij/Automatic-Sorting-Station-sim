"""Recover the recorded exposed height after fitting the longer scanned vial."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from cooperative_scene import PLASTIC_DENSITY_KG_M3, matrix, set_local
from m2_layout import GEOMETRY, INSTALLATIONS, PROJECT, ROOT, shift_fixture
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


def top(stage, path):
    box = UsdGeom.BBoxCache(0, ["default"]).ComputeWorldBound(stage.GetPrimAtPath(path))
    return box.ComputeAlignedRange().GetMax()[2]


def build(base, out):
    source = PROJECT / "real2sim/configs/automatic_sorting_station/v4_station.json"
    exposure = json.loads(source.read_text())["rack"]["tube_top_m"]
    out.mkdir(parents=True, exist_ok=False)
    entry = out / "station.usda"
    stage = Usd.Stage.CreateNew(str(entry))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(base.resolve(), out)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    # The SDK tool offset locates a commanded point. The two metal fingers and
    # their inward pads retain the independently photographed mechanical mount.
    design = Usd.Stage.Open(str(GEOMETRY.with_name("automatic_sorting_station.usda")))
    for number in (1, 2):
        path = f"{ROOT}/Robot/gripper_link{number}/FingerCAD"
        mount = UsdGeom.Xformable(design.GetPrimAtPath(path)).GetLocalTransformation()
        UsdGeom.Xformable(stage.GetPrimAtPath(path)).MakeMatrixXform().Set(mount)
    stage.GetPrimAtPath(ROOT + "/Robot/joints/gripper").CreateAttribute(
        "station:registeredFingerMount", Sdf.ValueTypeNames.Bool
    ).Set(True)
    tube = "/World/Tubes/Rack_A_R01_C01"
    vial_height = top(stage, tube + "/Cap") - matrix(stage, tube)[2, 3]
    records = {}
    for name in ("Box_A", "Box_B", "SpareBox"):
        box = ROOT + "/" + name
        grid = top(stage, box + "/Dividers/CADGrid/Surface")
        rim = top(stage, box + "/Shell/Surface")
        plate = top(stage, box + "/HandlingCollisions/Plate")
        path = box + "/SlotFloor"
        previous = top(stage, path)
        floor = grid + exposure - vial_height
        if not plate < floor < rim - vial_height:
            raise ValueError(
                f"Support for {name} must lie above its base and recess the seated vial"
            )
        # Keep the CAD shell and calibrated divider. Model the material between the
        # shell base and the measured support as one solid layer on this rigid body.
        world = matrix(stage, path)
        parent = matrix(stage, box)
        size = UsdGeom.Cube.Get(stage, path).GetSizeAttr().Get()
        old_volume = abs(np.linalg.det(world[:3, :3])) * size**3
        old_center = np.linalg.solve(parent, world[:, 3])[:3]
        world[:3, 2] *= (floor - plate) / (size * np.linalg.norm(world[:3, 2]))
        world[2, 3] = (floor + plate) / 2
        local = np.linalg.solve(parent, world)
        set_local(stage, path, local)
        volume = abs(np.linalg.det(world[:3, :3])) * size**3
        mass = UsdPhysics.MassAPI(stage.GetPrimAtPath(box))
        old_mass = mass.GetMassAttr().Get()
        new_mass = old_mass + PLASTIC_DENSITY_KG_M3 * (volume - old_volume)
        moment = old_mass * np.array(mass.GetCenterOfMassAttr().Get())
        moment += PLASTIC_DENSITY_KG_M3 * (
            volume * local[:3, 3] - old_volume * old_center
        )
        mass.GetMassAttr().Set(new_mass)
        mass.GetCenterOfMassAttr().Set(Gf.Vec3f(*map(float, moment / new_mass)))
        records[name] = {
            "floor_shift_m": floor - previous,
            "floor_z_m": floor,
            "grid_z_m": grid,
            "rim_z_m": rim,
            "seated_cap_above_grid_m": exposure,
            "seated_cap_below_rim_m": rim - grid - exposure,
            "support_thickness_m": floor - plate,
            "box_mass_kg": new_mass,
        }
    for prim in stage.GetPrimAtPath("/World/Tubes").GetChildren():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rack = prim.GetName().split("_")[1]
            xf = UsdGeom.Xformable(prim)
            local = xf.GetLocalTransformation()
            offset = Gf.Vec3d(0, 0, records["Box_" + rack]["floor_shift_m"])
            local.SetTranslateOnly(local.ExtractTranslation() + offset)
            xf.MakeMatrixXform().Set(local)
    for rack in "AB":
        stage.GetPrimAtPath(ROOT + "/Rack_" + rack).GetAttribute(
            "tubeRack:floorZLocalM"
        ).Set(exposure - vial_height)
    stage.GetPrimAtPath(ROOT + "/RackFrame").CreateAttribute(
        "station:seatedCapAboveGridM", Sdf.ValueTypeNames.Double
    ).Set(exposure)
    stage.GetRootLayer().Save()
    for name, xy in INSTALLATIONS.items():
        if name == "observed":
            continue
        moved = Usd.Stage.CreateNew(str(out / (name + ".usda")))
        moved.GetRootLayer().subLayerPaths = [entry.name]
        moved.SetDefaultPrim(moved.GetPrimAtPath("/World"))
        shift_fixture(moved, xy)
        moved.GetRootLayer().Save()
    (out / "seating.json").write_text(
        json.dumps(
            {
                "source": str(source.relative_to(PROJECT)),
                "vial_height_m": vial_height,
                "boxes": records,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.base, args.output)
