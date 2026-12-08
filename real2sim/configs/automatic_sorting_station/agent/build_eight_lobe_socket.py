"""Revise the cap recess using the two December rack photographs."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

V2 = Path(__file__).resolve().parents[1] / "versions/v2"
PARENT = V2 / "cap_lighting"
TIP_RADIUS = 0.00350
VALLEY_RADIUS = 0.00280


def write_socket(path):
    old = Usd.Stage.Open(str(V2 / "scan12_1_body12/vial.usdc"))
    cap = UsdGeom.Mesh.Get(old, "/Vial/Cap")
    points = np.array(cap.GetPointsAttr().Get())
    counts = cap.GetFaceVertexCountsAttr().Get()
    # The last polygon closes the blind socket. Each vertex has a matching
    # mouth vertex on the adjacent turned ring, at the same azimuth.
    floor = np.asarray(cap.GetFaceVertexIndicesAttr().Get())[-counts[-1] :]
    lip = floor - len(floor)
    original_radii = np.linalg.norm(points[lip, :2], axis=1)
    taper = np.linalg.norm(points[floor, :2], axis=1) / original_radii
    direction = points[lip, :2] / original_radii[:, None]
    phase = 8 * np.arctan2(direction[:, 1], direction[:, 0])
    # On the aligned real contours the second harmonic is 0.15-0.17 of the
    # first. It sharpens the tips while retaining the observed round valleys.
    profile = np.cos(phase) + 0.16 * (np.cos(2 * phase) - 1)
    radius = (TIP_RADIUS + VALLEY_RADIUS + (TIP_RADIUS - VALLEY_RADIUS) * profile) / 2
    points[lip, :2] = direction * radius[:, None]
    points[floor, :2] = direction * (radius * taper)[:, None]

    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Vial").GetPrim())
    UsdGeom.Mesh(stage.OverridePrim("/Vial/Cap")).CreatePointsAttr(points.tolist())
    stage.GetRootLayer().Save()


def build(folder):
    folder.mkdir(parents=True, exist_ok=False)
    write_socket(folder / "socket.usdc")
    for layout in ("open", "placement", "transport", "transport-fill"):
        dest = folder / layout
        dest.mkdir()
        parent = PARENT / layout / "automatic_sorting_station.usda"
        stage = Usd.Stage.CreateNew(str(dest / parent.name))
        stage.GetRootLayer().subLayerPaths = [os.path.relpath(parent, dest)]
        stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        for vial in stage.GetPrimAtPath("/World/Tubes").GetChildren():
            if vial.HasAPI(UsdPhysics.RigidBodyAPI):
                vial.GetReferences().AddReference("../socket.usdc")
        stage.GetRootLayer().Save()

        calibration = parent.with_name("v4_scene_evidence.json")
        if calibration.is_file():
            data = json.loads(calibration.read_text())
            provenance = data.get("teacher_geometry_provenance", {})
            for key in ("source_layer", "source_evidence"):
                if key in provenance:
                    provenance[key] = os.path.relpath((parent.parent / provenance[key]).resolve(), dest)
            (dest / calibration.name).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output.resolve())
