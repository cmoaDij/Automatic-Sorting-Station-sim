"""Apply the operator's 11.8 mm shaft dimension to the five registered layouts."""

import argparse
import os
from pathlib import Path

import numpy as np
from m2_layout import INSTALLATIONS
from pxr import Gf, Sdf, Usd, UsdGeom, Vt


def build(source, output):
    output.mkdir(parents=True, exist_ok=False)
    geometry = Sdf.Layer.CreateNew(str(output / "shaft.usdc"))
    radius = 0.0118 / 2
    for layout in INSTALLATIONS:
        name = ("station" if layout == "observed" else layout) + ".usda"
        stage = Usd.Stage.CreateNew(str(output / name))
        layer = stage.GetRootLayer()
        layer.defaultPrim = "World"
        layer.subLayerPaths = ["shaft.usdc", os.path.relpath(source / name, output)]
        layer.Save()
        if layout != "observed":
            continue
        stage.SetEditTarget(geometry)
        for tube in stage.GetPrimAtPath("/World/Tubes").GetChildren():
            body = UsdGeom.Cylinder(tube.GetChild("Body"))
            old_radius = body.GetRadiusAttr().Get()
            body.GetRadiusAttr().Set(radius)
            tube.GetAttribute("vial:bodyRadiusM").Set(radius)
            half_height = body.GetHeightAttr().Get() / 2
            corner = Gf.Vec3f(radius, radius, half_height)
            body.GetExtentAttr().Set([-corner, corner])
            for part in ("Foot", "Neck", "QRCode"):
                mesh = UsdGeom.Mesh(tube.GetChild(part))
                points = np.array(mesh.GetPointsAttr().Get())
                radial = np.linalg.norm(points[:, :2], axis=1)
                # Move the label with the surface. On the tapers, adjust only
                # the ring shared with the shaft, retaining the tip and neck.
                ring = (
                    slice(None) if part == "QRCode" else np.isclose(radial, old_radius)
                )
                xy = points[ring, :2]
                points[ring, :2] = xy * (1 + (radius - old_radius) / radial[ring, None])
                updated = Vt.Vec3fArray.FromNumpy(points)
                mesh.GetPointsAttr().Set(updated)
                mesh.GetExtentAttr().Set(UsdGeom.PointBased.ComputeExtent(updated))
        geometry.Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source.resolve(), args.output.resolve())
