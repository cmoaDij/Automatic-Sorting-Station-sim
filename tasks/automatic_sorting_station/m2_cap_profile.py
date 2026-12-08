"""Represent the taper, rib troughs and recessed socket of the station's original vial mesh."""

import argparse
import os
from pathlib import Path

import numpy as np
from m2_contact_geometry import write_hull
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull


def surface_pieces(points):
    # The source contains eight exterior rings followed by the lip and the socket
    # floor. Each ring starts at the same azimuth, with four samples per outer rib.
    rings = points.reshape(10, -1, 3)
    radii = np.linalg.norm(rings[:, :, :2], axis=2)
    if (
        rings.shape[1] != 144
        or np.ptp(rings[:, :, 2], axis=1).max() > 1e-4
        or not np.all(np.diff(rings[:8, 0, 2]) > 0)
        or not np.all(radii[7] > radii[8])
    ):
        raise ValueError(
            "Expected the station's eight-rim exterior and recessed socket"
        )
    z = rings[:, 0, 2]
    interpolated = rings[5] + (rings[6] - rings[5]) * ((z[9] - z[5]) / (z[6] - z[5]))
    trough = int(np.argmin(radii[4, :4]))
    for sector in range(36):
        ids = (trough + sector * 4 + np.arange(5)) % len(rings[0])
        for band, stack in enumerate((rings[:4], rings[3:6], [rings[5], interpolated])):
            stack = np.asarray(stack)
            center = np.array([[0, 0, stack[0, 0, 2]], [0, 0, stack[-1, 0, 2]]])
            vertices = np.vstack([stack[:, ids].reshape(-1, 3), center])
            yield f"Side_{sector:02d}_{band}", vertices[ConvexHull(vertices).vertices]
        lip = np.vstack(
            [
                ring[ids]
                for ring in (interpolated, rings[6], rings[7], rings[8], rings[9])
            ]
        )
        yield f"Lip_{sector:02d}", lip[ConvexHull(lip).vertices]


def build(base, out):
    out.mkdir(parents=True, exist_ok=False)
    stage = Usd.Stage.Open(str(base.resolve()))
    source = stage.GetPrimAtPath("/World/Tubes/Rack_A_R01_C01/Cap")
    profile = Usd.Stage.CreateNew(str(out / "cap_profile.usda"))
    profile.SetDefaultPrim(UsdGeom.Xform.Define(profile, "/VialContact").GetPrim())
    for child in source.GetChildren():
        if child.HasAPI(UsdPhysics.CollisionAPI):
            profile.OverridePrim("/VialContact/Cap/" + child.GetName()).SetActive(False)
    points = np.array(UsdGeom.Mesh(source).GetPointsAttr().Get(), dtype=float) * 1000
    for name, vertices in surface_pieces(points):
        write_hull(profile, "/VialContact/Cap/" + name, vertices, source)
    profile.GetRootLayer().Save()
    binding = Usd.Stage.CreateNew(str(out / "tubes.usda"))
    for tube in stage.GetPrimAtPath("/World/Tubes").GetChildren():
        binding.OverridePrim(tube.GetPath()).GetReferences().AddReference(
            "cap_profile.usda", "/VialContact"
        )
    binding.GetRootLayer().Save()
    entry = Usd.Stage.CreateNew(str(out / base.name))
    entry.GetRootLayer().defaultPrim = "World"
    entry.GetRootLayer().subLayerPaths = ["tubes.usda", os.path.relpath(base, out)]
    entry.GetRootLayer().Save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.base, args.output)
