"""Run-local visual overrides for the directional work light and milky rack grid."""

import numpy as np


def configure(stage, seed=0):
    from pxr import Gf, UsdShade

    rig = stage.GetPrimAtPath("/World/Lighting")
    profile = rig.GetCustomDataByKey("stationLightProfile") if rig else None
    if profile in ("episode2", "side_lamp", "cap_lighting"):
        return {"profile": profile, "seed": seed, "source": "composed V2 lighting"}
    rng = np.random.default_rng(seed)
    gain = float(rng.uniform(.90, 1.10)) if seed else 1.
    warmth = float(rng.uniform(.94, .99)) if seed else .965
    paths = {}

    def attr(path, value):
        target = stage.GetAttributeAtPath(path)
        if not target:
            raise ValueError(f"Missing native appearance attribute {path}")
        target.Set(value)
        paths[path] = list(value) if isinstance(value, (Gf.Vec3f, Gf.Vec3d)) else value

    attr("/World/Lighting/Ambient.inputs:intensity", 500. * gain)
    attr("/World/Lighting/Key.inputs:intensity", 650. * gain)
    attr("/World/Lighting/WorkbenchFill.inputs:intensity", 1250. * gain)
    attr("/World/Lighting/WorkbenchFill.inputs:width", .78)
    attr("/World/Lighting/WorkbenchFill.inputs:height", .60)
    attr("/World/Lighting/WorkbenchFill.xformOp:translate", Gf.Vec3d(.07, -.13, 1.53))
    attr("/World/Lighting/WorkbenchFill.inputs:color", Gf.Vec3f(1., warmth, .91))
    attr("/World/Materials/Divider/Preview.inputs:diffuseColor", Gf.Vec3f(.89, .87, .78))
    attr("/World/Materials/Divider/Preview.inputs:roughness", .58)
    # A small subsurface-like fill reproduces diffuse transmission in the real
    # translucent walls. Scope it to the existing divider shader.
    preview = UsdShade.Shader.Get(stage, "/World/Materials/Divider/Preview")
    from pxr import Sdf

    fill = Gf.Vec3f(.065, .059, .042)
    preview.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(fill)
    paths["/World/Materials/Divider/Preview.inputs:emissiveColor"] = list(fill)
    return {"seed": seed, "attributes": paths}


def export(base, directory):
    """Compose a reusable look layer over the accepted station and copy its evidence."""
    import json
    import os
    import shutil
    from pxr import Usd

    base, directory = base.resolve(), directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    scene = directory / "automatic_sorting_station.usda"
    stage = Usd.Stage.CreateNew(str(scene))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(base, directory)]
    receipt = configure(stage)
    stage.GetRootLayer().Save()
    shutil.copy2(base.with_name("v4_scene_evidence.json"), directory / "v4_scene_evidence.json")
    (directory / "appearance.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return scene


def compare(directory, before, after, target_uv):
    import cv2
    import json

    u, v = np.rint(target_uv).astype(int)
    measures = {}
    for name, frame in (("before", before), ("after", after)):
        crop = frame[max(0,v-55):v+55, max(0,u-55):u+55]
        grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        saturation = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1]
        selected = grey[saturation < 70]
        measures[name] = {"mean_gray_8bit":float(grey.mean()),
                          "median_low_saturation_gray_8bit":float(np.median(selected)) if len(selected) else None}
    side_by_side = cv2.resize(np.hstack((before, after)), (800, 300), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(directory / "registered.jpg"), side_by_side):
        raise OSError("Failed to save the fixed-camera appearance comparison.")
    summary = {"target_uv":list(target_uv), "roi_size_px":[110,110], "measurements":measures}
    (directory / "photometry.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(export(args.base, args.directory))
