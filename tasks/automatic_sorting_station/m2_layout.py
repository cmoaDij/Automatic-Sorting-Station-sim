"""M2 fixture coordinates, physical membership and simulated settings."""

import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
SCENE = PROJECT / "MyResults/M1_visual/station.usda"
GEOMETRY = (
    PROJECT
    / "real2sim/configs/automatic_sorting_station/versions/v2/eight_lobe_socket/open/v4_scene_evidence.json"
)
ROWS = "ABCDEFGHJK"
ROOT = "/World/Workstation"
SLOTS = [
    (rack, r, c, letter + str(c + 1))
    for rack in "AB"
    for r, letter in enumerate(ROWS)
    for c in range(10)
]
LIGHTS = {"low": 0.85, "reference": 1.0, "high": 1.15}
INSTALLATIONS = {
    "observed": [0.0, 0.0],
    "x_minus_5mm": [-0.005, 0.0],
    "x_plus_5mm": [0.005, 0.0],
    "y_minus_5mm": [0.0, -0.005],
    "y_plus_5mm": [0.0, 0.005],
}


REGISTERED_FIXTURE = PROJECT / "MyResults/M2/inner_grip/observed"
CURRENT_SCENE = REGISTERED_FIXTURE.parent / "shaft_11p8/station_top_camera.usda"
RESTING_GAP_M = 0.000017


def fixture_directory(scene):
    """The shaft revision inherits the registered rack, camera and observation poses."""
    folder = scene.resolve().parent
    return REGISTERED_FIXTURE if folder == CURRENT_SCENE.parent else folder


def current_routes(scene=CURRENT_SCENE):
    """Use the fixture's motion seeds until this tube has its own reviewed paths."""
    for folder in (scene.resolve().parent, fixture_directory(scene)):
        reviewed = folder / "review/selected_paths.json"
        if reviewed.is_file():
            return reviewed
    return fixture_directory(scene) / "pick_paths.json"


def shaft_radius(stage):
    return stage.GetAttributeAtPath("/World/Tubes/Rack_A_R01_C01/Body.radius").Get()


def support_depths(stage):
    """Distance from each divider mouth to its own support surface."""
    from pxr import UsdGeom

    cache = UsdGeom.BBoxCache(0, ["default"])

    def top(path):
        return (
            cache.ComputeWorldBound(stage.GetPrimAtPath(path))
            .ComputeAlignedRange()
            .GetMax()[2]
        )

    return {
        rack: top(f"{ROOT}/Box_{rack}/Dividers/CADGrid/Surface")
        - top(f"{ROOT}/Box_{rack}/SlotFloor")
        for rack in "AB"
    }


def vision_geometry(stage):
    data = json.loads(GEOMETRY.read_text())["geometry"]
    data["rack"]["shaft_radius_m"] = shaft_radius(stage)
    recorded = (
        stage.GetPrimAtPath(ROOT + "/RackFrame")
        .GetAttribute("station:seatedCapAboveGridM")
        .Get()
    )
    if recorded is not None:
        data["rack"]["tube_top_m"] = recorded
    return data


def overview_catalog(scene, supplied):
    if supplied:
        return json.loads(supplied.read_text())
    folder = PROJECT / "MyResults/M2"
    if fixture_directory(scene) == REGISTERED_FIXTURE and scene.stem in {
        "station",
        *INSTALLATIONS,
    }:
        return json.loads(
            (REGISTERED_FIXTURE / "overviews" / (scene.stem + ".json")).read_text()
        )
    if scene.resolve().parent != folder or scene.stem not in {
        "station",
        *INSTALLATIONS,
    }:
        raise ValueError(
            "Survey this installation with m2-overview and supply --overview-catalog"
        )
    return json.loads(
        (folder / "refinement/overviews" / (scene.stem + ".json")).read_text()
    )


def slot_path(rack, r, c):
    return f"{ROOT}/Box_{rack}/Slots/R{r + 1:02d}_C{c + 1:02d}"


def shift_fixture(stage, xy):
    from pxr import Gf, UsdGeom

    # Both boxes, their docks, the printed markers and the plate form one installation.
    # The robot mounts, scanner, room and spare box on the other table stay fixed.
    parts = [
        "PerforatedPlate",
        "RackFrame",
        "Rack_A",
        "Rack_B",
        "Markers",
        "Box_A",
        "Box_B",
        "Box_ALid",
        "Box_BLid",
    ]
    for path in [ROOT + "/" + name for name in parts] + ["/World/Tubes"]:
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        # Translation in the parent's frame before the authored local rotations.
        old = xf.GetLocalTransformation()
        value = Gf.Matrix4d(old)
        t = old.ExtractTranslation()
        value.SetTranslateOnly(t + Gf.Vec3d(*map(float, xy), 0))
        xf.MakeMatrixXform().Set(value)


def positions(stage):
    from pxr import UsdGeom

    cache = UsdGeom.XformCache()
    return np.array(
        [
            np.array(
                cache.GetLocalToWorldTransform(stage.GetPrimAtPath(slot_path(r, i, j)))
            )[3, :3]
            for r, i, j, _ in SLOTS
        ]
    )


def author(output, offsets):
    import os

    from pxr import Gf, Usd, UsdGeom
    from scipy.spatial.transform import Rotation

    output.mkdir(parents=True, exist_ok=True)
    base = output / "station.usda"
    stage = Usd.Stage.CreateNew(str(base))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(SCENE, output)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    f = ROOT + "/Robot/flange_link/SDKFlange"
    eye = np.array(
        json.loads(GEOMETRY.read_text())["geometry"]["d435"][
            "sdk_flange_from_color_optical"
        ]
    )
    eye[:3, :3] = Rotation.from_matrix(eye[:3, :3]).as_matrix()
    cache = UsdGeom.XformCache()
    world = lambda path: (
        np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
    )
    for path, axis in (
        (f + "/WristCamera/OpticalView", np.diag([1, -1, -1, 1])),
        (f + "/WristColorOptical", np.eye(4)),
    ):
        camera = stage.GetPrimAtPath(path)
        local = (
            np.linalg.inv(world(str(camera.GetParent().GetPath())))
            @ world(f)
            @ eye
            @ axis
        )
        UsdGeom.Xformable(camera).MakeMatrixXform().Set(
            Gf.Matrix4d(*local.T.ravel().tolist())
        )
    stage.GetRootLayer().Save()
    for name, xy in offsets.items():
        if name == "observed" and not np.any(xy):
            continue
        path = output / (name + ".usda")
        derivative = Usd.Stage.CreateNew(str(path))
        derivative.GetRootLayer().subLayerPaths = [base.name]
        derivative.SetDefaultPrim(derivative.GetPrimAtPath("/World"))
        shift_fixture(derivative, xy)
        derivative.GetRootLayer().Save()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new directory for derived installation layers")
    author(args.output, INSTALLATIONS)
