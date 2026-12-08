"""Render the previous and current V2 layouts from the episode-2 precontact wrist pose."""

import argparse
import json
from pathlib import Path

import numpy as np

from simulation.config import PROJECT
from simulation.versions import DERIVATIVE, SCANNED, artifact_path

EPISODE = PROJECT / "insertion_training/insertion_training/episode2/training"
# Image rectangles in the recorded 640 x 480 stream, indexed from the top left.
REGIONS = {"left_insert": (35, 140, 100, 120), "right_insert": (315, 110, 83, 98),
           "dark_support": (485, 300, 86, 70)}


def medians(image):
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return {name: float(np.median(gray[y:y+h, x:x+w])) for name, (x,y,w,h) in REGIONS.items()}


def render(path, gains, args, results, sample):
    import cv2
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import open_stage
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation
    from simulation.cameras import Camera
    from simulation.lighting import apply_light_scale

    if not open_stage(str(path)):
        raise OSError(path)
    world = World(physics_dt=1/240, rendering_dt=1/30, stage_units_in_meters=1., physics_prim_path="/World/Physics",
                  set_defaults=False, backend="numpy", device="cpu")
    stage = world.stage
    stage.SetEditTarget(stage.GetSessionLayer())
    evidence = json.loads(path.with_name("v4_scene_evidence.json").read_text())
    optics = evidence["geometry"]["d435"]
    width, height = optics["image_wh"]
    k = np.array(optics["intrinsics_px"])
    cam = UsdGeom.Camera.Define(stage, "/World/PhotometryCamera")
    focal = 16.
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(width*focal/k[0,0])
    cam.CreateVerticalApertureAttr(height*focal/k[1,1])
    cam.CreateHorizontalApertureOffsetAttr((width/2-k[0,2])*focal/k[0,0])
    cam.CreateVerticalApertureOffsetAttr((k[1,2]-height/2)*focal/k[1,1])
    cam.CreateClippingRangeAttr(Gf.Vec2f(.005, 20.))
    pose = sample["input"]["precontact"]["flange_pose_m_rad"]
    flange = np.eye(4)
    flange[:3,:3] = Rotation.from_euler("xyz", pose[3:]).as_matrix()
    flange[:3,3] = pose[:3]
    optical = np.array(evidence["world_from_base"]) @ flange @ optics["sdk_flange_from_color_optical"]
    optical[2,3] += evidence["teacher_release_shift_m"]
    usd_pose = optical @ np.diag([1.,-1.,-1.,1.])
    cam.MakeMatrixXform().Set(Gf.Matrix4d(*usd_pose.T.ravel().tolist()))
    # Isolate the three material regions with the same sparse diagnostic inventory on both stages.
    for vial in stage.GetPrimAtPath("/World/Tubes").GetChildren():
        if vial.GetName().startswith("Rack_B_") and vial.GetName() != "Rack_B_R01_C07":
            vial.SetActive(False)
    world.reset()
    camera = Camera(world, str(cam.GetPath()), (width, height))
    try:
        for gain in gains:
            name = "previous_v2" if gain is None else f"episode2_gain_{gain:g}"
            if gain is not None:
                apply_light_scale(stage, gain)
            image = camera.capture(18)
            if not cv2.imwrite(str(args.output / (name + ".png")), image):
                raise OSError(name)
            results["rendered_medians"][name] = medians(image)
    finally:
        camera.close()
        world.stop()
        World.clear_instance()
        omni.usd.get_context().close_stage()


def main():
    import cv2
    from isaacsim import SimulationApp
    from simulation import close_app

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    args.output = artifact_path(args.output, "v2/open")
    args.output.mkdir(parents=True, exist_ok=False)
    sample = next(row for row in map(json.loads, (EPISODE/"samples.jsonl").read_text().splitlines())
                  if row["attempt_index"] == 3)
    results = {"camera_sample": sample["sample_id"], "regions_xywh": REGIONS, "grayscale": "OpenCV BGR2GRAY, 8-bit",
               "real_medians": {}, "rendered_medians": {}}
    for p in sorted((EPISODE / "observations").rglob("*.png")):
        results["real_medians"][str(p.relative_to(EPISODE))] = medians(cv2.imread(str(p)))
    app = SimulationApp(dict(headless=True, active_gpu=args.gpu, physics_gpu=0, multi_gpu=False, limit_cpu_threads=8))
    status = 1
    try:
        render(DERIVATIVE / "open/automatic_sorting_station.usda", (None,), args, results, sample)
        render(SCANNED / "open/automatic_sorting_station.usda", (.5, 1., 2.), args, results, sample)
        (args.output/"photometry.json").write_text(json.dumps(results, indent=2)+"\n")
        status = 0
    except Exception:
        import traceback
        traceback.print_exc()
    finally:
        close_app(app, status)


if __name__ == "__main__":
    main()
