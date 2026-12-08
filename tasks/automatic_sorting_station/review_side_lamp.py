"""Compare four December photographs with the V2 open station in Isaac Sim RTX."""

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
from simulation.config import PROJECT
from simulation.versions import CAP_LIGHTING, SCANNED, SIDE_LAMP, artifact_path

PHOTOS = PROJECT / "RealScene/20261205完善/光照和试管盒完善"
SOURCES = {"front": "场景正面.jpg", "side": "场景侧面.jpg", "box1": "盒1光照.jpg", "box2": "盒2光照.jpg"}
RESOLUTION = (960, 720)
# Approximate pinhole intrinsics from 23 mm full-frame-equivalent EXIF and
# the 4:3 frame diagonal. The poses map OpenCV camera axes to the USD world.
FOCAL_PX = 637.905225659
POSES = {
    "front": [
        [0.999789395, 0.005964412, 0.019636494, 0.231342873],
        [-0.016443637, -0.339675488, 0.940398942, -0.780438602],
        [0.012278963, -0.940523784, -0.339505874, 1.312079015],
        [0.0, 0.0, 0.0, 1.0],
    ],
    "side": [
        [-0.055595282, -0.369143461, 0.927708074, -0.672183959],
        [-0.998269536, 0.038380454, -0.044551927, 0.166194108],
        [-0.019159805, -0.928579585, -0.370638444, 1.379821429],
        [0.0, 0.0, 0.0, 1.0],
    ],
    "box1": [
        [0.999964587, -0.007957134, 0.00274013, 0.171834143],
        [-0.008357546, -0.977156593, 0.212356173, -0.053960775],
        [0.00098779, -0.212371554, -0.977188491, 1.224257016],
        [0.0, 0.0, 0.0, 1.0],
    ],
    "box2": [
        [0.999993839, -0.003401367, -0.000867451, 0.287952672],
        [-0.003214057, -0.986571385, 0.163299027, -0.017225031],
        [-0.001411242, -0.163295233, -0.986576239, 1.21487571],
        [0.0, 0.0, 0.0, 1.0],
    ],
}
# Six 7 x 7 patches per rack in box2, located on neutral, unoccupied areas
# shared by the photograph and the render despite the different vial inventories.
PATCHES = {
    "red": [(272, 450), (97, 595), (132, 520), (222, 500), (222, 570), (202, 425)],
    "yellow": [(568, 615), (473, 465), (448, 600), (608, 465), (493, 545), (638, 640)],
}


def sample_boxes(bgr):
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {
        name: float(np.median(np.concatenate([gray[y - 3 : y + 4, x - 3 : x + 4].ravel() for x, y in xy])))
        for name, xy in PATCHES.items()
    }


def camera_paths(stage):
    from pxr import Gf, UsdGeom

    cameras = {}
    for name, pose in POSES.items():
        camera = UsdGeom.Camera.Define(stage, "/World/SideLampReview/" + name)
        matrix = np.array(pose) @ np.diag([1.0, -1.0, -1.0, 1.0])
        camera.MakeMatrixXform().Set(Gf.Matrix4d(*matrix.T.ravel().tolist()))
        camera.CreateFocalLengthAttr(20.0)
        camera.CreateHorizontalApertureAttr(20.0 * RESOLUTION[0] / FOCAL_PX)
        camera.CreateVerticalApertureAttr(20.0 * RESOLUTION[1] / FOCAL_PX)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 12.0))
        cameras[name] = str(camera.GetPath())

    camera = UsdGeom.Camera.Define(stage, "/World/SideLampReview/Overview")
    camera.MakeMatrixXform().Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(-0.82, -1.18, 1.77), Gf.Vec3d(0.22, 0.085, 1.026), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )
    camera.CreateFocalLengthAttr(23.0)
    camera.CreateHorizontalApertureAttr(27.0)
    camera.CreateVerticalApertureAttr(20.25)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 12.0))
    cameras["overview"] = str(camera.GetPath())
    return cameras


def cap_contrast(stage, image):
    """Sample each visible cap center and rim in the registered 1920 x 1440 view."""
    import cv2
    from pxr import Gf, UsdGeom

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    camera_from_world = np.linalg.inv(POSES["box2"])
    cache = UsdGeom.XformCache()
    per_rack = {"Rack_A": [], "Rack_B": []}
    for vial in stage.GetPrimAtPath("/World/Tubes").GetChildren():
        height = vial.GetAttribute("vial:heightM").Get()
        center = cache.GetLocalToWorldTransform(vial).Transform(Gf.Vec3d(0.0, 0.0, height))
        x, y, z, _ = camera_from_world @ np.r_[center, 1.0]
        px_per_m = 2.0 * FOCAL_PX / z
        u, v = 960 + x * px_per_m, 720 + y * px_per_m
        # Stay inside the socket or on its flat rim even in the oblique camera view.
        xx, yy = np.meshgrid(np.arange(round(u) - 20, round(u) + 21), np.arange(round(v) - 20, round(v) + 21))
        radius = np.hypot(xx - u, yy - v) / px_per_m
        values = gray[yy, xx]
        floor = np.median(values[radius < 0.0010])
        rim = np.median(values[(radius > 0.0029) & (radius < 0.0037)])
        per_rack[vial.GetName().rsplit("_", 2)[0]].append(rim - floor)
    return {
        name: {"count": len(values), "median_rim_minus_floor": float(np.median(values))}
        for name, values in per_rack.items()
    }


def render(revision, output, report, *, current, cap_review):
    import cv2
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import open_stage
    from simulation.cameras import Camera
    from simulation.lighting import apply_light_scale

    path = revision / "open/automatic_sorting_station.usda"
    if not open_stage(str(path)):
        raise OSError(path)
    world = World(
        physics_dt=1 / 240,
        rendering_dt=1 / 30,
        stage_units_in_meters=1.0,
        physics_prim_path="/World/Physics",
        set_defaults=False,
        backend="numpy",
        device="cpu",
    )
    stage = world.stage
    stage.SetEditTarget(stage.GetSessionLayer())
    paths = camera_paths(stage)
    world.reset()
    for _ in range(96):
        world.step(render=False)
    for view, path in paths.items():
        if not current and view != "box2":
            continue
        camera = Camera(world, path, RESOLUTION)
        try:
            gains = (0.0, 1.0, 2.0) if current and view in ("box1", "box2") else (1.0,)
            for gain in gains:
                name = f"current_{view}_{gain:g}" if current else f"previous_{view}"
                if current:
                    settings = apply_light_scale(stage, 1.0, gain)
                    report["lamp_settings"][str(gain)] = settings
                image = camera.capture(48)
                if not cv2.imwrite(str(output / (name + ".png")), image):
                    raise OSError(name)
                if view == "box2":
                    report["medians"][name] = sample_boxes(image)
        finally:
            camera.close()
    if cap_review:
        name = "current" if current else "previous"
        apply_light_scale(stage, 1.0, 1.0)
        camera = Camera(world, paths["box2"], (1920, 1440))
        try:
            image = camera.capture(64)
            if not cv2.imwrite(str(output / f"{name}_caps.png"), image):
                raise OSError(name)
            report["cap_contrast"][name] = cap_contrast(stage, image)
        finally:
            camera.close()
    world.stop()
    World.clear_instance()
    omni.usd.get_context().close_stage()


def comparison(output, filename, panels):
    from PIL import Image, ImageDraw, ImageFont

    width, height = RESOLUTION
    pad, label_height = 16, 49
    sheet = Image.new(
        "RGB", (2 * width + 3 * pad, len(panels) * (height + label_height + pad) + pad), "#192127"
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 26)
    for row, pair in enumerate(panels):
        for column, (source, caption) in enumerate(pair):
            left = pad + column * (width + pad)
            top = pad + row * (height + label_height + pad)
            draw.text((left + 2, top + 5), caption, fill="#f4f6f5", font=font)
            with Image.open(source) as frame:
                sheet.paste(
                    frame.convert("RGB").resize(RESOLUTION, Image.Resampling.LANCZOS),
                    (left, top + label_height),
                )
    sheet.save(output / filename, quality=92, subsampling=0)


def compare_caps(output):
    from PIL import Image, ImageDraw, ImageFont

    # Coordinates in the registered 1920 x 1440 view. Each panel covers the
    # same area of the bench. The photo retains its actual tube inventory.
    regions = [(128, 846, 528, 1070), (911, 901, 1311, 1125)]
    sources = [
        (PHOTOS / SOURCES["box2"], "Real station"),
        (output / "previous_caps.png", "Previous V2"),
        (output / "current_caps.png", "Current V2"),
    ]
    sheet = Image.new("RGB", (1256, 570), "#192127")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans.ttf", 21)
    for col, (path, title) in enumerate(sources):
        with Image.open(path) as source:
            screen = source.convert("RGB").resize((1920, 1440), Image.Resampling.LANCZOS)
            for row, (box, label) in enumerate(zip(regions, ("Red box", "Yellow box"), strict=True)):
                x, y = 14 + 414 * col, 12 + row * 280
                draw.text((x, y), f"{title}  /  {label}", font=font, fill="white")
                sheet.paste(screen.crop(box), (x, y + 35))
    sheet.save(output / "cap_lighting_detail.jpg", quality=95, subsampling=0)


def main():
    import cv2
    from isaacsim import SimulationApp
    from simulation import close_app

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--revision", choices=("side_lamp", "cap_lighting"), default="cap_lighting")
    args = parser.parse_args()
    output = artifact_path(args.output, "v2/open")
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "source_directory": str(PHOTOS.relative_to(PROJECT)),
        "photos": SOURCES,
        "resolution": RESOLUTION,
        "renderer": "Isaac Sim 5.1 RTX",
        "physics": "96 CPU PhysX steps",
        "grayscale": "Median of all pixels in six 7 x 7 patches per box, OpenCV 8-bit BGR2GRAY.",
        "patch_centers_xy": PATCHES,
        "lamp_settings": {},
        "medians": {},
    }
    photo = cv2.imread(str(PHOTOS / SOURCES["box2"]))
    report["medians"]["real_box2"] = sample_boxes(cv2.resize(photo, RESOLUTION, interpolation=cv2.INTER_AREA))
    app = SimulationApp(
        {
            "headless": True,
            "active_gpu": args.gpu,
            "physics_gpu": 0,
            "multi_gpu": False,
            "limit_cpu_threads": 8,
        }
    )
    status = 1
    try:
        cap_review = args.revision == "cap_lighting"
        previous, selected = (SIDE_LAMP, CAP_LIGHTING) if cap_review else (SCANNED, SIDE_LAMP)
        report["previous_scene"] = str(previous.relative_to(PROJECT))
        report["current_scene"] = str(selected.relative_to(PROJECT))
        if cap_review:
            report["cap_contrast"] = {
                "view": "box2",
                "resolution": [1920, 1440],
                "metric": "Per-cap median grayscale of rim minus socket floor, 0-255.",
            }
        render(previous, output, report, current=False, cap_review=cap_review)
        render(selected, output, report, current=True, cap_review=cap_review)
        if cap_review:
            compare_caps(output)
        for filename, views in [
            ("side_lamp_station.jpg", [("front", "Front"), ("side", "Side")]),
            ("side_lamp_boxes.jpg", [("box1", "Box view 1"), ("box2", "Box view 2")]),
        ]:
            rows = [
                [
                    (PHOTOS / SOURCES[view], f"Real station  /  {label}"),
                    (output / f"current_{view}_1.png", f"V2 open  /  {label}"),
                ]
                for view, label in views
            ]
            comparison(output, filename, rows)
        comparison(
            output,
            "side_lamp_gain.jpg",
            [
                [
                    (PHOTOS / SOURCES["box2"], "Real station  /  Box view 2"),
                    (output / "current_box2_0.png", "V2 open  /  Side lamp off"),
                ],
                [
                    (output / "current_box2_1.png", "V2 open  /  Side lamp 1x"),
                    (output / "current_box2_2.png", "V2 open  /  Side lamp 2x"),
                ],
            ],
        )
        (output / "photometry.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        status = 0
    finally:
        if sys.exc_info()[0] is not None:
            traceback.print_exc()
        close_app(app, status)


if __name__ == "__main__":
    main()
