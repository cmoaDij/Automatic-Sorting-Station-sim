"""Build a render-only derivative of M1 from the registered SDGS photographs."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pycolmap
from plyfile import PlyData, PlyElement
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

PROJECT = Path(__file__).resolve().parents[2]
PARENT = PROJECT / "MyResults/M1/station/station.usda"
M1 = PARENT.parent.parent
ROOT = "/World/Workstation"
ROOM = "/World/SDGSRoom"


class PhotoSampler:
    """Sample original phone pixels on a metric plane with the fitted radial distortion."""

    def __init__(self, source, capture):
        self.source = source
        self.photos = {
            p["image"]: p for p in json.loads((capture / "photos.json").read_text())
        }
        self.cameras = json.loads((M1 / "evidence/cameras.json").read_text())
        reconstruction = pycolmap.Reconstruction(capture / "sparse/0")
        self.radial = float(next(iter(reconstruction.cameras.values())).params[3])

    def sample(self, view, xy):
        record = self.cameras[view]
        if record["held_out_rgb"]:
            raise ValueError(f"Evaluation view cannot supply a texture: {view}")
        photo = self.photos[view]
        src = cv2.imread(str(self.source / photo["source"]))
        if photo["rotated_clockwise"]:
            src = cv2.rotate(src, cv2.ROTATE_90_CLOCKWISE)
        xy = xy * (1.0 + self.radial * np.sum(xy**2, axis=2, keepdims=True))
        intrinsic = np.array(record["K"])
        uv = (xy @ intrinsic[:2, :2].T + intrinsic[:2, 2]) * [
            src.shape[1] / 800,
            src.shape[0] / 600,
        ]
        if (uv.min(axis=(0, 1)) < 0).any() or (
            uv.max(axis=(0, 1)) >= [src.shape[1] - 1, src.shape[0] - 1]
        ).any():
            raise ValueError(f"Texture extends outside {view}")
        return cv2.remap(src, uv.astype(np.float32), None, cv2.INTER_LINEAR)

    def patch(self, view, origin, horizontal, down, size):
        x = (np.arange(size[0]) + 0.5) / size[0]
        y = (np.arange(size[1]) + 0.5) / size[1]
        world = (
            np.asarray(origin) + x[None, :, None] * horizontal + y[:, None, None] * down
        )
        matrix = np.array(self.cameras[view]["world_to_camera"])
        xyz = world @ matrix[:3, :3].T + matrix[:3, 3]
        return self.sample(view, xyz[:, :, :2] / xyz[:, :, 2:])

    def textures(self, folder):
        # Unobstructed material patches, specified in the station frame (metres).
        patches = {
            "bench": (
                "sdgs_223.jpg",
                [0.39, -0.47, 0.76],
                [0.38, 0, 0],
                [0, 0.19, 0],
                (720, 360),
            ),
            "laminate": (
                "sdgs_235.jpg",
                [0.68, 0.12, 0.85],
                [0.085, 0, 0],
                [0, 0.084, 0],
                (288, 180),
            ),
            "door": (
                "sdgs_233.jpg",
                [1.37, 0.06, 1.32],
                [0, -0.36, 0],
                [0, 0, -0.40],
                (600, 700),
            ),
            "floor": (
                "sdgs_230.jpg",
                [0.90, -2.70, 0],
                [0.18, 0, 0],
                [0, 0.18, 0],
                (256, 256),
            ),
        }
        for name, (view, origin, u, v, size) in patches.items():
            tile = self.patch(view, origin, np.array(u), np.array(v), size)
            if name == "bench":
                # Reduce the orange cast when the photographed wood receives the station light again.
                grey = cv2.cvtColor(
                    cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
                )
                tile = cv2.addWeighted(tile, 0.56, grey, 0.44, 0)
            # Mirroring gives continuous color and grain at texture wrap boundaries.
            tile = np.concatenate((tile, tile[:, ::-1]), axis=1)
            tile = np.concatenate((tile, tile[::-1]), axis=0)
            if not cv2.imwrite(str(folder / (name + ".png")), tile):
                raise OSError(folder)
        view = "sdgs_223.jpg"
        corners = np.float32([[282, 56], [352, 60], [348, 126], [276, 121]])
        grid = np.stack(np.meshgrid(np.arange(360), np.arange(360)), axis=-1).astype(
            "float32"
        )
        warp = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [359, 0], [359, 359], [0, 359]]), corners
        )
        uv = cv2.perspectiveTransform(grid, warp)
        intrinsic = np.array(self.cameras[view]["K"])
        xy = (uv - intrinsic[:2, 2]) @ np.linalg.inv(intrinsic[:2, :2]).T
        if not cv2.imwrite(str(folder / "lid.png"), self.sample(view, xy)):
            raise OSError(folder)
        return {
            "metric_patches": patches,
            "lid": {"view": view, "corners_in_registered_image": corners.tolist()},
        }


def finish(stage, name, color, roughness, texture=None, metallic=0.0):
    path = "/World/Materials/SDGS_" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    diffuse = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    diffuse.Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    if texture:
        st = UsdShade.Shader.Define(stage, path + "/UV")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Photo")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath("textures/" + texture + ".png")
        )
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        for axis in ("S", "T"):
            tex.CreateInput("wrap" + axis, Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            st.ConnectableAPI(), "result"
        )
        tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*color, 1))
        diffuse.ConnectToSource(tex.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def bind(prim, material):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        material, UsdShade.Tokens.strongerThanDescendants
    )


def cube(stage, name, center, size, mat):
    c = UsdGeom.Cube.Define(stage, ROOM + "/" + name)
    c.CreateSizeAttr(1)
    c.AddTranslateOp().Set(Gf.Vec3d(*center))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    bind(c.GetPrim(), mat)
    return c


def world_points(mesh):
    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim())).T
    return np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3].T + matrix[:3, 3]


def set_uv(mesh, uv):
    primvar = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex
    )
    primvar.Set([Gf.Vec2f(*p) for p in uv])
    primvar.BlockIndices()


def uv_on_mesh(stage, path, mat, axes, period):
    mesh = UsdGeom.Mesh.Get(stage, path)
    set_uv(mesh, world_points(mesh)[:, axes] / np.array(period))
    bind(mesh.GetPrim(), mat)


def quad(stage, name, points, mat, axes, period):
    mesh = UsdGeom.Mesh.Define(stage, ROOM + "/" + name)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    uv_on_mesh(stage, str(mesh.GetPath()), mat, axes, period)


def arm_paint(stage):
    for arm in ("Robot", "RobotOpposite"):
        for link in ("base_link", *(f"link{i}" for i in range(1, 7))):
            visual = stage.GetPrimAtPath(f"{ROOT}/{arm}/{link}/visuals")
            visual.SetInstanceable(False)
            for prim in Usd.PrimRange(visual):
                if not prim.IsA(UsdShade.Shader):
                    continue
                shader = UsdShade.Shader(prim)
                rgb = shader.GetInput("diffuseColor")
                color = np.array(rgb.Get())
                if color.max() < 0.50 and np.ptp(color) < 0.012:
                    value = float(0.016 + 0.42 * color.mean() ** 1.8)
                    rgb.Set(Gf.Vec3f(value * 0.98, value, value * 1.03))
                    shader.GetInput("roughness").Set(0.43)
                    shader.GetInput("metallic").Set(0.12)


def printed_lid(stage):
    mesh = UsdGeom.Mesh.Get(stage, ROOT + "/SpareBoxLid/CAD/Surface")
    points = world_points(mesh)
    x, y, z = points.T
    set_uv(
        mesh, np.column_stack(((y.max() - y) / np.ptp(y), (x - x.min()) / np.ptp(x)))
    )
    tri = points[np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
    top = np.flatnonzero(tri[:, :, 2].min(axis=1) > z.max() - 0.0002)
    if not len(top):
        raise ValueError("No printed top faces in the lid mesh")
    mat = finish(stage, "LidPrint", (0.80, 0.88, 0.80), 0.5, "lid")
    subset = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).CreateMaterialBindSubset(
        "LidPrint", top.tolist()
    )
    bind(subset.GetPrim(), mat)


def hardware_field(output):
    data = PlyData.read(M1 / "sdgs.ply")["vertex"].data
    xyz = np.stack([data[k] for k in "xyz"], axis=1)
    # Two independent training views see the lever and the key cylinder. Restrict their
    # 3D support as well, so distant room splats projecting through these boxes cannot survive.
    keep = np.all((xyz > [1.24, -0.72, 0.99]) & (xyz < [1.40, -0.44, 1.17]), axis=1)
    cameras = json.loads((M1 / "evidence/cameras.json").read_text())
    for view, rectangle in [
        ("sdgs_231.jpg", (601, 77, 656, 125)),
        ("sdgs_233.jpg", (548, 72, 605, 122)),
    ]:
        c = cameras[view]
        m = np.array(c["world_to_camera"])
        pts = (xyz @ m[:3, :3].T + m[:3, 3]) @ np.array(c["K"]).T
        uv = pts[:, :2] / pts[:, 2:]
        x, y, X, Y = rectangle
        keep &= (uv[:, 0] > x) & (uv[:, 0] < X) & (uv[:, 1] > y) & (uv[:, 1] < Y)
    scale = np.stack([data["scale_" + str(i)] for i in range(3)], axis=1)
    keep &= np.exp(scale).max(axis=1) < 0.035
    if not keep.any():
        raise ValueError("No observed door hardware survived the multiview crop")
    PlyData([PlyElement.describe(data[keep].copy(), "vertex")], text=False).write(
        output / "door_hardware.ply"
    )
    return int(keep.sum())


def build(output, source, capture):
    output.mkdir(parents=True, exist_ok=False)
    (output / "textures").mkdir()
    patches = PhotoSampler(source, capture).textures(output / "textures")
    count = hardware_field(output)
    recon = PROJECT / "real2sim"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(recon / "third_party/3dgrut"),
            str(recon / ".tools/m1-nurec-export"),
            env.get("PYTHONPATH", ""),
        ]
    )
    subprocess.run(
        [
            str(recon / "envs/recon/bin/python"),
            "-m",
            "threedgrut.export.scripts.transcode",
            str(output / "door_hardware.ply"),
            "-o",
            str(output / "door_hardware.usdz"),
            "-f",
            "nurec",
            "--max-sh-degree",
            "1",
        ],
        check=True,
        env=env,
    )
    stage = Usd.Stage.CreateNew(str(output / "station.usda"))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(PARENT, output)]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    field = stage.GetPrimAtPath("/World/SDGS")
    stage.GetDefaultPrim().CreateAttribute(
        "station:wristRenderScale", Sdf.ValueTypeNames.Int
    ).Set(2)
    # A transcode of the exact same PLY supplies native NuRec viewers.
    field.GetReferences().SetReferences([Sdf.Reference("door_hardware.usdz")])
    field.GetAttribute("station:gaussianSource").Set(Sdf.AssetPath("door_hardware.ply"))
    UsdGeom.Xform.Define(stage, ROOM)
    for path in (
        "/World/Floor",
        "/World/Room",
        ROOT + "/Table",
        ROOT + "/WhiteTransferTable",
    ):
        UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeVisible()
    for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Lighting/SideLamp")):
        if p.IsA(UsdGeom.Gprim):
            UsdGeom.Imageable(p).MakeVisible()
    # The diffuser wraps over the edge visible from above in SDGS 223 and 228.
    rim = UsdGeom.Cube.Define(stage, "/World/Lighting/SideLamp/Head/DiffuserEdge")
    rim.CreateSizeAttr(1)
    rim.AddTranslateOp().Set(Gf.Vec3d(0, 0.022, -0.005))
    rim.AddScaleOp().Set(Gf.Vec3f(0.407, 0.0015, 0.007))
    bind(rim.GetPrim(), UsdShade.Material.Get(stage, "/World/Materials/LampDiffuser"))
    wood = finish(stage, "Bench", (1, 1, 1), 0.44, "bench")
    white = finish(stage, "WhiteLaminate", (0.90, 0.90, 0.90), 0.56, "laminate")
    uv_on_mesh(stage, ROOT + "/Table/Worktop", wood, [0, 1], [0.76, -0.38])
    uv_on_mesh(stage, ROOT + "/WhiteTransferTable/Top", white, [0, 1], [0.17, -0.168])
    arm_paint(stage)
    printed_lid(stage)
    board = UsdShade.Shader.Get(stage, "/World/Materials/Board/Preview")
    board.GetInput("diffuseColor").Set(Gf.Vec3f(0.060, 0.067, 0.080))
    board.GetInput("roughness").Set(0.53)
    wall = finish(stage, "SideWall", (0.91, 0.90, 0.87), 0.9)
    rear = finish(stage, "RearWall", (0.49, 0.52, 0.53), 0.9)
    floor = finish(stage, "GreyFloor", (0.36, 0.39, 0.42), 0.82, "floor")
    trim = finish(stage, "Skirting", (0.073, 0.070, 0.064), 0.62)
    bind(stage.GetPrimAtPath("/World/Room/RearWall"), rear)
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Floor")).MakeInvisible()
    quad(
        stage,
        "FloorFinish",
        [(-3.65, -3.95, 0), (4.35, -3.95, 0), (4.35, 4.05, 0), (-3.65, 4.05, 0)],
        floor,
        [0, 1],
        [0.36, -0.36],
    )
    # Doorway edges triangulated from the registered training views; unseen sections
    # continue as planar wall and floor finishes, without photographed furnishings.
    x = 1.12
    left = 0.224
    right = -0.726
    top = 2.04
    for name, lo, hi in [("DoorWallLeft", left, 4.0), ("DoorWallRight", -4.0, right)]:
        cube(stage, name, (x + 0.035, (lo + hi) / 2, 1.5), (0.07, hi - lo, 3), wall)
        cube(
            stage,
            name + "Base",
            (x - 0.006, (lo + hi) / 2, 0.043),
            (0.012, hi - lo, 0.086),
            trim,
        )
    cube(
        stage,
        "Lintel",
        (x + 0.035, (left + right) / 2, (3 + top) / 2),
        (0.07, left - right, 3 - top),
        wall,
    )
    cube(stage, "RearSkirting", (0.30, 0.774, 0.021), (4, 0.012, 0.042), rear)
    frame = finish(stage, "DoorFrame", (0.155, 0.103, 0.061), 0.66)
    for i, y in enumerate((right, left)):
        cube(stage, "Jamb" + str(i), (1.242, y, top / 2), (0.246, 0.034, top), frame)
    cube(
        stage,
        "JambHead",
        (1.242, (left + right) / 2, top),
        (0.246, left - right, 0.036),
        frame,
    )
    door = finish(stage, "OakDoor", (1, 1, 1), 0.64, "door")
    quad(
        stage,
        "DoorLeaf",
        [(1.37, right, 0), (1.37, right, top), (1.37, left, top), (1.37, left, 0)],
        door,
        [1, 2],
        [-0.72, 0.80],
    )
    stage.GetRootLayer().Save()
    (output / "appearance.json").write_text(
        json.dumps(
            {
                "parent": os.path.relpath(PARENT, output),
                "retained_gaussians": count,
                "texture_samples": patches,
                "held_out": ["sdgs_229.jpg", "sdgs_238.jpg"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--photos", type=Path, default=PROJECT / "SDGS场景图片")
    parser.add_argument(
        "--capture", type=Path, default=PROJECT / "real2sim/sessions/m1_sdgs/capture"
    )
    args = parser.parse_args()
    build(args.output, args.photos, args.capture)
