"""Compose the sorting station in OpenUSD and export native MuJoCo XML and meshes."""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
W = "/World/Workstation/"
SCENES = {
    "v1": "real2sim/sessions/automatic_sorting_station/dual_piper_revision_04",
    "v2": "real2sim/configs/automatic_sorting_station/versions/v2/eight_lobe_socket/open",
}


def fmt(value):
    return " ".join(f"{x:.12g}" for x in np.ravel(value))


def add(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: v if isinstance(v, str) else fmt(v) for k, v in attrs.items()})


def placement(matrix):
    return dict(pos=matrix[:3, 3], quat=Rotation.from_matrix(matrix[:3, :3]).as_quat()[[3, 0, 1, 2]])


def attr(prim, key):
    return prim.GetAttribute(key).Get()


def descend(root):
    return Usd.PrimRange(root, Usd.TraverseInstanceProxies())


def joint_frame(joint, index):
    pose = Gf.Matrix4d().SetRotate(attr(joint, f"physics:localRot{index}"))
    pose.SetTranslateOnly(Gf.Vec3d(attr(joint, f"physics:localPos{index}")))
    return np.array(pose).T


def triangles(mesh):
    # Fan triangulation for the CAD triangles and convex quads in the workstation.
    sizes = np.array(attr(mesh, "faceVertexCounts"), dtype=int)
    indices = np.array(attr(mesh, "faceVertexIndices"))
    starts = np.cumsum(sizes) - sizes
    first = np.repeat(starts, sizes - 2)
    next_index = np.arange(len(first)) + 2 * np.repeat(np.arange(len(sizes)), sizes - 2) + 1
    return indices[np.column_stack([first, next_index, next_index + 1])]


def surface(prim):
    material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not material:
        # Robot links have multiple face materials. Use the largest subset for a flat finish.
        subsets = [p for p in prim.GetChildren() if p.IsA(UsdGeom.Subset)]
        if subsets:
            return surface(max(subsets, key=lambda p: len(attr(p, "indices"))))
        return [0.36, 0.38, 0.4, 1.0], .44
    shader = material.ComputeSurfaceSource()[0]
    rgb = shader.GetInput("diffuseColor").Get() if shader else None
    color = np.array(rgb if rgb is not None else [.4, .4, .4])
    mu = attr(material.GetPrim(), "physics:staticFriction")
    return [*np.clip(color, 0, 1) ** (1 / 1.8), 1], mu if mu is not None else .44


class Exporter:
    def __init__(self, version):
        self.version = version
        self.directory = HERE / "models" / version
        (self.directory / "meshes").mkdir(parents=True, exist_ok=True)
        source = REPO / SCENES[version] / "automatic_sorting_station.usda"
        self.stage = Usd.Stage.Open(str(source))
        self.prim = self.stage.GetPrimAtPath
        if (UsdGeom.GetStageMetersPerUnit(self.stage), UsdGeom.GetStageUpAxis(self.stage)) != (1, "Z"):
            raise ValueError("Expected the metric Z-up workstation.")
        # Match simulation/scene.py's session-only lid and wrist corrections.
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        for rack in ("Rack_A", "Rack_B"):
            hinge = self.prim(W + rack + "/Lid").GetAttribute("xformOp:rotateY")
            hinge.Set(min(hinge.Get(), -125.))
        offset = self.prim(W + "Robot").GetCustomDataByKey("wristMountAxialOffsetM") or 0.
        mount = UsdGeom.Xformable(self.prim(W + "Robot/flange_link/SDKFlange/WristCamera"))
        matrix = np.array(mount.GetLocalTransformation())
        matrix[3, 2] += .006 - offset
        mount.GetOrderedXformOps()[0].Set(Gf.Matrix4d(*matrix.ravel().tolist()))
        self.cache = UsdGeom.XformCache()
        self.xml = ET.Element("mujoco", model="Piper-X sorting station " + version)
        add(self.xml, "compiler", angle="radian", meshdir="meshes", autolimits="true")
        add(self.xml, "option", timestep=.001, integrator="implicitfast", cone="elliptic",
            impratio=100, solver="Newton", tolerance=1e-9)
        add(self.xml, "statistic", center=[.22, 0, .96], extent=1.45)
        visual = add(self.xml, "visual")
        add(visual, "global", offwidth=1600, offheight=1200, azimuth=140, elevation=-24)
        add(visual, "map", znear=.002, zfar=12)
        add(visual, "headlight", ambient=[.38]*3, diffuse=[.42]*3, specular=[.12]*3)
        default = add(self.xml, "default")
        add(default, "geom", solref=[.003, 1], solimp=[.95, .99, .0001])
        add(default, "site", size=.001, rgba=[0]*4)
        self.asset = add(self.xml, "asset")
        add(self.asset, "texture", type="skybox", builtin="gradient", width=256, height=1536,
            rgb1=[.38, .46, .55], rgb2=[.8, .84, .87])
        self.world = add(self.xml, "worldbody")
        add(self.world, "light", pos=[-.45, -.4, 2.2], dir=[.4, .3, -1],
            diffuse=[.48]*3, specular=[.12]*3, directional="true")
        self.contact = add(self.xml, "contact")
        self.equal = add(self.xml, "equality")
        self.tendon = add(self.xml, "tendon")
        self.actuator = add(self.xml, "actuator")
        self.meshes = {}
        self.controls = []
        self.info = {"source": str(source.relative_to(REPO)), "version": version}

    def tf(self, prim):
        return np.array(self.cache.GetLocalToWorldTransform(prim)).T

    def mesh(self, points, faces):
        vertices, remap = np.unique(points.astype("<f4"), axis=0, return_inverse=True)
        faces = remap.ravel()[faces].astype("<i4")
        payload = (np.array([len(vertices), 0, 0, len(faces)], dtype="<i4").tobytes()
                   + vertices.tobytes() + faces.tobytes())
        name = "part_" + hashlib.sha256(payload).hexdigest()[:16]
        if name not in self.meshes:
            (self.directory / "meshes" / (name + ".msh")).write_bytes(payload)
            self.meshes[name] = add(self.asset, "mesh", name=name, file=name + ".msh", inertia="shell")
        return name

    def camera(self, parent, prim, local, name):
        fovy = np.rad2deg(2 * np.arctan2(.5 * attr(prim, "verticalAperture"), attr(prim, "focalLength")))
        add(parent, "camera", name=name, fovy=fovy, **placement(local))

    def geometry(self, parent, prim, local, name, collision, hidden=False):
        rgba, mu = surface(prim)
        kwargs = dict(name=name, rgba=rgba, friction=[mu, .0001, .00001])
        if not collision:
            kwargs.update(contype=0, conaffinity=0, group=2, mass=0)
        if hidden:
            kwargs.update(rgba=[0]*4, group=3)
        scale = np.linalg.norm(local[:3, :3], axis=0)
        local[:3, :3] /= scale
        if np.linalg.det(local[:3, :3]) < 0:
            local[:3, 0] *= -1
            scale[0] *= -1
        if prim.IsA(UsdGeom.Cube):
            kwargs.update(type="box", size=np.abs(scale) * attr(prim, "size") / 2)
        elif prim.IsA(UsdGeom.Cylinder):
            axis = attr(prim, "axis")
            if axis != "Z":
                local[:3, :3] = local[:3, :3] @ Rotation.from_euler(
                    "y" if axis == "X" else "x", np.pi / 2).as_matrix()
            height_axis = "XYZ".index(axis)
            radial = np.delete(scale, height_axis)
            np.testing.assert_allclose(radial[0], radial[1], rtol=1e-5)
            kwargs.update(type="cylinder", size=[attr(prim, "radius") * radial[0],
                                                 attr(prim, "height") * scale[height_axis] / 2])
        elif prim.IsA(UsdGeom.Mesh):
            vertices = np.array(attr(prim, "points")) * scale
            faces = triangles(prim)
            if scale[0] < 0:
                faces = faces[:, ::-1]
            kwargs.update(type="mesh", mesh=self.mesh(vertices, faces))
        else:
            raise ValueError(f"Unsupported shape {prim.GetPath()}")
        return add(parent, "geom", **kwargs, **placement(local))

    def rack_contacts(self, rack):
        # A convex shell hull would close every cell. Keep the CAD visual and
        # reconstruct its four walls in rack coordinates from the outer extents.
        name = rack.GetName()
        frame = self.tf(rack)
        shell = rack.GetChild("Shell").GetChild("Surface")
        rel = np.linalg.inv(frame) @ self.tf(shell)
        points = np.array(attr(shell, "points")) @ rel[:3, :3].T + rel[:3, 3]
        low, high = points.min(0), points.max(0)
        pitch = attr(rack, "tubeRack:pitchM")
        clear = attr(rack, "tubeRack:clearWidthM")
        side = 9 * pitch + clear
        self.info["clear_width_m"] = clear

        def wall(axis, a, b, bottom, top, mu):
            center = np.array([side/2, side/2, (bottom+top)/2])
            center[axis] = (a+b)/2
            size = np.array([side, side, top-bottom])
            size[axis] = b-a
            transform = frame.copy()
            transform[:3, 3] += frame[:3, :3] @ center
            add(self.world, "geom", type="box", size=size/2, rgba=[0]*4, group=3,
                friction=[mu, .0001, .00001], **placement(transform))

        for axis in (0, 1):
            for a, b in ((low[axis], 0.), (side, high[axis])):
                wall(axis, a, b, low[2], high[2], surface(shell)[1])
            if self.version == "v2":
                grid = rack.GetChild("Dividers").GetChild("CADGrid").GetChild("Surface")
                top = (np.linalg.inv(frame) @ self.tf(grid))[2, 3]
                for j in range(1, 10):
                    wall(axis, j*pitch - (pitch-clear), j*pitch, top + attr(grid, "extent")[0][2],
                         top, surface(grid)[1])
        for slot in rack.GetChild("Slots").GetChildren():
            add(self.world, "site", name=name + "_" + slot.GetName(), **placement(self.tf(slot)))

    def station(self):
        roots = [p for p in self.prim(W[:-1]).GetChildren()
                 if p.GetName() not in {"Robot", "RobotOpposite"}]
        roots += [self.prim("/World/" + k) for k in ("Floor", "Room", "Cameras")]
        if self.version == "v2":
            roots.append(self.prim("/World/Lighting/SideLamp"))
        for root in roots:
            if root.GetName() in ("Rack_A", "Rack_B"):
                self.rack_contacts(root)
            for p in descend(root):
                path = str(p.GetPath())
                name = path.removeprefix(W).removeprefix("/World/").replace("/", "_")
                if p.IsA(UsdGeom.Camera):
                    self.camera(self.world, p, self.tf(p), p.GetName())
                if not p.IsA(UsdGeom.Gprim) or p.IsA(UsdGeom.BasisCurves):
                    continue
                collision = p.HasAPI(UsdPhysics.CollisionAPI)
                if path.endswith(("/Shell/Surface", "/CADGrid/Surface")):
                    collision = False
                if self.version == "v2" and path.endswith("/Dock/Surface"):
                    # The raised dock has a hollow center. Use the base footprint
                    # only up to the seat, leaving all slots accessible.
                    collision = False
                    extent = np.array(attr(p, "extent"))
                    ceiling = self.tf(self.prim(W + name[:6] + "/Shell/Surface"))[2, 3] - .05
                    center = self.tf(p) @ np.r_[extent.mean(0), 1]
                    base = self.tf(p)[2, 3] + extent[0, 1]
                    add(self.world, "geom", type="box", size=[.095, .115, (ceiling-base)/2],
                        pos=[*center[:2], (ceiling+base)/2], rgba=[0]*4, group=3)
                self.geometry(self.world, p, self.tf(p), name, collision)
        add(self.world, "camera", name="Transfer", pos=[.05, -.27, 1.03],
            quat=[.81303501, .47534485, -.16968070, -.29022372], fovy=56)

    def vials(self):
        tubes = self.prim("/World/Tubes").GetChildren()
        if len(tubes) != 115:
            raise ValueError(f"Expected 115 vials, found {len(tubes)}. Check Git LFS and USD references.")
        for tube in tubes:
            name = tube.GetName()
            body = add(self.world, "body", name=name, **placement(self.tf(tube)))
            add(body, "freejoint", name=name + "_free")
            shapes = [p for p in descend(tube) if p.HasAPI(UsdPhysics.CollisionAPI)]
            # The source specifies total mass only. Assume uniform density
            # over the collision parts and use their bounding cylinders.
            parts = []
            for p in shapes:
                local = np.linalg.inv(self.tf(tube)) @ self.tf(p)
                lo, hi = np.array(attr(p, "extent"))
                volume = np.pi * hi[0]**2 * (hi[2]-lo[2])
                geom = self.geometry(body, p, local, name + "_" + p.GetName(), True)
                parts.append((geom, float(volume)))
            total = sum(volume for _, volume in parts)
            for geom, volume in parts:
                geom.set("mass", fmt(attr(tube, "physics:mass") * volume / total))
        self.info["vial_height_m"] = float(attr(tubes[0].GetChild("Cap"), "extent")[1][2])
        self.info["vials"] = [p.GetName() for p in tubes]

    def robot(self, arm):
        root = self.prim(W + arm)
        prefix = arm + "_"
        base = root.GetChild("base_link")
        bodies = {"base_link": add(self.world, "body", name=prefix + "base_link", **placement(self.tf(base)))}
        for j in root.GetChild("joints").GetChildren():
            if j.GetName() == "gripper":
                # Omit the massless, geometry-free mimic driver. The physical
                # finger slides use one width actuator and a symmetry constraint.
                continue
            parent, child = [j.GetRelationship("physics:body" + str(i)).GetTargets()[0].name
                             for i in (0, 1)]
            first, second = joint_frame(j, 0), joint_frame(j, 1)
            ref = np.eye(4)
            if not j.IsA(UsdPhysics.FixedJoint):
                axis = np.eye(3)["XYZ".index(attr(j, "physics:axis"))]
                limits = np.array([attr(j, "physics:" + key) for key in ("lowerLimit", "upperLimit")])
                if j.IsA(UsdPhysics.RevoluteJoint):
                    value = np.deg2rad(attr(j, "state:angular:physics:position"))
                    limits = np.deg2rad(limits)
                    ref[:3, :3] = Rotation.from_rotvec(value * axis).as_matrix()
                    kind = "hinge"
                else:
                    value = attr(j, "state:linear:physics:position")
                    ref[:3, 3] = axis * value
                    kind = "slide"
            link = root.GetChild(child)
            body = add(bodies[parent], "body", name=prefix + child,
                       gravcomp=int(attr(link, "physxRigidBody:disableGravity")),
                       **placement(first @ ref @ np.linalg.inv(second)))
            bodies[child] = body
            q = attr(link, "physics:principalAxes")
            add(body, "inertial", mass=attr(link, "physics:mass"), pos=attr(link, "physics:centerOfMass"),
                quat=[q.GetReal(), *q.GetImaginary()], diaginertia=attr(link, "physics:diagonalInertia"))
            if j.IsA(UsdPhysics.FixedJoint):
                continue
            name = prefix + j.GetName()
            add(body, "joint", name=name, type=kind, axis=second[:3, :3] @ axis,
                pos=second[:3, 3], ref=value, range=limits)
            if kind == "hinge":
                limit = attr(j, "drive:angular:physics:maxForce")
                add(self.actuator, "position", name=name, joint=name, ctrlrange=limits,
                    kp=attr(j, "drive:angular:physics:stiffness"), kv=attr(j, "drive:angular:physics:damping"),
                    forcerange=[-limit, limit])
                self.controls.append(value)
        jaw1, jaw2 = [prefix + "gripper_joint" + n for n in "12"]
        add(self.equal, "joint", joint1=jaw1, joint2=jaw2, polycoef=[0, -1, 0, 0, 0], solref=[.003, 1])
        width = add(self.tendon, "fixed", name=prefix + "width")
        add(width, "joint", joint=jaw1, coef=1)
        add(width, "joint", joint=jaw2, coef=-1)
        driver = root.GetChild("joints").GetChild("gripper")
        limit = attr(driver, "drive:linear:physics:maxForce")
        add(self.actuator, "position", name=prefix + "width", tendon=prefix + "width",
            kp=attr(driver, "drive:linear:physics:stiffness"), kv=attr(driver, "drive:linear:physics:damping"),
            forcerange=[-limit, limit], ctrlrange=[0, attr(driver, "physics:upperLimit")])
        self.controls.append(attr(driver, "state:linear:physics:position"))
        # Match motion.py: adjacent links share their joint housing, and
        # link 5 is adjacent to the wrist assembly including both slides.
        add(self.contact, "exclude", body1=prefix + "base_link", body2=prefix + "link1")
        for n in "12":
            add(self.contact, "exclude", body1=prefix + "link5", body2=prefix + "gripper_link" + n)

        flange = root.GetChild("flange_link").GetChild("SDKFlange")
        local = np.linalg.inv(self.tf(flange.GetParent())) @ self.tf(flange)
        add(bodies["flange_link"], "site", name=prefix + "flange", **placement(local))
        if arm == "Robot":
            tips = []
            for n in "12":
                mesh = root.GetChild("gripper_link" + n).GetChild("FingerCAD").GetChild("Surface")
                rel = np.linalg.inv(self.tf(flange)) @ self.tf(mesh)
                pts = np.array(attr(mesh, "points")) @ rel[:3, :3].T + rel[:3, 3]
                tips.append(pts[pts[:, 2] >= pts[:, 2].max() - .003])
            inside = [tips[0][:, 0].min(), tips[1][:, 0].max()]
            pts = np.concatenate(tips)
            pinch = np.array([np.mean(inside), (pts[:, 1].min()+pts[:, 1].max())/2, pts[:, 2].max()-.0005])
            local[:3, 3] += local[:3, :3] @ pinch
            add(bodies["flange_link"], "site", name="pinch", **placement(local))
            self.info["pinch_in_flange_m"] = pinch.tolist()
            self.info["closed_gap_m"] = float(inside[0] - inside[1] - self.controls[-1])
        for key, body in bodies.items():
            link = root.GetChild(key)
            inverse = np.linalg.inv(self.tf(link))
            for p in descend(link):
                if p.IsA(UsdGeom.Camera):
                    self.camera(body, p, inverse @ self.tf(p), prefix + p.GetName())
                if not p.IsA(UsdGeom.Gprim):
                    continue
                path = str(p.GetPath())
                name = path.removeprefix(W).replace("/", "_")
                guide = "/collisions/" in path
                hidden = guide or UsdGeom.Imageable(p).ComputeVisibility() == "invisible"
                self.geometry(body, p, inverse @ self.tf(p), name,
                              guide or p.HasAPI(UsdPhysics.CollisionAPI), hidden)

    def write(self):
        self.station()
        for name in ("Robot", "RobotOpposite"):
            self.robot(name)
        self.vials()
        add(add(self.xml, "keyframe"), "key", name="home", ctrl=self.controls)
        ET.indent(self.xml)
        ET.ElementTree(self.xml).write(self.directory / "station.xml", encoding="utf-8")
        (self.directory / "station.json").write_text(json.dumps(self.info, indent=2) + "\n")
        print(self.directory, len(self.meshes), "unique meshes,", len(self.info["vials"]), "vials")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=SCENES, default="v1")
    Exporter(parser.parse_args().version).write()
