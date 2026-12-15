"""Compose M2 in OpenUSD and generate a fresh native MJCF derivative."""

import argparse
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

from convert import Exporter, REPO, W, add, attr, descend, fmt, placement
from m2_jaw import PaddedJaw
from m2_layout import (CURRENT_SCENE, RESTING_GAP_M, SLOTS, positions,
                       support_depths, vision_geometry)
from .assets import Assets, clipped, finger_hulls, triangles

ARMS = ("Robot", "RobotOpposite")
TEXTURES = {"Table_Worktop": "bench", "WhiteTransferTable_Top": "laminate",
            "SDGSRoom_FloorFinish": "floor", "SDGSRoom_DoorLeaf": "door",
            "SpareBoxLid_CAD_Surface": "lid"}


def points_in(frame, mesh):
    return np.array(attr(mesh, "points")) @ frame[:3, :3].T + frame[:3, 3]


def dimensions(p):
    return [attr(p, "physics:" + k) for k in ("lowerLimit", "upperLimit")]


class Registered(Exporter):
    def __init__(self, folder, scene):
        self.directory = folder
        self.stage = Usd.Stage.Open(str(scene))
        self.prim = self.stage.GetPrimAtPath
        self.cache = UsdGeom.XformCache()
        self.controls = []
        self.xml = ET.Element("mujoco", model="M1 registered station with M2 full stock")
        add(self.xml, "compiler", angle="radian", autolimits="true")
        hz = attr(self.prim("/World/Physics"), "physxScene:timeStepsPerSecond")
        # The outer M2 override omits stage metadata. USD does not inherit
        # these two fields. Check the declarations on the contributing layers.
        metadata = [layer.pseudoRoot for layer in self.stage.GetLayerStack()]
        units = {p.GetInfo("metersPerUnit") for p in metadata if p.HasInfo("metersPerUnit")}
        axes = {p.GetInfo("upAxis") for p in metadata if p.HasInfo("upAxis")}
        if hz != 3840 or units != {1.0} or axes != {"Z"}:
            raise ValueError("Expected the metric 3840 Hz M1 station")
        add(self.xml, "option", timestep=1 / hz, integrator="implicitfast",
            cone="elliptic", impratio=100, solver="Newton", iterations=32,
            tolerance=1e-10, jacobian="sparse", ccd_tolerance=1e-9)
        add(self.xml, "statistic", center=[.22, 0, .96], extent=1.45)
        visual = add(self.xml, "visual")
        add(visual, "global", offwidth=1280, offheight=960)
        add(visual, "map", znear=.01, zfar=8)
        add(visual, "headlight", ambient=[.48]*3, diffuse=[.38]*3, specular=[.05]*3)
        default = add(self.xml, "default")
        add(default, "geom", solref=[2/hz, 1], solimp=[.95, .99, .0001])
        add(default, "site", size=.001, rgba=[0]*4)
        add(default, "joint", solreflimit=[2/hz, 1])
        self.assets = Assets(self.xml, folder, REPO / "MyResults/M1_visual/textures")
        self.world = add(self.xml, "worldbody")
        add(self.world, "light", pos=[.122, .115, 1.418], dir=[0, -.4, -1],
            diffuse=[.4]*3, specular=[.12]*3, castshadow="false")
        self.contact = add(self.xml, "contact")
        self.equal = add(self.xml, "equality")
        self.tendon = add(self.xml, "tendon")
        self.actuator = add(self.xml, "actuator")
        self.cells = positions(self.stage)
        self.jaw = PaddedJaw.read(self.prim(W + "Robot/joints/gripper"))
        self.info = dict(source=str(scene.relative_to(REPO)), hz=hz, jaw=self.jaw.report(),
                         geometry=vision_geometry(self.stage), depths=support_depths(self.stage),
                         slots={r+s: p.tolist() for (r, _, _, s), p in zip(SLOTS, self.cells)},
                         drives={}, materials={}, flanges={})
        self.tube = self.prim("/World/Tubes/Rack_A_R01_C01")

    def mesh(self, points, faces):
        return self.assets.mesh(points, faces)["mesh"]

    def contact_args(self, p):
        mat = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
        extra = {}
        if mat:
            m = mat.GetPrim()
            mu = attr(m, "physics:dynamicFriction")
            if mu is not None:
                k, b = [attr(m, "physxMaterial:compliantContact" + x)
                        for x in ("Stiffness", "Damping")]
                self.info["materials"][m.GetName()] = dict(static=attr(m, "physics:staticFriction"),
                                                           dynamic=mu, stiffness=k, damping=b)
                extra["friction"] = fmt([mu, .0001, .00001])
                if k:
                    # MuJoCo's constant-impedance direct format has static
                    # deflection a*(1-d)/K. Match the single-point compliance
                    # for the reference vial. Multi-point loads remain approximate.
                    d = .95
                    scale = (1 - d) / attr(self.tube, "physics:mass")
                    extra.update(solref=fmt([-k * scale, -b * scale]),
                                 solimp=fmt([d, d, .0001]), priority="1")
        extra["margin"] = fmt(attr(p, "physxCollision:restOffset") or 0)
        return extra

    def geometry(self, parent, prim, local, name, collision, hidden=False):
        if prim.IsA(UsdGeom.Mesh) and name in TEXTURES:
            args = self.assets.visual_mesh(prim, np.array(attr(prim, "points")), TEXTURES[name])
            return add(parent, "geom", name=name, **args, **placement(local),
                       **({} if collision else dict(contype=0, conaffinity=0)))
        if name.endswith("_FingerCAD_Surface") or name.endswith("_InnerPad_Continuous"):
            # Split concave fingers and the two disconnected pad strips in SDK coordinates.
            flange = self.tf(self.prim(W + "Robot/flange_link/SDKFlange"))
            sdk = np.linalg.solve(flange, self.tf(prim))
            pts = points_in(sdk, prim)
            faces = triangles(prim)[0]
            if name.endswith("Surface"):
                pieces = finger_hulls(pts, faces)
            else:
                mid = (pts[:, 1].min() + pts[:, 1].max()) / 2
                pieces = []
                for sign in (-1, 1):
                    half = pts[(pts[:, 1] - mid) * sign > 0]
                    bounds = np.linspace(half[:, 1].min(), half[:, 1].max(), 17)
                    pieces.extend(clipped(pts, faces, 1, lo, hi)
                                  for lo, hi in zip(bounds, bounds[1:]))
            rel = local @ np.linalg.inv(sdk)
            for i, piece in enumerate(pieces):
                add(parent, "geom", name=f"{name}_{i}", **self.assets.mesh(piece),
                    **placement(rel), group=3, rgba=[0]*4, **self.contact_args(prim))
            collision = False
        g = super().geometry(parent, prim, local, name, collision, hidden)
        if collision:
            g.attrib.update(self.contact_args(prim))
        if "InnerPad_" in name:
            g.set("rgba", ".07 .07 .07 1")
        if name in TEXTURES:
            g.attrib.update(self.assets.material(TEXTURES[name]))
            g.set("rgba", "1 1 1 1")
        return g

    def robot(self, arm):
        super().robot(arm)
        body = self.world.find(f".//body[@name='{arm}_flange_link']")
        flange = self.prim(W + arm + "/flange_link/SDKFlange")
        self.info["flanges"][arm] = self.tf(flange).tolist()
        for b in self.world.iter("body"):
            if b.get("name").startswith(arm + "_"):
                b.set("gravcomp", "1")
        # Replace the old V1 master with the two independently driven M2 slides.
        self.actuator.remove(self.actuator[-1])
        self.equal.remove(self.equal[-1])
        self.tendon.remove(self.tendon[-1])
        self.controls.pop()
        for n in "12":
            joint = self.prim(f"{W}{arm}/joints/gripper_joint{n}")
            name = arm + "_" + joint.GetName()
            force = attr(joint, "drive:linear:physics:maxForce")
            add(self.actuator, "position", name=name, joint=name, ctrlrange=dimensions(joint),
                kp=attr(joint, "drive:linear:physics:stiffness"),
                kv=attr(joint, "drive:linear:physics:damping"), forcerange=[-force, force])
            self.controls.append(attr(joint, "state:linear:physics:position"))
        self.info["drives"][arm] = [
            {field: attr(self.prim(f"{W}{arm}/joints/joint{i}"), "drive:angular:physics:" + field)
             for field in ("type", "stiffness", "damping", "maxForce")}
            | {"speed": np.deg2rad(attr(self.prim(f"{W}{arm}/joints/joint{i}"),
                                         "physxJoint:maxJointVelocity"))} for i in range(1, 7)]
        if arm == "Robot":
            camera = self.info["geometry"]["d435"]
            K = np.array(camera["intrinsics_px"])
            mount = np.linalg.solve(self.tf(flange.GetParent()), self.tf(flange))
            optical = mount @ camera["sdk_flange_from_color_optical"] @ np.diag([1, -1, -1, 1])
            add(body, "camera", name="wrist", **placement(optical), resolution=[640, 480],
                sensorsize=[640, 480], focalpixel=[K[0, 0], K[1, 1]],
                principalpixel=[320-K[0, 2], 240-K[1, 2]])

    def dock(self, p, name):
        # The hollow dock cannot be converted to a single convex hull. Read its
        # support height and inside rail dimensions from the CAD recess corners.
        pts = points_in(self.tf(p), p)
        lo, hi = pts.min(0), pts.max(0)
        seat = self.tf(self.prim(W + "Box_" + name[5]))[2, 3] + .010
        corners = pts[np.isclose(pts[:, 2], seat, atol=1e-7, rtol=0)]
        rail = pts[np.isclose(pts[:, 2], seat + .015, atol=1e-7, rtol=0)]
        def block(label, a, b):
            add(self.world, "geom", type="box", pos=(a+b)/2, size=(b-a)/2,
                group=3, rgba=[0]*4, name=name + label, **self.contact_args(p))
        block("_support", lo, np.r_[hi[:2], seat])
        for axis in (0, 1):
            for sign in (-1, 1):
                a, b = rail.min(0), rail.max(0)
                a[2] = seat
                if sign < 0:
                    b[axis] = corners[:, axis].min()
                else:
                    a[axis] = corners[:, axis].max()
                block(f"_rail{axis}_{sign}", a, b)

    def box(self, p):
        name = p.GetName()
        lid = name.endswith("Lid")
        parent, rel = self.world, self.tf(p)
        if lid:
            parent = self.world.find(f"body[@name='{name[:-3]}']")
            rel = np.linalg.solve(self.tf(self.prim(W + name[:-3])), rel)
        b = add(parent, "body", name=name, **placement(rel))
        if lid:
            hinge = self.prim(W + name[:-3] + "Hinge")
            add(b, "joint", name=name + "_hinge", type="hinge", range=np.deg2rad(dimensions(hinge)),
                axis=self.tf(p)[0, :3], pos=attr(hinge, "physics:localPos1"),
                damping=attr(hinge, "drive:angular:physics:damping"))
        else:
            add(b, "freejoint", name=name + "_free")
        # CAD supplies center and total mass but no principal moments.
        extent = np.array([.129, .129, .019 if lid else .050])
        mass = attr(p, "physics:mass")
        add(b, "inertial", pos=attr(p, "physics:centerOfMass"), mass=mass,
            diaginertia=mass / 12 * (extent @ extent - extent**2))
        return b

    def station(self):
        roots = [p for p in self.prim(W[:-1]).GetChildren() if p.GetName() not in ARMS]
        roots += [self.prim("/World/" + k) for k in ("Floor", "Room", "Cameras", "SDGSRoom",
                                                      "Lighting/SideLamp")]
        for root in roots:
            box = root.GetName() in ("Box_A", "Box_B", "SpareBox", "Box_ALid", "Box_BLid", "SpareBoxLid")
            parent = self.box(root) if box else self.world
            frame = np.linalg.inv(self.tf(root)) if box else np.eye(4)
            for p in descend(root):
                if p.IsA(UsdGeom.Camera):
                    self.camera(self.world, p, self.tf(p), p.GetName())
                if not p.IsA(UsdGeom.Gprim) or p.IsA(UsdGeom.BasisCurves):
                    continue
                name = str(p.GetPath()).removeprefix(W).removeprefix("/World/").replace("/", "_")
                hidden = UsdGeom.Imageable(p).ComputeVisibility() == "invisible"
                collision = p.HasAPI(UsdPhysics.CollisionAPI) and attr(p, "physics:collisionEnabled")
                if name.endswith("_Dock_Surface"):
                    self.dock(p, name)
                    collision = False
                self.geometry(parent, p, frame @ self.tf(p), name, collision, hidden)

    def vials(self):
        mass = attr(self.tube, "physics:mass")
        h = attr(self.tube, "vial:heightM")
        r = attr(self.tube, "vial:bodyRadiusM")
        self.info.update(height=h, mass=mass, radius=r)
        for i, (addr, slot) in enumerate(self.info["slots"].items()):
            pos = np.array(slot)
            pos[2] += RESTING_GAP_M - self.info["depths"][addr[0]]
            body = add(self.world, "body", name="vial_" + str(i), pos=pos)
            add(body, "freejoint", name="free_" + str(i))
            transverse = mass * (3*r*r+h*h) / 12
            add(body, "inertial", mass=mass, pos=[0, 0, h/2],
                diaginertia=[transverse, transverse, mass*r*r/2])
            for part in ("Foot", "Body", "Neck", "Cap", "QRCode"):
                p = self.tube.GetChild(part)
                local = np.linalg.solve(self.tf(self.tube), self.tf(p))
                g = self.geometry(body, p, local, f"tube{i}_{part}",
                                  part != "QRCode" and (part != "Cap" or i != 0))
                if part == "Cap":
                    g.set("rgba", ".84 .035 .035 1")
                elif part != "QRCode":
                    g.set("rgba", ".86 .87 .8 1")
            # Body zero always plays the addressed vial. Others have the same
            # visible cap, with a conservative hull instead of 144 contact cells.
            if i == 0:
                for p in self.tube.GetChild("Cap").GetChildren():
                    if p.HasAPI(UsdPhysics.CollisionAPI) and attr(p, "physics:collisionEnabled"):
                        self.geometry(body, p, np.linalg.solve(self.tf(self.tube), self.tf(p)),
                                      "profile_" + p.GetName(), True, True)

    def write(self):
        for arm in ARMS:
            self.robot(arm)
        self.station()
        self.vials()
        add(add(self.xml, "keyframe"), "key", name="home", ctrl=self.controls)
        ET.indent(self.xml)
        target = self.directory / "station.xml"
        xml = ET.ElementTree(self.xml)
        xml.write(target, encoding="utf-8")
        model = mj.MjModel.from_xml_path(str(target))
        # USD acceleration drives use degrees. Project each onto the scalar
        # effective inertia at the authored posture for the MJCF force actuator.
        for arm in ARMS:
            for j, drive in enumerate(self.info["drives"][arm], 1):
                name = arm + "_joint" + str(j)
                a = self.actuator.find(f"position[@name='{name}']")
                inertia = 1 / model.dof_invweight0[model.joint(name).dofadr[0]]
                drive["reference_inertia"] = float(inertia)
                if drive["type"] == "acceleration":
                    for k, key in (("kp", "stiffness"), ("kv", "damping")):
                        a.set(k, fmt(drive[key] * (180 / np.pi) * inertia))
        xml.write(target, encoding="utf-8")
        model = mj.MjModel.from_xml_path(str(target))
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, 0)
        mj.mj_forward(model, data)
        for arm in ARMS:
            np.testing.assert_allclose(data.site(arm+"_flange").xpos,
                                       np.array(self.info["flanges"][arm])[:3,3], atol=2e-7)
        mj.mj_saveModel(model, str(target.with_suffix(".mjb")))
        shutil.copyfile(REPO / "MyResults/M1_visual/door_hardware.ply", self.directory / "door_hardware.ply")
        (self.directory / "station.json").write_text(json.dumps(self.info, indent=2))
        print(target, model.nq, model.ngeom, "initial contacts", data.ncon)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    # Pin the layer used to export m2_registered. The task's optional top-camera
    # override is not included in the station asset distribution.
    source = (CURRENT_SCENE.parent.parent / "continuous_pad/station.usda"
              if args.continuous else CURRENT_SCENE.with_name("station.usda"))
    Registered(args.out, source).write()
