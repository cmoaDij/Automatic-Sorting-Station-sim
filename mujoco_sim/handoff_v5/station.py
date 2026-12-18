"""Build the recorded workstation without changing the registered V4 assets."""
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from mj_station.plan import ArmPath
from vial_stock_center_v1.station import central_order
from vial_stock_center_v4.station import Center as V4
from vial_task.environment import VialEnv
from vial_task.model import SCENE
from .paint import graphics

ROOT = Path(__file__).resolve().parent
REG = json.loads((ROOT / "registration.json").read_text())
EMPTY = frozenset(REG["empty"])
COUNT = 200 - len(EMPTY)
COLORS = {"A": ".16 .56 .20 1", "B": ".74 .09 .074 1"}
CV_TO_GL = np.diag([1., -1., -1.])
# The rack remains the world anchor. The change in the effective height of
# its support relative to the base is estimated, not a measured shim.
ARM = np.array(REG["arm"]["world_from_base_m"])
SHIFT = ARM[:3, 3] - [.256933422205, -.348627168043, .787313891387]
APPEARANCE = json.loads((ROOT/"appearance.json").read_text())
PARK = np.array(APPEARANCE["park_B_in_A"])
PARK_A = np.array(APPEARANCE["park_A_in_B"])
START_B = np.array(APPEARANCE["start_B"])
LIDS = {"A": 124.25, "B": 119.}
PIVOT = np.array([-.005, .0625, -.0225])


def vector(x):
    return " ".join(f"{v:.14g}" for v in x)


def quat(rot):
    return vector(Rotation.from_matrix(rot).as_quat(scalar_first=True))


def move(node, delta):
    node.set("pos", vector(np.fromstring(node.get("pos"), sep=" ") + delta))


def pinhole(node, camera):
    T = np.array(camera["world_from_cv_m"])
    K = np.array(camera["K"])
    width, height = camera["size"]
    node.attrib.pop("fovy", None)
    node.attrib.update(pos=vector(T[:3,3]), quat=quat(T[:3,:3] @ CV_TO_GL),
                       resolution=f"{width} {height}", sensorsize=f"{width} {height}",
                       focalpixel=vector([K[0,0], K[1,1]]),
                       principalpixel=vector([width/2-.5-K[0,2], height/2-.5-K[1,2]]))


def lip_mesh(n=64):
    # Reproduce the visible pale insert around the recessed eight-lobe
    # opening. This carries no mass, contact flags or address information.
    theta = np.arange(n)*2*np.pi/n
    radii = (np.full(n,.00434), .00314+.00024*np.cos(8*theta))
    v = [[r*np.cos(a), r*np.sin(a), z] for z in (.04366,.04355)
         for group in radii for r,a in zip(group,theta)]
    faces = []
    for s,t in ((0,1),(1,3),(3,2),(2,0)):
        for i in range(n):
            j = (i+1)%n
            a,b,c,d = s*n+i,s*n+j,t*n+j,t*n+i
            faces.extend([[a,b,c],[c,d,a]])
    return np.array(v),np.array(faces)


def paint_rims(tree, count):
    v,f = lip_mesh()
    ET.SubElement(tree.find("asset"), "mesh", name="MouthInsert", inertia="shell",
                  vertex=vector(v.ravel()), face=vector(f.ravel()))
    for i in range(count):
        body = tree.find(f"worldbody/body[@name='vial_{i}']")
        body.find(f"geom[@name='tube{i}_Cap']").set("rgba",".765 .092 .105 1")
        ET.SubElement(body,"geom",type="cylinder",pos="0 0 .04361",size=".00344 .000008",
                      name=f"recess_{i}",rgba=".386 .049 .043 1",
                      mass="0",contype="0",conaffinity="0",group="2")
        for part in ("Foot","Body","Neck"):
            body.find(f"geom[@name='tube{i}_{part}']").set("rgba",".118 .078 .105 1")
        ET.SubElement(body,"geom",type="mesh",mesh="LabelEdge",name=f"strip_{i}",
                      rgba=".68 .68 .66 1",mass="0",contype="0",conaffinity="0",group="2")
        ET.SubElement(body,"geom",type="mesh",mesh="MouthInsert",name=f"insert_{i}",
                      rgba=".82 .393 .362 1",mass="0",contype="0",conaffinity="0",group="2")


def scene_tree(take="A", visual=True):
    if take not in ("A", "B"):
        raise ValueError("Select A (vials) or B (closed boxes)")
    tree = ET.parse(SCENE / "station.xml")
    world = tree.find("worldbody")
    # No spare rack sits on the white table in either first frame. The
    # inventory inside the closed boxes is unobserved and not simulated.
    count = COUNT if take == "A" else 0
    for body in world.findall("body"):
        name = body.get("name")
        if name == "SpareBox" or (name.startswith("vial_") and int(name[5:]) >= count):
            world.remove(body)
    if visual:
        ET.SubElement(world,"light",pos=".10 -.33 1.21",dir="0 .55 -1",
                      diffuse=".215 .215 .215",specular=".01 .01 .01",castshadow="false")
        for label,(v,f) in graphics().items():
            if not count and label=="LabelEdge":
                continue
            ET.SubElement(tree.find("asset"),"mesh",name=label,inertia="shell",
                          vertex=vector(v.ravel()),face=vector(f.ravel()))
        if count:
            paint_rims(tree,count)
        for r in "AB":
            for suffix,label in (("","RimNumbers"),("Lid","LidGrid")):
                node=world.find(f".//body[@name='Box_{r}{suffix}']")
                ET.SubElement(node,"geom",type="mesh",mesh=label,name=label+"_"+r,
                              rgba=".83 .825 .78 1",mass="0",contype="0",conaffinity="0",group="2")
    base = world.find("body[@name='Robot_base_link']")
    base.attrib.update(pos=vector(ARM[:3,3]), quat=quat(ARM[:3,:3]))
    dz = np.array([0.,0.,SHIFT[2]])
    # The calibrated opposite arm for take B is independent of the passive
    # model fitted to the two external views in take A.
    opposite_shift = dz.copy()
    if take=="B":
        opposite_shift[:2] = APPEARANCE["B_camera"]["base_xy_adjustment_m"]
    move(world.find("body[@name='RobotOpposite_base_link']"), opposite_shift)
    # Move the plate and its fixtures as a unit. Keep upright extrusions
    # attached to the plate and extend them to their measured head heights.
    eye_shift = np.array(REG["side"]["world_from_cv_m"])[:3,3] - [.413175059694,-.362209342452,1.105975]
    for g in world.findall("geom"):
        n = g.get("name","")
        if n.startswith("Rack_"):
            continue
        # The folded arm extends to Y=0.828 m. Both external views show
        # clear space behind the plate. Background distance is approximate.
        if n == "Room_RearWall" or n.startswith("SDGSRoom_") and "Floor" not in n:
            move(g, [0.,.15,0.])
        if n == "RobotMount_Adapter":
            move(g, SHIFT)
        elif n=="OppositeRobotMount":
            move(g,opposite_shift)
        elif n.startswith("WhiteTransferTable_"):
            move(g, dz + [.007,-.067,0.])
        elif n.startswith("Markers_Marker_"):
            code=n.split("_")[2]
            xy=APPEARANCE["outer_marker_xy"][code]
            move(g,dz+[xy[0]-(.46 if code=="03" else 0.),xy[1],0.])
        elif n.startswith("D415_"):
            delta = eye_shift.copy()
            if n == "D415_Base":
                delta[2] = dz[2]
            if n == "D415_Mast":
                delta[2] = (dz[2]+eye_shift[2])/2
                g.set("size", vector([.015,.015,.15+(eye_shift[2]-dz[2])/2]))
            move(g, delta)
        else:
            move(g, dz)
    move(world.find("camera[@name='ReadingView']"), dz)
    ET.SubElement(world, "geom", name="StandRiser", type="box", rgba=".085 .088 .095 1",
                  size=vector([.19,.115,-dz[2]/2]), pos=vector([.23,-.05,.773+dz[2]/2]))
    for r, rgba in COLORS.items():
        for part in ("_Shell_Surface", "Lid_CAD_Surface"):
            world.find(f".//geom[@name='Box_{r}{part}']").set("rgba", rgba)
        # Fit both visible outer edges subject to clearance of the rear
        # rail and box. At closure the inner plate sits above the caps.
        lid = world.find(f".//body[@name='Box_{r}Lid']")
        R = Rotation.from_euler("y",-LIDS[r],degrees=True).as_matrix()
        origin = np.array([0.,0.,.061]) + PIVOT - R @ PIVOT
        lid.attrib.update(pos=vector(origin), quat=quat(R))
        lid.find("joint").attrib.update(pos=vector(PIVOT), range=vector([0.,np.deg2rad(LIDS[r])]))
    pinhole(world.find("camera[@name='SideD415']"), REG["side"])
    pinhole(world.find("camera[@name='Overhead']"), REG["overhead"])
    # V4 already used this calibrated optical offset. Verify the effective
    # XML transform relative to the SDK site, including its 0.26 mm lever.
    wrist = world.find(".//camera[@name='wrist']")
    he = np.array(REG["wrist"]["flange_from_cv_m"])
    wrist.set("pos", vector(he[:3,3] + [0,0,.00026]))
    wrist.set("quat", quat(he[:3,:3] @ CV_TO_GL))
    other=world.find(".//camera[@name='RobotOpposite_OpticalView']")
    other.attrib.pop("fovy",None)
    if take=="B":
        he_b=np.array(APPEARANCE["B_camera"]["flange_from_cv_m"])
        other.set("pos", vector(he_b[:3,3]+[0,0,.00026]))
        other.set("quat", quat(he_b[:3,:3] @ CV_TO_GL))
    k=np.array(APPEARANCE["B_camera"]["K"])
    other.attrib.update(resolution="640 480",sensorsize="640 480",
                        focalpixel=vector(k.diagonal()[:2]),
                        principalpixel=vector(np.array([319.5,239.5])-k[:2,2]))
    tree.find("compiler").attrib.update(assetdir=str(SCENE), discardvisual=str(not visual).lower())
    return tree


def compile_scene(take="A", visual=False):
    xml = ET.tostring(scene_tree(take, visual).getroot(), encoding="unicode")
    key = sha256(xml.encode()).hexdigest()
    model = mj.MjModel.from_xml_string(xml)
    for r in "AB":
        j = model.joint("Box_"+r+"Lid_hinge")
        model.key_qpos[0,j.qposadr[0]] = j.range[0 if take=="A" else 1]
    model.key_qpos[0,8:16] = model.key_ctrl[0,8:16] = PARK if take=="A" else START_B
    if take=="B":
        model.key_qpos[0,:8] = model.key_ctrl[0,:8] = PARK_A
    return model, key


def builder(stock, *, tips):
    if stock != "dense" or tips != "stock":
        raise ValueError("Recorded stock only")
    return compile_scene()


class Station(V4):
    """The observed 170 dynamic bodies with V4 drives, contacts and floor model."""
    def __init__(self):
        VialEnv.__init__(self,"dense",720,tips="stock",builder=builder)
        self.ik = ArmPath(self.model,mj.MjData(self.model),self.info)
        self.lid_idx = [self.model.joint("Box_"+r+"Lid_hinge").qposadr[0] for r in "AB"]
        self.lid_deg = LIDS
        self.plans = {}
        self.info["geometry"]["base_from_rack"] = (np.linalg.inv(ARM) @ np.array(
            [[0,1,0,.0725],[-1,0,0,.0125],[0,0,1,.875],[0,0,0,1]])).tolist()
        # Fixed downward survey. Neither the order nor a simulated pose is
        # used to select the camera viewpoint.
        optical = np.eye(4)
        optical[:3,3] = [.230,-.071,1.220]
        optical[:3,:3] = CV_TO_GL
        desired = optical @ np.linalg.inv(REG["wrist"]["flange_from_cv_m"])
        self.survey = self.ik.solve(desired, np.array([.107,1.067,-1.385,1.439,.0486,.0836]))

    def initial_state(self, src, dst):
        src,dst=central_order(src,dst)
        if src in EMPTY or dst not in EMPTY:
            raise ValueError(f"Order disagrees with recorded occupancy: {src} to {dst}")
        inventory = [src] + [s for s in self.home if s != src and s not in EMPTY]
        q = self.model.key_qpos[0].copy()
        q[:8] = [*self.survey,.0042,-.0042]
        q[self.zero:].reshape(-1,7)[:,:3] = [self.home[k] for k in inventory]
        return inventory, q

    def reset(self, source="AG4", destination="BE4"):
        return VialEnv.reset(self,*central_order(source,destination))


class Cameras:
    """Synchronized colour-only exposures, with a single shared GL context."""
    def __init__(self, take="A"):
        self.model, self.key = compile_scene(take, visual=True)
        self.data = mj.MjData(self.model)
        self.render = mj.Renderer(self.model, 480, 640, max_geom=4000)

    def frames(self, qpos, names=("wrist", "SideD415")):
        self.data.qpos[:] = qpos
        mj.mj_fwdKinematics(self.model, self.data)
        result = []
        for name in names:
            self.render.update_scene(self.data, camera=name)
            result.append(self.render.render())
        return tuple(result)

    def close(self):
        self.render.close()
