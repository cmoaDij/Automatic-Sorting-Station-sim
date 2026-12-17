"""Visual-only QR restoration on the original curved print surface."""
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from vial_stock_center_v1.station import open_lids
from vial_task.model import SCENE, INVENTORIES
from vial_rgb_eval_v2.grid import ROWS

LABEL = "493889007b0eb059e653"


def identity(slot):
    return f"{slot[0]}{ROWS.index(slot[1])+1:02d}{int(slot[2:]):02d}"


def print_tile(payload):
    options = cv2.QRCodeEncoder_Params()
    options.version = 1
    options.mode = cv2.QRCodeEncoder_MODE_BYTE
    options.correction_level = cv2.QRCodeEncoder_CORRECT_LEVEL_M
    tile = cv2.QRCodeEncoder_create(options).encode(payload)
    x,y,w,h = cv2.boundingRect(255-tile)
    if (w,h) != (21,21):
        raise ValueError("Expected a version-one QR symbol")
    bordered = np.pad(tile[y:y+h,x:x+w],4,constant_values=255)
    return cv2.resize(bordered,(232,232),interpolation=cv2.INTER_NEAREST)


def print_mesh():
    """Add explicit texture coordinates without changing vertices or topology."""
    data = (SCENE/(LABEL+".msh")).read_bytes()
    nv,nn,nt,nf = np.frombuffer(data,"<i4",count=4)
    if (nv,nn,nt,nf) != (26,0,0,24):
        raise ValueError("Unexpected station QR mesh")
    vertices = np.frombuffer(data,"<f4",count=3*nv,offset=16).reshape(nv,3)
    surface = np.c_[np.arctan2(vertices[:,1],vertices[:,0]), vertices[:,2]]
    uv = (surface-surface.min(0))/np.ptp(surface,axis=0)
    uv[:,1] = 1.-uv[:,1]  # PNG rows start at the top.
    split = 16+12*nv
    return data[:8]+data[:4]+data[12:split]+uv.astype("<f4").tobytes()+data[split:]


def marked_model(payload):
    """Compile the replay copy only. The order's active tube carries the printed label."""
    tree = ET.parse(SCENE/"station.xml")
    tree.find("compiler").attrib.update(assetdir=str(SCENE),discardvisual="false")
    world = tree.find("worldbody")
    for node in world.findall("body"):
        name = node.get("name")
        if name.startswith("vial_") and int(name[5:])>=INVENTORIES["dense"]:
            world.remove(node)
    target = world.find(".//geom[@name='tube0_QRCode']")
    assert target.get("mesh")==LABEL and target.get("contype")==target.get("conaffinity")=="0"
    target.attrib.update(material="label",rgba="1 1 1 1")
    asset = tree.find("asset")
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        mesh = folder/"surface.msh"
        image = folder/"symbol.png"
        mesh.write_bytes(print_mesh())
        if not cv2.imwrite(str(image),cv2.cvtColor(print_tile(payload),cv2.COLOR_GRAY2BGR)):
            raise OSError("Could not write the QR texture")
        asset.find(f"mesh[@name='{LABEL}']").set("file",str(mesh))
        ET.SubElement(asset,"texture",name="print",type="2d",file=str(image))
        ET.SubElement(asset,"material",name="label",texture="print",specular="0")
        model = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding="unicode"))
    open_lids(model,"printed")
    return model


class Reader:
    def __init__(self,payload):
        cv2.setNumThreads(1)
        self.model = marked_model(payload)
        self.data = mj.MjData(self.model)
        self.optic = mj.Renderer(self.model,480,640,max_geom=3500)
        self.tag = self.model.geom("tube0_QRCode")
        # The compiler optimized the original identity orientation as BODYROT.
        # Recompute the printed surface's orientation for every chosen azimuth.
        self.tag.sameframe[0] = mj.mjtSameFrame.mjSAMEFRAME_NONE
        self.offset = self.tag.pos.copy()
        self.rotation = Rotation.from_quat(np.roll(self.tag.quat,-1))

    def reprint(self,payload):
        """Reuse the visual model between orders, after closing all three renderers."""
        tile = print_tile(payload)
        start = int(self.model.texture("print").adr[0])
        pixels = self.model.tex_data[start:start+3*tile.size].reshape(*tile.shape,3)
        pixels[:] = tile[:,:,None]
        # New contexts upload the new print. The original mesh and its
        # reference transform stay fixed across orders, including azimuths.
        self.optic = mj.Renderer(self.model,480,640,max_geom=3500)

    def install(self, degrees):
        """Set the print azimuth on the tube at initialization, before the first frame."""
        r = Rotation.from_euler("z",degrees,degrees=True)
        self.tag.pos[:] = r.apply(self.offset)
        self.tag.quat[:] = np.roll((r*self.rotation).as_quat(),1)

    def frame(self,qpos):
        self.data.qpos[:] = qpos
        mj.mj_fwdKinematics(self.model,self.data)
        self.optic.update_scene(self.data,camera="ReadingView")
        return self.optic.render()

    def close(self):
        self.optic.close()
