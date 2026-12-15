"""Build just the requested inventory, keeping every occupied vial dynamic."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import mujoco as mj

from m2_layout import current_routes

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "models/m2_registered"
INVENTORIES = {"dense": 199, "sparse": 1}
TIPS = ("stock", "slim")
SLIM_ASSET = Path(__file__).with_name("slim_tips.xml")
SLIM_BEND_DEG = 7.0
SLIM_HALF_WIDTH_MM = 6.25


def inputs(tips):
    paths = [SCENE / "station.xml", SCENE / "station.json", current_routes()]
    if tips == "slim":
        paths.append(SLIM_ASSET)
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def fit_slim_tips(tree):
    """Replace only the active fingers before compiling dynamics or replay."""
    replacement = ET.parse(SLIM_ASSET).getroot()
    if replacement.get("source") != hashlib.sha256((SCENE / "station.xml").read_bytes()).hexdigest():
        raise ValueError("Finger coordinates do not correspond to this station")
    if (float(replacement.get("bias_deg")) != SLIM_BEND_DEG or
            float(replacement.get("half_width_mm")) != SLIM_HALF_WIDTH_MM):
        raise ValueError("Finger design and approach geometry differ")
    tree.find("asset").extend(replacement.find("asset"))
    for body in replacement.findall("body"):
        dest = tree.find(f".//body[@name='{body.get('name')}']")
        for geom in dest.findall("geom"):
            dest.remove(geom)
        dest.extend(body.findall("geom"))


def model_for(stock, *, visual=False, tips="stock"):
    """The physics and replay models have identical state layouts.

    The export uses content-addressed MSH names. Changing collision geometry
    changes the XML digest. Binary models are specific to a MuJoCo version.
    """
    if tips not in TIPS:
        raise ValueError(f"Expected one of {TIPS} for tips")
    tree = ET.parse(SCENE / "station.xml")
    if tips == "slim":
        fit_slim_tips(tree)
    world = tree.find("worldbody")
    for body in world.findall("body"):
        name = body.get("name")
        if name.startswith("vial_") and int(name[5:]) >= INVENTORIES[stock]:
            world.remove(body)
    tree.find("compiler").attrib.update(assetdir=str(SCENE), discardvisual=str(not visual).lower())
    xml = ET.tostring(tree.getroot(), encoding="unicode")
    key = hashlib.sha256(xml.encode()).hexdigest()
    if visual:
        return mj.MjModel.from_xml_string(xml), key
    cache = ROOT / ".cache" / "vial"
    binary = cache / f"{mj.__version__}-{key}.mjb"
    if binary.is_file():
        return mj.MjModel.from_binary_path(str(binary)), key
    model = mj.MjModel.from_xml_string(xml)
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as work:
        built = Path(work) / "station.mjb"
        mj.mj_saveModel(model, str(built))
        built.replace(binary)
    return model, key
