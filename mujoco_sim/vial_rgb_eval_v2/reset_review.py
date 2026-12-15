"""Save the unsolved initial support condition without taking any step."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import numpy as np
import mujoco as mj
from mj_station.station import Stop
from vial_task.model import model_for
from .survey import Survey, snapshot

p = argparse.ArgumentParser()
p.add_argument('--tips', choices=['slim'], required=True)
p.add_argument('folder', type=Path)
args = p.parse_args()
config = json.loads((args.folder/'config.json').read_text())['command']
out = args.folder/'reproduction'
out.mkdir()
cfg = SimpleNamespace(hz=720, tips=args.tips, source=config['source'], destination=config['empty'],
                      rack=config['rack'], rack_pose=config['pose'], tilt_deg=0., pick_mm=[0., 0.],
                      inset_mm=0., fit_mm=None, register=False)
s = Survey(cfg)
s.reset(cfg.source, cfg.destination)
try:
    s.verify_inventory(s.order)
except Stop as exc:
    if str(exc) != 'inventory_missing_floor_load':
        raise
    visual, key = model_for("dense", visual=True, tips=args.tips)
    with mj.Renderer(visual,height=480,width=640,max_geom=3500) as render:
        frame = snapshot(s, visual, mj.MjData(visual), render, out, 0)
    c = s.data.contact
    loads = np.zeros(s.model.nbody)
    a, b = c.geom.T
    for floor in s.contacts.floors:
        use = ((a == floor) | (b == floor)) & (c.efc_address >= 0)
        bodies = s.model.geom_bodyid[np.where(a[use]==floor, b[use], a[use])]
        np.add.at(loads, bodies, s.data.efc_force[c.efc_address[use]])
    missing = [x for i, x in enumerate(s.order) if loads[s.target+i] <= 0]
    print(str(exc), missing, flush=True)
    (out/'stopped.json').write_text(json.dumps(dict(reason=str(exc), unsupported=missing,frame=frame)))
    raise
raise RuntimeError("Expected missing support at tick zero")
