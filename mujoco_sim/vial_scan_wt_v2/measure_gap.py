"""Repeat a close approach and measure the contact margin at every reported tick."""
import argparse

import mujoco as mj
import numpy as np
import torch

from vial_ppo_stock_v1.episode import save_json
from vial_stock_center_v1.station import central_order
from .orient_evaluate import arguments,ScanEvaluation


if __name__=="__main__":
    p = argparse.ArgumentParser()
    arguments(p)
    p.add_argument("--source",required=True)
    p.add_argument("--destination",required=True)
    p.add_argument("--angle",type=float,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    ev = ScanEvaluation(args.pick,args.place,args.scanner)
    e = ev.env
    original = e.monitor
    rows = []

    def observe():
        original()
        data = e.s.data
        if data.ncon:
            a,b = data.contact.geom.T
            c = e.s.contacts
            hit = e.divider[b]&c.payload[a] | e.divider[a]&c.payload[b]
            for j in np.flatnonzero(hit):
                wrench = np.zeros(6)
                mj.mj_contactForce(e.s.model,data,j,wrench)
                rows.append(dict(step=e.s.ticks,phase=e.phase,distance_um=data.contact[j].dist*1.e6,
                                 load_N=wrench[0],bodies=[c.names[a[j]],c.names[b[j]]]))

    e.monitor = observe
    r = ev.run_order(central_order(args.source,args.destination),args.angle,args.out)
    assert r["divider_ticks"]==len(set(row["step"] for row in rows))
    save_json(args.out/"contacts.json",rows)
    print(rows[:4])
