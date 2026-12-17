"""Re-run one open order, logging every control boundary for third-person rendering."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from vial_ppo_stock_v1.episode import save_json
from .orient_evaluate import ScanEvaluation


def capture(args):
    root = args.original
    original = json.loads((root/"report.json").read_text())
    assert original["success"] and original["completed"]
    assert sorted(sha256(p.read_bytes()).hexdigest() for p in (args.pick,args.place,args.scanner)) == sorted(
        original["actors"].values())
    runner = ScanEvaluation(args.pick,args.place,args.scanner)
    e = runner.env
    station = e.s
    record = station.command
    states,phases,reference = [],[],[]

    def observe(q,width,monitor,frames):
        if not states:
            states.append(station.data.qpos.copy())

        def step():
            monitor()
            if station.ticks%24==23:
                reference.append(station.data.qpos.copy())

        record(q,width,step,frames)
        states.append(station.data.qpos.copy())
        phases.append(e.phase)

    station.command = observe
    pair = original["source"],original["destination"]
    row = runner.run_order(pair,original["angle_deg"],args.out,record=True)
    for k in ("steps","lift_mm","max_grip_drift_mm","destination_xy_error_mm","inspect_step",
              "aligned_step","reader_entry","scan","terminal","divider_ticks","completed","success"):
        assert original[k]==row[k],k
    for name in ("wrist.png","top.png","states.npz","inspection.npy","audit_states.npz"):
        assert (root/name).read_bytes()==(args.out/name).read_bytes(),name
    ref = np.load(root/"states.npz")["qpos"]
    assert np.array_equal(ref,reference)
    assert (len(states)-1)*6==row["steps"]
    assert np.array_equal(states[row["inspect_step"]//6],np.load(root/"inspection.npy"))
    assert np.array_equal(states[row["reader_entry"]//6],np.load(root/"audit_states.npz")["qpos"][0])
    np.savez_compressed(args.out/"motion_120hz.npz",qpos=states,phase=[phases[0]]+phases)
    check = dict(original=str(root),actors=original["actors"],original_frames=len(ref),
                 exact_reference=True,snapshots=len(states),hz=120,physics_ticks=row["steps"],
                 inspection=row["inspect_step"]//6,read=row["reader_entry"]//6)
    save_json(args.out/"replay_check.json",check)
    print(check)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    for name in ("pick","place","scanner","original","out"):
        p.add_argument("--"+name,required=True,type=Path)
    torch.set_num_threads(1)
    capture(p.parse_args())
