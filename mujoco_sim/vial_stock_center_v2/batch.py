"""Native stock sampling from the common wrist pose. No success credit from failure codes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import mujoco as mj
from mj_station.plan import ArmPath
from vial_rgb_eval_v2.survey import W
from vial_task.rollout import recordings, STRIDE
from vial_task.vector import VialBatch as NativeBatch
from .station import survey
from .build import ARM, SCANNER
from vial_stock_center_v1.station import HINGES, LID_DEG, central_order, open_lids


class VialBatch(NativeBatch):
    """Return encoder observations and separate privileged diagnostics, including sim_pad_n."""

    def __init__(self, count, *, workers, stock="dense", hz=720, tips="stock", lid_deg=LID_DEG):
        if (stock, hz, tips) != ("dense", 720, "stock"):
            raise ValueError("This profile requires dense inventory, 720 Hz and stock fingers")
        super().__init__(count, workers=workers, stock=stock, hz=hz, tips=tips)
        s = self.scene
        s.model_key = open_lids(s.model, s.model_key, lid_deg)
        s.lid_deg = lid_deg
        if s.info.get("layout_shift_m") != dict(arm=ARM.tolist(),scanner=SCANNER.tolist()):
            raise RuntimeError("Source vial_stock_center_v2/env.sh to select the relocated station")
        self.survey = survey(ArmPath(s.model,mj.MjData(s.model),s.info))

    def reset(self, orders, ids=None):
        return super().reset([central_order(*pair) for pair in orders], ids)

    def _advance(self, ids, inputs, steps):
        if steps == 0:
            # Native reset consumes an owned array of initial poses, before gravity.
            inputs[:, :8] = [*self.survey, W/2, -W/2]
        obs, info = super()._advance(ids, inputs, steps)
        info["sim_pad_n"] = obs.pop("sim_pad_n")
        return obs, info


def verify(folder, tips):
    """Compare two native lanes to a completed scalar order with strict placement checks."""
    start = perf_counter()
    ref = json.loads((folder/"report.json").read_text())
    (rec,), stock, hz, recorded = recordings(folder, 2)
    batch = VialBatch(2, workers=2, stock=stock, hz=hz, tips=tips)
    s = batch.scene
    if (recorded != tips or ref["model_key"] != s.model_key or not ref["success"]
            or not ref["source_empty"] or ref["final_supported"] != 199
            or not ref["terminal"]["passed"] or ref["hold_ticks"] != 360):
        raise ValueError("Expected a strict pass with the current stock-center model")
    np.testing.assert_allclose(batch.survey,ref["survey_q"],atol=1e-12,rtol=0)
    src, dst = rec.pair
    for pair in (("A/A5", dst), (src, "B/F10")):
        try:
            batch.reset([pair, rec.pair])
        except ValueError:
            continue
        raise AssertionError(f"Accepted an edge order: {pair}")
    batch.reset([rec.pair, (dst, src)])
    batch.step(np.tile([*batch.survey, W], (2, 1)))
    d = batch.data[0]
    frozen = d.qpos.copy(), d.qvel.copy(), d.time
    _, fresh = batch.reset([rec.pair], ids=[1])
    assert fresh["time_s"][0] == 0 < d.time == frozen[2]
    assert np.array_equal(d.qpos, frozen[0]) and np.array_equal(d.qvel, frozen[1])
    obs, info = batch.reset([rec.pair]*2)
    assert "sim_pad_n" not in obs and not info["failure"].any()
    for lane in batch.data:
        np.testing.assert_array_equal(lane.qpos[:8], [*batch.survey, W/2, -W/2])
        for name in HINGES:
            np.testing.assert_allclose(lane.joint(name).qpos, np.deg2rad(125-LID_DEG))
    floor = 1 if dst[0] == "A" else 2
    samples = terminal = 0
    for i, action in enumerate(rec.actions, 1):
        _, info = batch.step(np.tile(action, (2, 1)))
        if info["failure"].any():
            raise RuntimeError(f"Physical fault at command {i}: {info['failure']}")
        if i % STRIDE == 0:
            row = rec.trace[i//STRIDE-1]
            for key, target in (("bottom_m","bottom_m"), ("axis","axis"), ("sim_pad_n","pad_n")):
                if not (info[key] == row[target]).all():
                    raise AssertionError(f"{key} diverged at command {i} during {row['phase']}")
            samples += 2
        if i == rec.opening or (i > rec.settle and (i-rec.settle) % STRIDE == 0):
            _, live = batch.solve_awake()
            assert not live["failure"].any() and not live["finger_touch"].any(), i
            assert (live["floor_id"] == floor).all() and (live["floor_n"] > 0).all(), i
            terminal += i > rec.settle
    assert terminal == 20
    assert np.array_equal(d.qpos, batch.data[1].qpos)
    supported = s.verify_inventory([dst, *(a for a in s.home if a not in rec.pair)])
    return dict(recording=str(folder), order=rec.pair, model_key=s.model_key, tips=tips,
                lid_deg=s.lid_deg, lanes=2, commands_per_lane=len(rec.actions), matched_samples=samples,
                edge_rejections=2, independent_indexed_reset=True, terminal_checks_per_lane=terminal,
                final_supported=supported, scalar_hold_ticks=ref["hold_ticks"], scalar_strict_pass=True,
                privileged_fields=sorted(info), encoder_fields=sorted(obs), wall_s=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tips", choices=["stock"], required=True)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir()
    report = verify(args.recording, args.tips)
    (args.out/"report.json").write_text(json.dumps(report, indent=2))
    print(report)
