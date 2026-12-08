"""Fresh GPU batches preserve address and real waypoint timing through collection."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from m2_gpu_batches import run
from m2_gpu_sweep import screen_cases
from m2_jaw import cycle_timing
from m2_layout import SLOTS


class FreshBatchesTest(unittest.TestCase):
    def test_collects_matched_cases_with_different_observation_stops(self):
        routes = {
            (rack, slot): {
                "rack": rack,
                "slot": slot,
                "lift_joints": [0],
                "descent": [0, 1],
                "lift": [1, 2],
            }
            for rack, _, _, slot in SLOTS
        }
        routes["A", "F5"].update(return_path=[2, 3, 4], observation_moves=[{"stop": 1}])
        cases = screen_cases(routes, "baseline")

        def simulate(cmd, **kwargs):
            args = {
                flag: cmd[i + 1]
                for i, flag in enumerate(cmd[:-1])
                if isinstance(flag, str) and flag.startswith("--")
            }
            group = cases[int(args["--shard"]) :: int(args["--shards"])]
            self.assertEqual(len(group), int(args["--envs"]))
            self.assertEqual(
                len(
                    {
                        cycle_timing(routes[SLOTS[i][0], SLOTS[i][3]])
                        for i, _, _ in group
                    }
                ),
                1,
            )
            rows = [
                {
                    "rack": SLOTS[i][0],
                    "slot": SLOTS[i][3],
                    "parameter": "nominal",
                    "value": 0,
                    "paired_parameter": dim,
                    "paired_value": value,
                }
                for i, dim, value in group
            ]
            out = args["--output"]
            out.mkdir()
            (out / "grip_slots.json").write_text(json.dumps(rows))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plans = root / "plans.json"
            plans.write_text(json.dumps(list(routes.values())))
            output = root / "output"
            with patch("m2_gpu_batches.subprocess.run", side_effect=simulate):
                run(
                    SimpleNamespace(
                        grip_routes=plans,
                        paired_factor="baseline",
                        envs=7,
                        output=output,
                        scene=root / "scene.usda",
                        hold_seconds=0.5,
                        arm_gravity_control=True,
                    )
                )
            joined = json.loads((output / "grip_slots.json").read_text())
        self.assertEqual(
            [
                (r["rack"], r["slot"], r["paired_parameter"], r["paired_value"])
                for r in joined
            ],
            [(SLOTS[i][0], SLOTS[i][3], d, v) for i, d, v in cases],
        )
