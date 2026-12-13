import json
from argparse import ArgumentTypeError, Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from m2_sort import step_transactions
from m2_sort_batch import replica_case, run


def test_active_transactions_share_steps_and_finish_independently():
    events = []

    class World:
        step_count = 0

        def step(self, render):
            assert render is False
            self.step_count += 1

    world = World()

    def lane(label, count):
        yield
        for _ in range(count):
            events.append((label, world.step_count))
            yield
        return world.step_count

    transactions = (lane("short", 2), lane("long", 4))
    for transaction in transactions:
        next(transaction)
    assert step_transactions(world, transactions) == [2, 4]
    assert events == [("short", 0), ("long", 0), ("short", 1), ("long", 1), ("long", 2), ("long", 3)]


@pytest.mark.parametrize("gpus", ([4], [4, 8]))
def test_batch_keeps_lane_cases_and_reports_on_worker_gpus(tmp_path, gpus):
    cases = ["A/F5:A/G5@-12", "B/F5:B/G5", "A/F6:A/G6"]

    def execute(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        first_group = output.name == "replicas_0000"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == str(gpus[0] if first_group else gpus[-1])
        lanes = [command[index + 1] for index, arg in enumerate(command) if arg == "--case"]
        assert lanes == (cases[:2] if first_group else cases[2:])
        for lane in range(len(lanes)):
            report_dir = output / f"station_{lane:02d}"
            report_dir.mkdir(parents=True)
            (report_dir / "report.json").write_text(json.dumps({
                "status": "placed_verified", "timing_s": {}, "phases": [{"simulation_s": 34.0}],
            }))
        return SimpleNamespace(returncode=0)

    args = Namespace(output=tmp_path / "batch", case=list(map(replica_case, cases)), repeat=1,
                     gpus=gpus, scene=Path("fixture.usda"), grip_routes=Path("routes.json"),
                     scan_frames=24, record_demo=False, stations_per_gpu=2)
    with patch("m2_sort_batch.subprocess.run", side_effect=execute) as process:
        assert run(args)
    assert process.call_count == 2
    batch = json.loads((args.output / "batch.json").read_text())
    assert batch["verified"] == 3
    assert [row["report"] for row in batch["runs"]] == [
        "replicas_0000/station_00/report.json", "replicas_0000/station_01/report.json",
        "replicas_0002/station_00/report.json",
    ]


def test_replica_case_rejects_unchecked_scan_angle():
    with pytest.raises(ArgumentTypeError):
        replica_case("A/F5:A/G5@13")
