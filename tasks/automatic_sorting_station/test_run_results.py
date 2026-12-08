"""Check output discovery and compatibility at both standalone simulation entry points."""

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote

import cooperative_box
import pytest
import run
from simulation import results


def test_default_runs_are_grouped_and_issued_once(tmp_path, monkeypatch):
    class FixedClock(datetime):
        @classmethod
        def now(cls):
            return cls(2026, 1, 2, 3, 4, 5)

    monkeypatch.setattr(results, "PROJECT", tmp_path)
    monkeypatch.setattr(results, "datetime", FixedClock)
    args = SimpleNamespace(output=None, source="J6", destination="F6", phyagentos=False, green_box_transfer=False)
    root = tmp_path / "outputs/automatic_sorting_station"
    first = results.create_run_directory(args, "vial-transfer")
    (first / "original.txt").write_text("original")
    second = results.create_run_directory(args, "vial-transfer")
    assert first.parent == second.parent == root / "runs/vial-transfer"
    assert first != second and (first / "original.txt").read_text() == "original"

    args.phyagentos = True
    assert results.create_run_directory(args, "v4-skills").parent == root / "phyagentos/runs"
    args.phyagentos, args.green_box_transfer = False, True
    green = results.create_run_directory(args, "green-box-transfer")
    assert green.parent == root / "runs/green-box-transfer" and green.name.startswith("green_box_to_dock_")


def test_run_summary_indexes_only_saved_evidence(tmp_path):
    report = {"ok": False, "last_state": "scan", "error": "QR unreadable", "source_slot": "Rack_A/J6",
              "destination_slot": "Rack_B/F6"}
    for name in ("trajectory.csv", "scanner attempt.png", "sorting_cycle_partial.mp4"):
        (tmp_path / name).touch()
    (tmp_path / "keyframes").mkdir()
    results.write_run_results(tmp_path, report, "Vial scan", vial_route=True)
    summary = (tmp_path / "README.md").read_text()
    assert "incomplete" in summary and "QR unreadable" in summary and "Rack_A/J6 → Rack_B/F6" in summary
    links = {unquote(link).rstrip("/") for link in re.findall(r"\]\(([^)]+)\)", summary)}
    assert links == {"report.json", "trajectory.csv", "scanner attempt.png", "sorting_cycle_partial.mp4", "keyframes"}
    assert all((tmp_path / link).exists() for link in links)
    assert json.loads((tmp_path / "report.json").read_text()) == report


@pytest.mark.parametrize("entry", [run, cooperative_box])
def test_startup_failure_saves_reason_and_retry_preserves_run(tmp_path, monkeypatch, entry):
    scene = tmp_path / "scene.usda"
    scene.write_text("#usda 1.0\n")
    output = tmp_path / "run"

    def fail_startup(settings):
        raise RuntimeError("Renderer unavailable")

    monkeypatch.setattr(sys, "argv", [Path(entry.__file__).name, "--scene", str(scene), "--output", str(output)])
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=fail_startup))
    if entry is run:
        assert entry.main() == 1
    else:
        with pytest.raises(RuntimeError, match="Renderer unavailable"):
            entry.main()
        assert json.loads((output / "progress.json").read_text())["status"] == "incomplete"
    report = (output / "report.json").read_bytes()
    assert json.loads(report)["error"] == "Renderer unavailable"
    summary = (output / "README.md").read_text()
    assert "incomplete" in summary and "Renderer unavailable" in summary and "[Full simulation report]" in summary
    with pytest.raises(FileExistsError):
        entry.main()
    assert (output / "report.json").read_bytes() == report


def test_guarded_box_trial_posts_failure_before_kit_shutdown(tmp_path, monkeypatch):
    scene = tmp_path / "scene.usda"
    scene.write_text("#usda 1.0\n")
    output = tmp_path / "stopped"
    calls = []
    kit = SimpleNamespace(post_quit=lambda status: calls.append(("quit", status)))
    app = SimpleNamespace(close=lambda **kwargs: calls.append(("close", kwargs)))
    monkeypatch.setitem(sys.modules, "omni.kit.app", SimpleNamespace(get_app=lambda: kit))
    monkeypatch.setitem(sys.modules, "isaacsim", SimpleNamespace(SimulationApp=lambda config: app))
    monkeypatch.setattr(sys, "argv", ["cooperative_box.py", "--scene", str(scene), "--output", str(output)])
    monkeypatch.setattr(cooperative_box, "run_trial", lambda args, report: report.update(error="Dock occupied"))
    assert cooperative_box.main() == 1
    assert calls == [("quit", 1), ("close", {"wait_for_replicator": False})]
    assert json.loads((output / "report.json").read_text())["status"] == "incomplete"
