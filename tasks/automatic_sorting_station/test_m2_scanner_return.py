"""Verify the checked scanner corridor for a pickup near the wrist travel limit."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
from m2_sort import scanner_return_index


def test_vertical_exit_keeps_the_highest_position_over_the_source():
    def flange(xyz):
        pose = np.eye(4)
        pose[:3, 3] = xyz
        return pose

    outbound = np.array([[0, 0, 1.04], [0, 0, 1.06], [0.02, 0, 1.07]])
    assert scanner_return_index(SimpleNamespace(flange=flange), {}, outbound, None, "A/G5") == 1


def test_oblique_exit_reverses_only_the_checked_shared_corridor(tmp_path):
    source, reference, scene = (tmp_path / name for name in ("source.json", "reference.json", "station.usda"))
    source.write_text(json.dumps([{"return_path": [[0], [1]]}]))
    reference.write_text(json.dumps([{"return_path": [[7], [3], [4], [5]],
                                      "observation_moves": [{"phase": "scanner_entry", "stop": 3}]}]))
    scene.write_text("fixture")
    plan = {
        "rack": "A", "slot": "D3",
        "return_path": [[0], [1], [2], [3], [4], [5], [4], [3]],
        "sort_qualification": {
            "status": "cad_route_verified", "destination": "A/G5", "source": "A/D3",
            "scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
            "reference_route": str(reference), "rack_clearance_index": 3,
            "scanner_departure": {"route": str(source), "route_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                                  "end": 1, "reference_clearance_index": 1},
        },
    }
    outbound = np.array(plan["return_path"][:6])
    assert scanner_return_index(None, plan, outbound, scene, "A/G5") == 3
    with pytest.raises(ValueError, match="reverse corridor"):
        scanner_return_index(None, plan, outbound, scene, "A/G6")
    for step in (1, 2, 3, 7):
        edited = [q.copy() for q in plan["return_path"]]
        edited[step][0] += 1
        with pytest.raises(ValueError, match="reverse corridor"):
            scanner_return_index(None, plan | {"return_path": edited}, np.array(edited[:6]), scene, "A/G5")
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="reverse corridor"):
        scanner_return_index(None, plan, outbound, scene, "A/G5")
