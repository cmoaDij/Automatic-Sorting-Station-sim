"""Reconstruct measured public inputs and fail closed on incomplete observation sequences."""

import json

import numpy as np
import pytest
import torch
from m2_layout import PROJECT
from m4_wrist_replay import WristReplay
from station_geometry import MotionError

M4 = PROJECT / "MyResults/M4"
CAPTURE = M4 / "development/wrist_replay_20261212/full"
BUNDLE = M4 / "validation/transfer_20261212/offline"


@pytest.fixture
def policy():
    return WristReplay(BUNDLE)


def test_registered_rgb_matches_live_commands(policy):
    with np.load(CAPTURE / "wrist/survey.npz") as survey:
        assert policy.register(survey) <= policy.rms_limit
    recorded = (CAPTURE / "m4_actions.jsonl").read_text().splitlines()
    actions = [json.loads(line) for line in recorded]
    for skill, address in (("pick", "A/F5"), ("place", "A/G5")):
        expected = next(row for row in actions if row["phase"] == skill)
        with np.load(CAPTURE / f"wrist/frame_{expected['physics_step']:09d}.npz") as frame:
            actual = policy.step(frame)
        assert actual["visible"] == expected["visible"] and actual["address"] == address
        # Compare normalized outputs at the observed CPU/CUDA numerical resolution.
        torch.testing.assert_close(torch.tensor(actual["gated_action"]), torch.tensor(expected["gated_action"]),
                                   atol=3e-5, rtol=0)


def test_survey_and_tick_checks(policy):
    with np.load(CAPTURE / "wrist/survey.npz") as survey:
        with pytest.raises(MotionError, match="center ID 4"):
            policy.register(dict(survey) | {"rgb": np.zeros_like(survey["rgb"])})
        policy.register(survey)
    with np.load(min((CAPTURE / "wrist").glob("frame_*.npz"))) as frame:
        policy.step(frame)
        with pytest.raises(ValueError, match="increase"):
            policy.step(frame)
        with pytest.raises(ValueError, match="Missing decision"):
            policy.step(dict(frame) | {"physics_step": int(frame["physics_step"]) + 32})


def test_nominal_command_preview(policy):
    with np.load(CAPTURE / "wrist/survey.npz") as survey:
        policy.register(survey)
    with np.load(min((CAPTURE / "wrist").glob("frame_*.npz"))) as saved:
        frame = dict(saved)
    live = json.loads((CAPTURE / "m4_actions.jsonl").read_text().splitlines()[0])
    assert live["phase"] == "pick" and not live["guard_rejection"]
    width = np.array([.007, .0084]) - json.loads((BUNDLE / "calibration.json").read_bytes())["gripper_closed_pad_gap_m"]
    nominal = np.r_[live["q_nominal_rad"], width[1]]
    with pytest.raises(ValueError, match="nominal command fields"):
        policy.step(frame | {"nominal_rad_m": nominal})
    command = dict(nominal_rad_m=nominal, jaw_bounds_m=width, adjust_jaw=np.asarray(True))
    output = policy.step(frame | command)["before_collision_check"]
    torch.testing.assert_close(torch.tensor(output["q_rad"]), torch.tensor(live["q_sent_rad"]))
    assert output["jaw_m"] == pytest.approx(live["jaw_sent_m"])
    nominal[0] = 6.
    with pytest.raises(ValueError, match="joint limits"):
        policy._preview(command)
    with pytest.raises(ValueError, match="nominal command fields"):
        policy.step(frame | {"physics_step": int(frame["physics_step"]) + 16})
