"""CPU checks for placement shaping, resumed Adam and training split isolation."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from m4_chain_train import (
    ChainTraining,
    clearance_potential,
    clearance_training_profile,
    episode,
)
from m4_ppo import PolicyInput


def test_projected_clearance_balances_release_shift_and_measured_tilt():
    upper = np.full(2, 0.0060475)
    drift = np.array([-0.0001, 0.0])

    def score(x, tilt=0):
        return clearance_potential(np.array([x, 0, -0.0266]), np.array([tilt, 0, 1.0]),
                                   -upper, upper, 0.0059, drift)

    centered = score(0)
    balanced = score(0.00005)
    assert balanced > centered > 0
    assert score(0.0001) == pytest.approx(centered)
    assert score(-0.0000475) == pytest.approx(0)
    assert score(-0.00006) < 0 and score(0.00016) < 0
    assert score(0.00005, tilt=0.005) < 0


def test_placement_updates_only_flange_y_and_preserves_terminal_verdict(tmp_path):
    torch.manual_seed(17)
    inputs = PolicyInput(torch.rand(1, 8, 64, 64), torch.zeros(1, 4, 21), torch.zeros(1, 2))
    features = torch.rand(1, 12)
    chain = ChainTraining(("place",), {"place": None}, "cpu", 7)
    chain.decide("place", inputs, features, torch.tensor([0.]))
    chain.finish(True, tmp_path)
    trainer = chain.trainers["place"]
    trainer.enable_heatmap_readout_only()
    trainer.save(tmp_path / "readout.pt")
    chain = ChainTraining(("place",), {"place": tmp_path / "readout.pt"}, "cpu", 9)
    chain.adapt_placement_y()
    for potential in (0.5, 0.75):
        chain.decide("place", inputs, features, torch.tensor([potential]))
    for placed, outcome in ((False, -1.), (True, 1.)):
        rollout = episode(chain.records["place"], placed)
        torch.testing.assert_close(rollout.reward, torch.tensor([[0.25], [outcome]]))
        assert rollout.terminated[:, 0].tolist() == [False, True]
    output = tmp_path / "updated"
    output.mkdir()
    result = chain.finish(False, output)["place"]
    assert result["updated_actor_output"] == "flange_y" and not result["heatmap_readout_only"]
    assert result["optimization"]["transitions"] == 3
    before = trainer.actor(*inputs)
    after = torch.jit.load(output / "m4_place_candidate.pt")(*inputs)
    assert before[0, 1] != after[0, 1]
    torch.testing.assert_close(before[:, [0, 2, 3, 4]], after[:, [0, 2, 3, 4]], rtol=0, atol=0)
    restored = ChainTraining(("place",), {"place": output / "m4_place_checkpoint.pt"}, "cpu", 9)
    restored.adapt_placement_y()
    torch.testing.assert_close(restored.trainers["place"].actor(*inputs), after)


def test_clearance_training_rejects_sealed_input_before_opening_receipt(tmp_path):
    from m4_curriculum import digest

    plan = tmp_path / "schedule.json"
    plan.write_text(json.dumps({"schema": "m4_schedule_v1", "kind": "evaluation", "split": "sealed",
                                "cases": [], "schedule_sha256": digest([])}))
    options = SimpleNamespace(m4_place_clearance_from=(plan, tmp_path / "case_result.json"))
    with pytest.raises(ValueError, match="development stock"):
        clearance_training_profile(SimpleNamespace(), options)
