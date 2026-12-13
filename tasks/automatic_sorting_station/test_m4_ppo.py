import torch
from m4_ppo import (
    PolicyInput,
    PPOBatch,
    PPOConfig,
    PPOTrainer,
    Transition,
    advantages,
    squashed_log_prob,
)


def test_advantages_use_time_limit_bootstrap_without_leaking_across_resets():
    reward = torch.tensor([[1.0, 1.0], [8.0, 8.0]])
    value = torch.tensor([[2.0, 2.0], [4.0, 4.0]])
    next_value = torch.tensor([[6.0, 6.0], [0.0, 0.0]])
    terminated = torch.tensor([[True, False], [True, True]])
    truncated = torch.tensor([[False, True], [False, False]])

    result = advantages(reward, value, next_value, terminated, truncated, 0.5, 0.9)

    torch.testing.assert_close(result, torch.tensor([[-1.0, 2.0], [4.0, 4.0]]))


def test_live_batch_contract_and_frozen_actor_round_trip(tmp_path):
    class TwoLanes:
        def __init__(self):
            observation = PolicyInput(torch.rand(2, 8, 64, 64), torch.zeros(2, 4, 21), torch.zeros(2, 2))
            self.batch = PPOBatch(observation, torch.zeros(2, 3))
            self.reset_count = 0

        def step(self, actions):
            assert actions.abs().max() <= 1.0
            self.batch.privileged.add_(1.0)
            return Transition(self.batch, actions[:, 1], torch.tensor([True, False]), torch.tensor([False, True]))

        def reset_done(self, done):
            assert done.all()
            self.batch.privileged.zero_()
            self.reset_count += 1
            return self.batch

    env = TwoLanes()
    trainer = PPOTrainer(3, "cpu", PPOConfig(epochs=2, minibatch_size=4), seed=37)
    torch.testing.assert_close(trainer.actor(*env.batch.observation), torch.zeros(2, 5))
    current, rollout = trainer.collect(env, env.batch, 2)
    assert env.reset_count == 2
    assert (rollout.batch.privileged == 0).all()
    assert trainer.update(rollout)["transitions"] == 4
    expected = trainer.actor(*current.observation).detach()
    assert (expected != 0).any()

    trainer.save(tmp_path / "checkpoint.pt")
    restored = PPOTrainer.load(tmp_path / "checkpoint.pt", "cpu")
    assert restored.updates == 1
    assert torch.equal(restored.generator.get_state(), trainer.generator.get_state())
    restored.export_actor(tmp_path / "actor.pt")
    actor = torch.jit.load(tmp_path / "actor.pt")
    torch.testing.assert_close(actor(*current.observation), expected)
    assert not list(actor.parameters())


def test_single_terminal_reward_changes_the_sampled_action_likelihood():
    observations = PolicyInput(torch.zeros(1, 8, 32, 32), torch.zeros(1, 4, 21), torch.zeros(1, 2))
    batch = PPOBatch(observations, torch.zeros(1, 3))

    class Terminal:
        def __init__(self, reward):
            self.reward = torch.tensor([reward])

        def step(self, actions):
            return Transition(batch, self.reward, torch.tensor([True]), torch.tensor([False]))

        def reset_done(self, done):
            assert done.all()
            return batch

    config = PPOConfig(epochs=1, entropy_weight=0.0)
    for reward in (1.0, -1.0):
        trainer = PPOTrainer(3, "cpu", config, seed=113)
        _, rollout = trainer.collect(Terminal(reward), batch, 1)
        trainer.update(rollout)
        with torch.no_grad():
            mean, log_std = trainer.policy.distribution(observations)
            updated = squashed_log_prob(rollout.latent[0], mean, log_std)
        assert ((updated - rollout.log_prob[0]) * reward).item() > 0.0


def test_heatmap_readout_adapts_and_resumes_a_schema_one_actor(tmp_path):
    images = torch.zeros(2, 8, 32, 32)
    images[0, 7, 8:16, :8] = 1.0
    images[1, 7, 8:16, 24:] = 1.0
    observations = PolicyInput(images, torch.zeros(2, 4, 21), torch.zeros(2, 2))
    batch = PPOBatch(observations, torch.zeros(2, 3))

    class Terminal:
        def step(self, actions):
            return Transition(
                batch, actions[:, 0] * torch.tensor([-1.0, 1.0]),
                torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool),
            )

        def reset_done(self, done):
            return batch

    env = Terminal()
    trainer = PPOTrainer(3, "cpu", PPOConfig(epochs=1, entropy_weight=0.0), seed=7)
    _, rollout = trainer.collect(env, batch, 1)
    trainer.update(rollout)
    before = trainer.actor(*observations).detach()
    expected_moment = trainer.optimizer.state[trainer.actor.head[-1].weight]["exp_avg"].clone()

    path = tmp_path / "legacy.pt"
    trainer.save(path)
    legacy = torch.load(path, weights_only=True)
    legacy["schema"] = 1
    del legacy["heatmap_readout_only"]
    torch.save(legacy, path)
    loaded = PPOTrainer.load(path, "cpu")
    loaded.enable_heatmap_readout_only()
    loaded.enable_heatmap_readout_only()
    assert len(loaded.optimizer.param_groups) == 2
    assert loaded.optimizer.param_groups[1]["lr"] == 10 * loaded.config.learning_rate
    assert not loaded.policy.log_std.requires_grad and all(
        parameter.requires_grad for parameter in loaded.policy.critic.parameters()
    )
    torch.testing.assert_close(loaded.actor(*observations), before, rtol=0, atol=0)
    trunk = loaded.actor.head[-1].weight
    _, rollout = loaded.collect(env, batch, 1)
    loaded.update(rollout)
    torch.testing.assert_close(trunk, trainer.actor.head[-1].weight, rtol=0, atol=0)
    torch.testing.assert_close(loaded.optimizer.state[trunk]["exp_avg"], expected_moment, rtol=0, atol=0)
    after = loaded.actor(*observations).detach()
    torch.testing.assert_close(after[:, 1:], before[:, 1:], rtol=0, atol=0)
    assert not torch.equal(after[:, 0], before[:, 0])

    path = tmp_path / "adapted.pt"
    loaded.save(path)
    assert torch.load(path, weights_only=True)["schema"] == 2
    restored = PPOTrainer.load(path, "cpu")
    restored.export_actor(tmp_path / "adapted_actor.pt")
    portable = torch.jit.load(tmp_path / "adapted_actor.pt")
    torch.testing.assert_close(portable(*observations), after)
    assert not list(portable.parameters())
    assert not restored.actor.head[-1].weight.requires_grad
    moment = loaded.optimizer.state[loaded.actor.heatmap_readout.weight]["exp_avg"]
    resumed_moment = restored.optimizer.state[restored.actor.heatmap_readout.weight]["exp_avg"]
    torch.testing.assert_close(resumed_moment, moment, rtol=0, atol=0)
    for candidate in (loaded, restored):
        _, rollout = candidate.collect(env, batch, 1)
        candidate.update(rollout)
    torch.testing.assert_close(restored.actor(*observations), loaded.actor(*observations), rtol=0, atol=0)
