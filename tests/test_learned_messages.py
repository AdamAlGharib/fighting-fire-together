import numpy as np
import pytest
import torch

from fighting_fire_together.curriculum import Stage
from fighting_fire_together.env import MESSAGE_VOCABULARY, NO_SYMBOL, STILL, FightingFireTogetherEnv
from fighting_fire_together.mappo import MAPPO
from fighting_fire_together.policies import LearnedPolicy
from fighting_fire_together.ppo import PPOConfig, encode_observations
from fighting_fire_together.training import load_checkpoint, train


def test_symbols_arrive_next_step_and_zero_is_a_valid_report():
    env = FightingFireTogetherEnv(
        size=9, learned_messages=True, scout_count=2, extinguisher_count=2, fire_stage="1"
    )
    try:
        observations, _ = env.reset(seed=7)
        moves = {key: STILL for key in observations}
        with pytest.raises(ValueError, match="symbol from 0 to 4"):
            env.step(env.joint_action(moves, {"0": NO_SYMBOL, "1": 0}))

        action = env.joint_action(moves, {"0": 0, "1": 4})
        before = encode_observations(env, observations)
        np.testing.assert_array_equal(observations["2"]["messages"], [NO_SYMBOL, NO_SYMBOL])
        observations, *_ = env.step(action)
        assert env.observation_space.contains(observations)
        np.testing.assert_array_equal(observations["0"]["messages"], [NO_SYMBOL, NO_SYMBOL])
        after = encode_observations(env, observations)
        for receiver in ("2", "3"):
            obs = observations[receiver]
            np.testing.assert_array_equal(obs["messages"], [0, 4])
            start = obs["map"].size + obs["buildings"].size
            end = start + 2 * MESSAGE_VOCABULARY
            torch.testing.assert_close(before[receiver][start:end], torch.zeros(10))
            torch.testing.assert_close(
                after[receiver][start:end], torch.tensor([1., 0, 0, 0, 0, 0, 0, 0, 0, 1])
            )
        reset, _ = env.reset(seed=8)
        np.testing.assert_array_equal(reset["2"]["messages"], [NO_SYMBOL, NO_SYMBOL])
    finally:
        env.close()


def test_mappo_trains_symbol_logits_and_reloads_symbol_policy(tmp_path, monkeypatch):
    original_update = MAPPO.update
    symbol_weights_changed = []

    def record_update(learner, rollout):
        weights = learner.actors["0"].network[-1].weight[-MESSAGE_VOCABULARY:]
        before = weights.detach().clone()
        stats = original_update(learner, rollout)
        symbol_weights_changed.append(not torch.equal(weights.detach(), before))
        return stats

    monkeypatch.setattr(MAPPO, "update", record_update)
    _, log = train(
        "mappo",
        curriculum=[Stage("1", 0.03, 48)],
        output=tmp_path,
        rollout_steps=16,
        ppo=PPOConfig(entropy_coef=0.0),
        eval_episodes=1,
        size=9,
        max_steps=16,
        learned_messages=True,
    )
    assert any(symbol_weights_changed)
    assert log["evaluations"]
    learner, saved = load_checkpoint(tmp_path / "model.pt")
    assert saved["protocol"] == "learned_symbols_v1"

    env = FightingFireTogetherEnv(**saved["env_config"])
    try:
        observations, _ = env.reset(seed=15)
        policy = LearnedPolicy(learner)
        # Force scout 0 to broadcast 4, independently of the sampled/greedy move.
        with torch.no_grad():
            output = learner.actors["0"].network[-1]
            output.weight[-MESSAGE_VOCABULARY:].zero_()
            output.bias[-MESSAGE_VOCABULARY:] = torch.arange(MESSAGE_VOCABULARY)
        action = policy.joint_action(env, observations)
        assert action["messages"]["0"] == 4
        assert observations["0"]["action_mask"][action["moves"]["0"]]
        assert env.action_space.contains(action)
        observations, *_ = env.step(action)
        assert observations[str(env.scout_count)]["messages"][0] == 4
    finally:
        env.close()
