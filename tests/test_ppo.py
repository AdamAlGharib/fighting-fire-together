import pytest
import torch

from fighting_fire_together.env import FightingFireTogetherEnv
from fighting_fire_together.ippo import IPPO
from fighting_fire_together.mappo import MAPPO
from fighting_fire_together.ppo import PPOConfig, PPOLearner, ValueNorm, encode_observations, gae


def make_learner(learner_cls):
    env = FightingFireTogetherEnv(size=9, fire_stage="1")
    try:
        observations, _ = env.reset(seed=0)
        states = encode_observations(env, observations)
        return learner_cls(env, states, PPOConfig()), states
    finally:
        env.close()


def test_gae_masks_terminal_bootstrap_and_episode_boundaries():
    rewards = torch.tensor([1.0, 1.0, 1.0])
    values = torch.zeros(3)
    next_values = torch.tensor([10.0, 10.0, 10.0])
    terminated = torch.tensor([0.0, 1.0, 0.0])
    ends = torch.tensor([0.0, 1.0, 0.0])
    advantage, returns = gae(rewards, values, next_values, terminated, ends, 0.5, 1.0)
    assert advantage[2] == pytest.approx(1 + 0.5 * 10)  # Continues: bootstraps.
    assert advantage[1] == pytest.approx(1.0)  # Terminal: no bootstrap, no carry.
    assert advantage[0] == pytest.approx(1 + 0.5 * 10 + 0.5 * 1.0)
    torch.testing.assert_close(returns, advantage + values)


def test_value_norm_round_trips_and_tracks_statistics():
    norm = ValueNorm()
    data = torch.tensor([-300.0, -200.0, -100.0])
    norm.update(data)
    assert norm.mean.item() == pytest.approx(-200.0, rel=1e-3)
    torch.testing.assert_close(norm.denormalize(norm.normalize(data)), data)


def test_encoding_includes_own_position_from_the_observation():
    env = FightingFireTogetherEnv(size=9, fire_stage="1")
    try:
        observations, _ = env.reset(seed=0)
        states = encode_observations(env, observations)
        x, y = env.agent_position(0)
        assert states["0"][-7:-5].tolist() == pytest.approx([x / 8, y / 8])  # Mask is last.
    finally:
        env.close()


def test_ippo_has_one_local_critic_per_agent():
    learner, states = make_learner(IPPO)
    assert set(learner.critics) == set(learner.agent_keys)
    for key in learner.agent_keys:
        assert learner.critic_of[key] == key
        torch.testing.assert_close(learner.critic_input(states, key), states[key])


def test_mappo_has_one_centralized_critic_per_role():
    learner, states = make_learner(MAPPO)
    assert learner.groups == {
        "scouts": learner.scout_keys,
        "extinguishers": learner.extinguisher_keys,
    }
    expected = sum(len(state) for state in states.values())
    for name in learner.critics:
        assert learner.critic_input(states, name).numel() == expected


def test_critic_rewards_follow_roles():
    learner, _ = make_learner(MAPPO)
    rewards = {k: (1.0 if k in learner.scout_keys else 2.0) for k in learner.agent_keys}
    assert {n: r.item() for n, r in learner.critic_rewards(rewards).items()} == {
        "scouts": 1.0,
        "extinguishers": 2.0,
    }
    rewards[learner.extinguisher_keys[0]] = 5.0
    with pytest.raises(ValueError):
        learner.critic_rewards(rewards)


def test_algorithms_differ_only_in_critic_layout():
    shared = {name for name, value in vars(PPOLearner).items() if callable(value)}
    from fighting_fire_together.mappo_global import MAPPOGlobalState

    for learner_cls in (IPPO, MAPPO, MAPPOGlobalState):
        overridden = {name for name, value in vars(learner_cls).items() if callable(value)}
        assert overridden == {"critic_groups", "critic_input"}
        assert overridden < shared
    assert PPOLearner.registry == {"ippo": IPPO, "mappo": MAPPO, "mappo_global": MAPPOGlobalState}


def test_actor_never_picks_a_masked_action():
    learner, states = make_learner(MAPPO)
    state = states["0"].clone()
    state[-5:] = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0])  # Only STILL and EAST valid.
    distribution = learner.actors["0"](state)
    assert distribution.probs[[1, 3, 4]].max().item() < 1e-6
    assert int(distribution.probs.argmax()) in (0, 2)


def test_random_policy_respects_action_masks():
    from fighting_fire_together.policies import RandomPolicy

    env = FightingFireTogetherEnv(size=9, fire_stage="1")
    try:
        observations, _ = env.reset(seed=0)
        env.action_space.seed(0)
        for _ in range(30):
            moves = RandomPolicy().moves(env, observations)
            for key, action in moves.items():
                assert observations[key]["action_mask"][action]
            observations, _, terminated, truncated, _ = env.step(env.joint_action(moves))
            if terminated or truncated:
                break
    finally:
        env.close()



def test_reports_are_encoded_relative_to_the_receiver():
    env = FightingFireTogetherEnv(size=9, fire_stage="1")
    try:
        observations, _ = env.reset(seed=0)
        key = str(env.scout_count)  # An extinguisher.
        x, y = env.agent_position(int(key))
        observations[key]["messages"][0] = (1, x + 4, y - 2)
        observations[key]["messages"][1] = (0, 0, 0)
        state = encode_observations(env, {key: observations[key]})[key]
        obs = observations[key]
        start = obs["map"].size + obs["buildings"].size
        encoded = state[start : start + 6].tolist()
        assert encoded == pytest.approx([1, 4 / 8, -2 / 8, 0, 0, 0])
    finally:
        env.close()
