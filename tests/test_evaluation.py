from argparse import Namespace

import numpy as np

from fighting_fire_together.env import FightingFireTogetherEnv
from fighting_fire_together.evaluation import make_environment, run_episode
from fighting_fire_together.policies import GreedyPolicy, RandomPolicy


def test_greedy_policy_returns_valid_modified_action():
    env = FightingFireTogetherEnv(size=9, max_steps=5)
    try:
        observations, _ = env.reset(seed=3)
        action = GreedyPolicy(seed=3).act(observations, env.action_space, env)
        assert env.action_space.contains(action)
    finally:
        env.close()


def test_disabled_communication_does_not_reach_extinguishers():
    env = FightingFireTogetherEnv(size=9, max_steps=5, communication_enabled=False)
    try:
        observations, _ = env.reset(seed=3)
        action = {
            "moves": {str(i): 0 for i in range(env.agent_count)},
            "messages": {"0": 3},
        }
        observations, _, _, _, _ = env.step(action)
        np.testing.assert_array_equal(observations["1"]["messages"], [0])
    finally:
        env.close()


def test_enabled_communication_reaches_extinguishers_after_step():
    env = FightingFireTogetherEnv(size=9, max_steps=5, communication_enabled=True)
    try:
        env.reset(seed=3)
        action = {
            "moves": {str(i): 0 for i in range(env.agent_count)},
            "messages": {"0": 3},
        }
        observations, _, _, _, _ = env.step(action)
        np.testing.assert_array_equal(observations["1"]["messages"], [3])
    finally:
        env.close()


def test_same_seed_replays_same_upstream_episode_metrics():
    episodes = []
    for _ in range(2):
        env = make_environment(
            Namespace(
                environment="upstream",
                size=9,
                max_steps=8,
                alpha=0.15,
                beta=0.99,
                agents=2,
            )
        )
        try:
            episode = run_episode(env, RandomPolicy(), seed=17)
            episodes.append(episode)
        finally:
            env.close()
    assert episodes[0] == episodes[1]


def test_same_seed_replays_same_modified_episode_metrics():
    episodes = []
    for _ in range(2):
        env = FightingFireTogetherEnv(size=9, max_steps=8, communication_enabled=False)
        try:
            episode = run_episode(env, GreedyPolicy(seed=17), seed=17)
            episodes.append(episode)
        finally:
            env.close()
    assert episodes[0] == episodes[1]


def test_greedy_does_not_take_wrapped_shortcut_through_boundary():
    from gym_multigrid.core.agent import WildfireActions

    policy = GreedyPolicy()
    for fire_col, wall_col, expected in (
        (14, 15, WildfireActions.EAST),  # Agent x=1, fire x=15.
        (2, 1, WildfireActions.WEST),   # Agent x=15, fire x=1.
    ):
        walls = np.zeros((16, 16), dtype=np.float32)
        walls[:, wall_col] = 1
        assert policy._direction_to_nearest_fire(
            np.array([[0, fire_col]]), 16, walls
        ) == expected


def test_greedy_uses_wrapped_direction_when_no_wall_blocks_it():
    from gym_multigrid.core.agent import WildfireActions

    walls = np.zeros((16, 16), dtype=np.float32)
    assert GreedyPolicy()._direction_to_nearest_fire(
        np.array([[0, 15]]), 16, walls
    ) == WildfireActions.WEST


def test_continuing_observation_reflects_suppressed_fire():
    env = FightingFireTogetherEnv(size=9, max_steps=5, alpha=0, beta=1)
    try:
        env.reset(seed=3)
        position = tuple(map(int, env.upstream.agents[1].pos))
        fires = {position, (5, 5)}
        for tree in env.upstream.unburnt_trees:
            tree.state = int(tuple(map(int, tree.pos)) in fires)
        env.upstream.trees_on_fire = len(fires)
        action = {
            "moves": {str(i): 0 for i in range(env.agent_count)},
            "messages": {"0": 0},
        }

        observations, _, terminated, truncated, _ = env.step(action)

        assert not terminated
        assert not truncated
        assert env.upstream.trees_on_fire == 1
        layers = observations["1"]["map"][:-1].reshape(
            env.upstream.obs_depth, env._map_side, env._map_side
        )
        assert layers[0, 0, 0] == 1  # Suppressed tree is healthy.
        assert layers[1, 0, 0] == 0  # It must no longer appear to burn.
    finally:
        env.close()
