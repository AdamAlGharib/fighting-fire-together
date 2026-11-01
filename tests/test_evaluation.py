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
