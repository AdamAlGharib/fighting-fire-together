import numpy as np
import pytest

from fighting_fire_together.env import FightingFireTogetherEnv


def make_env(**kwargs):
    # Stage 1: one fixed ignition, so the starting state is deterministic.
    return FightingFireTogetherEnv(size=11, fire_stage="1", **kwargs)


def place_extinguishers(env, positions):
    for i, pos in zip(range(env.scout_count, env.agent_count), positions, strict=True):
        env.upstream.agents[i].pos = np.asarray(pos)


def still_action(env):
    action = {"moves": {str(i): env.upstream.actions.STILL for i in range(env.agent_count)}}
    if env.communication_enabled:
        action["messages"] = env.hand_coded_messages()
    return action


def test_coverage_loss_counts_moves_to_bring_target_into_3x3():
    env = make_env()
    try:
        env.reset(seed=0)
        env.coverage_targets = lambda: [(5, 5)]
        place_extinguishers(env, [(5, 6), (1, 1), (9, 9)])
        assert env.coverage_loss() == 0.0  # Adjacent target is already suppressible.
        place_extinguishers(env, [(8, 5), (1, 1), (1, 9)])
        assert env.coverage_loss() == 2.0  # Two moves west puts (5, 5) in range.
    finally:
        env.close()


def test_coverage_loss_uses_only_the_closest_extinguisher():
    env = make_env()
    try:
        env.reset(seed=0)
        env.coverage_targets = lambda: [(2, 2), (8, 8)]
        place_extinguishers(env, [(2, 2), (2, 3), (2, 4)])
        clustered = env.coverage_loss()
        place_extinguishers(env, [(2, 2), (8, 8), (2, 4)])
        spread = env.coverage_loss()
        assert clustered == 8.0  # (8, 8) is 5 + 3 moves from the agent at (2, 4).
        assert spread == 0.0
    finally:
        env.close()


def test_coverage_loss_ignores_scouts():
    env = make_env()
    try:
        env.reset(seed=0)
        env.coverage_targets = lambda: [(5, 5)]
        place_extinguishers(env, [(1, 1), (1, 1), (1, 1)])
        before = env.coverage_loss()
        env.upstream.agents[0].pos = np.asarray((5, 5))
        assert env.coverage_loss() == before
    finally:
        env.close()


def test_zero_weight_keeps_reward_equal_to_task_reward():
    env = make_env(coverage_weight=0.0)
    try:
        env.reset(seed=0)
        _, rewards, _, _, infos = env.step(still_action(env))
        assert infos["0"]["coverage_shaping"] == 0.0
        assert rewards["0"] == pytest.approx(infos["0"]["task_reward"])
    finally:
        env.close()


def test_shaping_is_weighted_potential_difference():
    weight, gamma = 0.5, 0.9
    env = make_env(coverage_weight=weight, shaping_gamma=gamma)
    try:
        _, info = env.reset(seed=0)
        before = info["coverage_loss"]
        assert before > 0  # Agents start in the top row, away from the fixed ignition.
        _, rewards, terminated, _, infos = env.step(still_action(env))
        after = infos["0"]["coverage_loss"]
        expected = weight * (before - gamma * after)
        assert infos["0"]["coverage_shaping"] == pytest.approx(expected)
        # Coverage shaping goes to extinguishers only; scouts get the task reward.
        extinguisher = str(env.scout_count)
        assert rewards[extinguisher] == pytest.approx(infos["0"]["task_reward"] + expected)
        assert rewards["0"] == pytest.approx(infos["0"]["task_reward"])
        if terminated:
            assert after == 0.0
    finally:
        env.close()


def test_negative_coverage_weight_is_rejected():
    with pytest.raises(ValueError):
        FightingFireTogetherEnv(coverage_weight=-1.0)


def test_agent_coverage_credits_only_the_extinguisher_that_closes_in():
    from fighting_fire_together.env import WEST

    weight, gamma = 0.5, 0.9
    env = make_env(coverage_weight=weight, shaping_gamma=gamma, agent_coverage=True)
    try:
        env.reset(seed=0)
        env.coverage_targets = lambda: [(5, 5)]
        place_extinguishers(env, [(8, 5), (1, 1), (1, 9)])  # 2, 6 and 6 moves away.
        env._coverage_loss = env.coverage_loss()
        env._coverage_without = env.coverage_loss_without()
        action = still_action(env)
        action["moves"][str(env.scout_count)] = WEST  # Only the closest one moves in.
        _, rewards, _, _, infos = env.step(action)
        task = infos["0"]["task_reward"]
        shaping = [rewards[str(i)] - task for i in range(env.scout_count, env.agent_count)]
        # Its own coverage (loss without it minus loss with it) grows from 6-2 to 6-1.
        assert shaping[0] == pytest.approx(weight * (gamma * 5 - 4))
        assert shaping[1:] == pytest.approx([0.0, 0.0])  # Not closest: no credit either way.
        groups = env.reward_groups()
        assert groups["scouts"] == list(range(env.scout_count))
        assert len(groups) == 1 + env.extinguisher_count
    finally:
        env.close()


def test_team_coverage_keeps_one_reward_per_role():
    env = make_env(coverage_weight=0.5)
    try:
        assert set(env.reward_groups()) == {"scouts", "extinguishers"}
    finally:
        env.close()
