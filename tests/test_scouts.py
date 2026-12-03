"""Scouts that keep searching: always moving, and a correct stale map (scout-search, report notes 4.16)."""

import numpy as np

from fighting_fire_together.env import STILL, make_env


def make(**options):
    return make_env(size=15, fire_stage="3", alpha=0.0, random_spawn=True, **options)


def test_scouts_always_move_masks_still_for_scouts_only():
    env = make(scouts_always_move=True)
    try:
        env.reset(seed=0)
        for i in range(env.agent_count):
            mask = env.action_mask(i)
            if i < env.scout_count:
                assert mask[STILL] == 0 and mask[1:].any()
            else:
                assert mask[STILL] == 1
        env.upstream.agents[0].pos = np.asarray((1, 1))  # Corner: two moves left, still no STILL.
        assert env.action_mask(0).tolist() == [0, 0, 1, 1, 0]
    finally:
        env.close()


def test_stale_map_matches_the_last_seen_record_every_step():
    """Scouts' staleness input = min(steps since a cell was last seen / stale_after, 1); never seen = 1."""
    from fighting_fire_together.policies import RandomPolicy

    env = make_env(size=15, fire_stage="2", alpha=0.05, random_spawn=True, max_steps=40, stale_after=5)
    try:
        observations, _ = env.reset(seed=0)
        env.action_space.seed(0)
        inner = slice(1, env.size - 1)
        for _ in range(40):
            age = np.where(env._last_seen < 0, env.stale_after, env.upstream.step_count - env._last_seen)
            expected = np.minimum(age / env.stale_after, 1.0)[inner, inner].ravel()
            for i in range(env.scout_count):
                assert np.allclose(observations[str(i)]["memory"][expected.size:], expected)
            action = env.joint_action(RandomPolicy().moves(env, observations))
            observations, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
    finally:
        env.close()
