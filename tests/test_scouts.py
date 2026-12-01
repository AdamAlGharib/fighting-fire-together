"""Scouts that keep searching: always moving (scout-search, report notes 4.16)."""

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
