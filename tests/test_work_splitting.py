"""Random multi-fire stages used by the work-splitting curriculum (report notes 4.15)."""

import numpy as np
import pytest

from fighting_fire_together.env import BURNING, make_env


def make(**options):
    return make_env(size=11, alpha=0.0, random_spawn=True, **options)


@pytest.mark.parametrize(("stage", "fires"), [("random", 1), ("random2", 2), ("random3", 3)])
def test_random_stages_light_that_many_fires_away_from_agents_and_buildings(stage, fires):
    env = make(fire_stage=stage)
    try:
        for seed in range(5):
            env.reset(seed=seed)
            burning = {tuple(c) for c in np.argwhere(env.tree_states() == BURNING)[:, ::-1]}
            assert len(burning) == fires == env.upstream.trees_on_fire
            agents = {env.agent_position(i) for i in range(env.agent_count)}
            assert not burning & agents and not burning & env.building_positions
    finally:
        env.close()


def test_random_stage_ignitions_are_unchanged():
    """"random" draws once from the reset RNG, as before randomN existed (seeds reproduce)."""
    env = make(fire_stage="random")
    try:
        env.reset(seed=3)
        burning = np.argwhere(env.tree_states() == BURNING)
        env.reset(seed=3)
        assert np.array_equal(burning, np.argwhere(env.tree_states() == BURNING))
    finally:
        env.close()
