import numpy as np
import pytest

from fighting_fire_together.env import BURNING, HEALTHY, STILL, make_env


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


def test_suppression_credit_pays_only_for_fire_no_teammate_covers():
    env = make(fire_stage="1", agent_coverage=True, suppression_credit=1.0)
    try:
        env.reset(seed=0)
        positions = [(1, 9), (2, 9), (3, 3), (4, 3), (7, 7)]  # Extinguishers 2, 3, 4.
        for i, pos in enumerate(positions):
            env.upstream.agents[i].pos = np.asarray(pos)
        # Squares: 2 covers x 2-4, 3 covers x 3-5 (both y 2-4), 4 covers x 6-8, y 6-8.
        burning = {(4, 2), (2, 4), (5, 3), (5, 4), (7, 8)}  # shared; 2; 3; 3; 4
        for tree in env.upstream.unburnt_trees:
            x, y = map(int, tree.pos)
            env._set_tree_state(x, y, BURNING if (x, y) in burning else HEALTHY)
        env.upstream.trees_on_fire = len(burning)
        assert env.unique_suppression(env.tree_states()).tolist() == [1, 2, 1]
        with pytest.raises(ValueError, match="agent_coverage"):
            make(fire_stage="1", suppression_credit=1.0)
        # The credit reaches the rewards; the shared tile earns neither 2 nor 3 anything extra.
        plain = make(fire_stage="1", agent_coverage=True)
        rewards = {}
        for name, e in (("credit", env), ("plain", plain)):
            if name == "plain":
                e.reset(seed=0)
                for i, pos in enumerate(positions):
                    e.upstream.agents[i].pos = np.asarray(pos)
                for tree in e.upstream.unburnt_trees:
                    x, y = map(int, tree.pos)
                    e._set_tree_state(x, y, BURNING if (x, y) in burning else HEALTHY)
                e.upstream.trees_on_fire = len(burning)
            moves = {str(i): STILL for i in range(e.agent_count)}
            _, rewards[name], *_ = e.step(e.joint_action(moves))
        plain.close()
        gained = {k: rewards["credit"][k] - rewards["plain"][k] for k in rewards["plain"]}
        assert gained == {"0": 0.0, "1": 0.0, "2": 1.0, "3": 2.0, "4": 1.0}
    finally:
        env.close()
