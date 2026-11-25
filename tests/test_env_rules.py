import numpy as np
import pytest

from fighting_fire_together.env import BURNING, FightingFireTogetherEnv


def still_action(env):
    action = {"moves": {str(i): env.upstream.actions.STILL for i in range(env.agent_count)}}
    if env.communication_enabled:
        action["messages"] = env.hand_coded_messages()
    return action


def set_burning(env, positions):
    """Make exactly ``positions`` burn (keeps the upstream fire counter in sync)."""
    for tree in env.upstream.unburnt_trees:
        x, y = map(int, tree.pos)
        env._set_tree_state(x, y, int((x, y) in positions))
    env.upstream.trees_on_fire = len(positions)


def place(env, index, pos):
    env.upstream.agents[index].pos = np.asarray(pos)


def test_defaults_are_two_scouts_and_three_extinguishers():
    env = FightingFireTogetherEnv()
    try:
        assert (env.scout_count, env.extinguisher_count) == (2, 3)
        assert env.alpha == pytest.approx(0.06)
    finally:
        env.close()


def test_building_still_burning_at_timeout_counts_as_lost():
    env = FightingFireTogetherEnv(size=11, max_steps=1, fire_stage="1", alpha=0.0, beta=1.0)
    try:
        env.reset(seed=0)
        building = min(env.building_positions)
        set_burning(env, {building})
        _, _, terminated, truncated, infos = env.step(still_action(env))
        assert truncated and not terminated
        assert infos["0"]["buildings_saved"] == env.building_count - 1
        assert infos["0"]["task_reward"] <= -env.building_loss_penalty
    finally:
        env.close()


def test_burning_building_before_timeout_is_not_yet_lost():
    env = FightingFireTogetherEnv(size=11, max_steps=5, fire_stage="1", alpha=0.0, beta=1.0)
    try:
        env.reset(seed=0)
        set_burning(env, {min(env.building_positions)})
        _, _, _, truncated, infos = env.step(still_action(env))
        assert not truncated
        assert infos["0"]["buildings_saved"] == env.building_count
    finally:
        env.close()


def test_views_do_not_wrap_across_walls():
    env = FightingFireTogetherEnv(size=11, scout_view_radius=2, fire_stage="1")
    try:
        env.reset(seed=0)
        place(env, 0, (1, 1))
        set_burning(env, {(9, 1)})  # Across the west wall if views wrapped.
        assert env.hand_coded_messages()["0"].tolist() == [0, 0, 0]
        assert not env._ego_view(0)[0, -1]  # Slot for offset -1: the wall side.
        set_burning(env, {(3, 2)})
        assert env.hand_coded_messages()["0"].tolist() == [1, 3, 2]
    finally:
        env.close()


def test_scouts_are_rewarded_for_stale_cells_and_new_fires():
    env = FightingFireTogetherEnv(
        size=11, fire_stage="1", alpha=0.0, explore_weight=0.1, spot_weight=2.0, stale_after=5
    )
    try:
        env.reset(seed=0)
        for i in range(env.agent_count):
            place(env, i, (1, 1 + i))  # Keep every agent in the corner.
        env._update_memory(env.tree_states())
        set_burning(env, {(8, 8)})
        place(env, 0, (8, 8))  # Teleport scout 0 to unexplored, burning ground.
        action = still_action(env)
        _, rewards, _, _, infos = env.step(action)
        info = infos["0"]
        assert info["explored_cells"] > 0 and info["spotted_fires"] == 1
        expected = 0.1 * info["explored_cells"] + 2.0
        assert info["scout_shaping"] == pytest.approx(expected)
        assert rewards["0"] == pytest.approx(info["task_reward"] + expected)
        assert rewards[str(env.scout_count)] == pytest.approx(info["task_reward"])
        # Same view next step: nothing stale, fire already known.
        _, _, _, _, infos = env.step(still_action(env))
        assert infos["0"]["explored_cells"] == 0 and infos["0"]["spotted_fires"] == 0
        # Fire that starts under watch is not a discovery: no bonus for staying.
        set_burning(env, {(8, 8), (9, 8), (8, 9)})
        _, _, _, _, infos = env.step(still_action(env))
        assert infos["0"]["spotted_fires"] == 0
    finally:
        env.close()


def test_memory_is_shared_by_scouts_and_hidden_from_extinguishers():
    env = FightingFireTogetherEnv(size=11, fire_stage="1")
    try:
        observations, _ = env.reset(seed=0)
        scout_memory = observations["0"]["memory"]
        assert scout_memory.any()
        np.testing.assert_array_equal(observations["1"]["memory"], scout_memory)
        assert not observations[str(env.scout_count)]["memory"].any()
    finally:
        env.close()


@pytest.mark.parametrize("communication", [True, False])
def test_extinguisher_views_report_cleared_fires_only_with_communication(communication):
    env = FightingFireTogetherEnv(
        size=11, fire_stage="1", alpha=0.0, scout_view_radius=1,
        communication_enabled=communication,
    )
    try:
        env.reset(seed=0)
        env._known_fire[8, 8] = True  # Scouts believe (8, 8) burns...
        set_burning(env, set())  # ...but it is out, beside an extinguisher.
        place(env, 0, (1, 1))
        place(env, 1, (1, 2))
        place(env, env.scout_count, (8, 7))
        env._update_memory(env.tree_states())
        assert env._known_fire[8, 8] == (not communication)
    finally:
        env.close()


def test_set_fire_stage_changes_spread_rate():
    env = FightingFireTogetherEnv(size=11, fire_stage="1", alpha=0.06)
    try:
        env.set_fire_stage("2", alpha=0.02)
        assert env.alpha == pytest.approx(0.02) and env.fire_stage == "2"
        with pytest.raises(ValueError):
            env.set_fire_stage("3", alpha=1.5)
    finally:
        env.close()


def test_action_mask_rules_out_moves_into_walls():
    from fighting_fire_together.env import EAST, NORTH, SOUTH, STILL, WEST

    env = FightingFireTogetherEnv(size=11, fire_stage="1")
    try:
        env.reset(seed=0)
        place(env, 0, (1, 9))  # South-west corner of the interior.
        mask = env.action_mask(0)
        assert mask[STILL] and mask[NORTH] and mask[EAST]
        assert not mask[SOUTH] and not mask[WEST]
        observations = env._observations()
        np.testing.assert_array_equal(observations["0"]["action_mask"], mask)
    finally:
        env.close()


def test_action_mask_allows_only_still_when_an_agent_cannot_move():
    from fighting_fire_together.env import STILL

    env = FightingFireTogetherEnv(size=11, fire_stage="1")
    try:
        observations, _ = env.reset(seed=0)
        extinguisher = str(env.scout_count)
        assert observations[extinguisher]["action_mask"].sum() > 1  # Step 0: everyone moves.
        stay = {str(i): STILL for i in range(env.agent_count)}
        observations, *_ = env.step(env.joint_action(stay))
        assert observations[extinguisher]["action_mask"].tolist() == [1, 0, 0, 0, 0]
        assert observations["0"]["action_mask"].sum() > 1  # Scouts move every step.
    finally:
        env.close()



def test_scout_coverage_rewards_splitting_not_following():
    env = FightingFireTogetherEnv(size=17, fire_stage="1", scout_view_radius=2)
    try:
        env.reset(seed=0)
        env._last_seen.fill(-1)  # Everything is stale: the whole map is a target.
        place(env, 0, (3, 3))
        place(env, 1, (4, 3))  # Right beside scout 0.
        paired = env.scout_coverage_loss()
        place(env, 1, (12, 12))  # Opposite corner.
        split = env.scout_coverage_loss()
        assert split < paired
        # Only the closest scout counts per cell: stacking both on one tile is
        # no better than a single scout there, however far the second came from.
        place(env, 1, (3, 3))
        stacked = env.scout_coverage_loss()
        solo = env._coverage([0], [
            (x, y) for y, x in zip(*np.nonzero(env._stale_cells()), strict=True)
        ], reach=2)
        assert stacked == pytest.approx(solo)
    finally:
        env.close()


def test_scout_coverage_shaping_reaches_scouts_only():
    env = FightingFireTogetherEnv(size=11, fire_stage="1", alpha=0.0, scout_coverage_weight=0.5)
    try:
        _, info = env.reset(seed=0)
        before = info["scout_coverage_loss"]
        _, rewards, _, _, infos = env.step(still_action(env))
        after = infos["0"]["scout_coverage_loss"]
        assert infos["0"]["scout_shaping"] == pytest.approx(0.5 * (before - 0.99 * after))
        assert rewards[str(env.scout_count)] == pytest.approx(infos["0"]["task_reward"])
    finally:
        env.close()


def test_random_spawn_uses_distinct_free_tiles_and_follows_the_seed():
    def spawn(seed):
        env = FightingFireTogetherEnv(size=17, fire_stage="random", random_spawn=True)
        try:
            env.reset(seed=seed)
            positions = [env.agent_position(i) for i in range(env.agent_count)]
            blocked = env.building_positions | set(env._fixed_ignitions)
            assert len(set(positions)) == env.agent_count
            assert not blocked & set(positions)
            for x, y in positions:  # Grid and agent bookkeeping agree.
                assert env.upstream.helper_grid.get(x, y).agent_above
                assert env.upstream.grid.get(x, y).type == "agent"
            states = env.tree_states()
            assert all(states[y, x] != BURNING for x, y in positions)  # Never spawn in fire.
            return positions
        finally:
            env.close()

    assert spawn(3) == spawn(3)
    assert spawn(3) != spawn(4)



def test_coverage_targets_are_fires_the_extinguishers_know_about():
    env = FightingFireTogetherEnv(size=17, fire_stage="1", alpha=0.0)
    try:
        env.reset(seed=0)
        for i in range(env.agent_count):
            place(env, i, (1 + i, 1))  # Everyone in the top-left corner.
        set_burning(env, {(13, 13)})  # Far from every extinguisher view.
        env.messages[:] = 0
        assert env.coverage_targets() == []  # Unknown fire: nothing to cover.
        assert env.burning_cells() == [(13, 13)]  # The true state is still available.
        env.messages[0] = (1, 13, 13)  # A scout reports it.
        assert env.coverage_targets() == [(13, 13)]
        place(env, env.scout_count, (12, 12))  # An extinguisher now sees it directly.
        env.messages[:] = 0
        assert env.coverage_targets() == [(13, 13)]
    finally:
        env.close()


@pytest.mark.parametrize("communication", [True, False])
def test_shared_positions_rank_extinguishers_per_report(communication):
    env = FightingFireTogetherEnv(
        size=11, fire_stage="1", share_positions=True, communication_enabled=communication
    )
    try:
        env.reset(seed=0)
        # Extinguishers 2 and 4 are both 2 moves from (5, 5); the lower id wins the tie.
        for index, pos in zip((2, 3, 4), ((8, 5), (1, 1), (5, 8)), strict=True):
            place(env, index, pos)
        env.messages = np.asarray([[1, 5, 5], [0, 0, 0]])
        observations = env._observations()
        ranks = {i: observations[str(i)]["closer_teammates"].tolist() for i in range(5)}
        if communication:
            assert ranks == {0: [0, 0], 1: [0, 0], 2: [0, 0], 3: [2, 0], 4: [1, 0]}
        else:
            assert all(rank == [0, 0] for rank in ranks.values())
        assert env.observation_space["2"]["closer_teammates"].contains(
            observations["2"]["closer_teammates"]
        )
    finally:
        env.close()
