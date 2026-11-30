import numpy as np
import pytest

from fighting_fire_together.clustering import ClusterReportEnv, cluster_fires
from fighting_fire_together.env import BURNING, GLOBAL_STATE, HEALTHY, STILL, make_env
from fighting_fire_together.ppo import encode_observations


def set_burning(env, positions):
    for tree in env.upstream.unburnt_trees:
        x, y = map(int, tree.pos)
        env._set_tree_state(x, y, BURNING if (x, y) in positions else HEALTHY)
    env.upstream.trees_on_fire = len(positions)


def place(env, index, pos):
    env.upstream.agents[index].pos = np.asarray(pos)


def make(**options):
    return make_env(variant="clusters", size=11, fire_stage="1", alpha=0.0, **options)


def test_cluster_fires_groups_by_radius_largest_first():
    cells = [(8, 8), (1, 1), (2, 1), (1, 2), (9, 8)]
    assert cluster_fires(cells, radius=2) == [(1, 1, 3), (8, 8, 2)]
    assert sorted(cluster_fires(cells, radius=0)) == sorted((x, y, 1) for x, y in cells)
    assert cluster_fires([], radius=2) == []


def test_make_env_builds_the_named_variant():
    env = make()
    try:
        assert isinstance(env, ClusterReportEnv)
        with pytest.raises(ValueError):
            make_env(variant="nope")
        with pytest.raises(ValueError):
            make(report_source="radio")
    finally:
        env.close()


@pytest.mark.parametrize(("source", "still_reported"), [("memory", True), ("view", False)])
def test_memory_reports_outlive_the_scouts_view(source, still_reported):
    env = make(report_source=source)
    try:
        env.reset(seed=0)
        for i, pos in enumerate([(7, 7), (1, 9), (1, 1), (2, 1), (1, 2)]):
            place(env, i, pos)  # Scout 0 on the fire; everyone else far away.
        set_burning(env, {(7, 7), (8, 7), (7, 8)})
        env._update_memory(env.tree_states())
        assert env.hand_coded_messages()[0].tolist() == [1, 7, 7, 3]
        place(env, 0, (1, 5))  # The scout moves on; nobody sees the fire now.
        expected = [1, 7, 7, 3] if still_reported else [0, 0, 0, 0]
        assert env.hand_coded_messages()[0].tolist() == expected
    finally:
        env.close()


def test_coverage_targets_are_size_weighted_cluster_centres():
    env = make(report_source="view")
    try:
        env.reset(seed=0)
        for i, pos in enumerate([(7, 7), (1, 9), (1, 1), (2, 1), (1, 2)]):
            place(env, i, pos)
        set_burning(env, {(7, 7), (8, 7), (7, 8)})
        assert env.coverage_targets() == [(7, 7)] * 3
        # The closest extinguisher, (2, 1), needs 4 + 5 moves: weight 3.
        assert env.coverage_loss() == 3 * (4 + 5)
    finally:
        env.close()


@pytest.mark.parametrize(
    ("report_source", "target_source", "reported", "targeted"),
    [("memory", "view", True, False), ("view", "memory", False, True), ("memory", None, True, True)],
)
def test_target_source_varies_coverage_targets_independently_of_reports(
    report_source, target_source, reported, targeted
):
    env = make(report_source=report_source, target_source=target_source)
    try:
        env.reset(seed=0)
        for i, pos in enumerate([(7, 7), (1, 9), (1, 1), (2, 1), (1, 2)]):
            place(env, i, pos)  # Scout 0 on the fire; extinguishers far away.
        set_burning(env, {(7, 7), (8, 7), (7, 8)})
        env._update_memory(env.tree_states())
        place(env, 0, (1, 5))  # The scout moves on; nobody sees the fire now.
        assert (env.hand_coded_messages()[0].tolist() == [1, 7, 7, 3]) == reported
        assert env.coverage_targets() == ([(7, 7)] * 3 if targeted else [])
        with pytest.raises(ValueError):
            make(target_source="radio")
    finally:
        env.close()


def test_cluster_reports_flow_through_step_and_observations():
    env = make(share_positions=True, global_critic_state=True)
    try:
        observations, _ = env.reset(seed=0)
        moves = {str(i): STILL for i in range(env.agent_count)}
        observations, *_ = env.step(env.joint_action(moves))
        assert env.messages.shape == (env.cluster_slots, 4)
        for key, observation in observations.items():
            assert env.observation_space[key].contains(observation)
        states = encode_observations(env, observations)
        assert GLOBAL_STATE in states and states[GLOBAL_STATE].ndim == 1
        with pytest.raises(ValueError):
            env.step({"moves": moves, "messages": np.zeros((2, 3), dtype=np.int64)})
    finally:
        env.close()


def test_global_state_is_absent_unless_requested():
    env = make()
    try:
        observations, _ = env.reset(seed=0)
        assert env.global_state() is None
        assert GLOBAL_STATE not in encode_observations(env, observations)
    finally:
        env.close()


def test_global_state_critic_trains_saves_and_evaluates(tmp_path):
    from fighting_fire_together.curriculum import Stage
    from fighting_fire_together.evaluation import run_episodes
    from fighting_fire_together.policies import LearnedPolicy
    from fighting_fire_together.training import load_checkpoint, train

    options = {
        "variant": "clusters",
        "report_source": "memory",
        "global_critic_state": True,
        "share_positions": True,
        "agent_coverage": True,
        "coverage_weight": 0.5,
    }
    train("mappo_global", curriculum=[Stage("1", 0.03, 32)], output=tmp_path, rollout_steps=16,
          eval_episodes=1, size=9, max_steps=20, **options)
    learner, saved = load_checkpoint(tmp_path / "model.pt")
    assert set(learner.critics) == {"scouts", "extinguisher_2", "extinguisher_3", "extinguisher_4"}
    run_episodes(LearnedPolicy(learner), saved["env_config"], ("1", 0.03), episodes=1, seed=0)
    with pytest.raises(ValueError, match="global_critic_state"):
        train("mappo_global", curriculum=[Stage("1", 0.03, 16)], output=tmp_path / "x",
              rollout_steps=16, eval_episodes=1, size=9, max_steps=20, variant="clusters")


def test_global_state_drop_zeroes_only_the_named_parts():
    full = make(global_critic_state=True)
    ablated = make(global_critic_state=True, global_state_drop=("fires", "positions"))
    try:
        for env in (full, ablated):
            env.reset(seed=0)
            for i, pos in enumerate([(7, 7), (1, 9), (1, 1), (2, 1), (1, 2)]):
                place(env, i, pos)
            set_burning(env, {(7, 7), (8, 7), (7, 8)})
        a, b = full.global_state(), ablated.global_state()
        assert a.shape == b.shape
        fires, positions = slice(0, 20), slice(20, 30)
        assert a[fires].any() and a[positions].any()
        assert not b[fires].any() and not b[positions].any()
        assert b[-1] == a[-1] and b[-2] == 0  # Time kept; burning fraction is a fire part.
        assert np.array_equal(a[30:-2], b[30:-2])  # Buildings and reports untouched.
        with pytest.raises(ValueError):
            make(global_critic_state=True, global_state_drop=("weather",))
    finally:
        full.close()
        ablated.close()
