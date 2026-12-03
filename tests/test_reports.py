import numpy as np
import pytest

from fighting_fire_together.env import BURNING, GLOBAL_STATE, HEALTHY, STILL, make_env
from fighting_fire_together.ppo import encode_observations
from fighting_fire_together.reports import MetaMapEnv


def set_burning(env, positions):
    for tree in env.upstream.unburnt_trees:
        x, y = map(int, tree.pos)
        env._set_tree_state(x, y, BURNING if (x, y) in positions else HEALTHY)
    env.upstream.trees_on_fire = len(positions)


def place(env, index, pos):
    env.upstream.agents[index].pos = np.asarray(pos)


def make(**options):
    return make_env(variant="meta_map", size=11, fire_stage="1", alpha=0.0, **options)


# Scouts 0-1, extinguishers 2-4: scout 0 on the fire, everyone else far away.
POSITIONS = [(7, 7), (1, 9), (1, 1), (2, 1), (1, 2)]
FIRE = {(7, 7), (8, 7), (7, 8)}


def test_make_env_builds_the_named_variant_and_rejects_cluster_reports():
    env = make()
    try:
        assert isinstance(env, MetaMapEnv)
        with pytest.raises(ValueError):
            make_env(variant="nope")
        with pytest.raises(ValueError):
            make(report_source="radio")
        with pytest.raises(ValueError, match="199bd7d"):  # Checkpoints trained with cluster reports.
            make_env(variant="clusters")
    finally:
        env.close()


@pytest.mark.parametrize(("source", "still_reported"), [("memory", True), ("view", False)])
def test_memory_reports_outlive_the_scouts_view(source, still_reported):
    env = make(report_source=source)
    try:
        env.reset(seed=0)
        for i, pos in enumerate(POSITIONS):
            place(env, i, pos)
        set_burning(env, FIRE)
        env._update_memory(env.tree_states())
        assert env.hand_coded_messages()[0].tolist() == [1, 7, 7]
        place(env, 0, (1, 5))  # The scout moves on; nobody sees the fire now.
        reported = {(x, y) for has, x, y in env.hand_coded_messages().tolist() if has}
        assert reported == (FIRE if still_reported else set())
    finally:
        env.close()


def test_reports_are_the_known_fire_tiles_nearest_a_scout():
    env = make()
    try:
        env.reset(seed=0)
        for i, pos in enumerate(POSITIONS):
            place(env, i, pos)
        set_burning(env, FIRE | {(2, 9)})
        env._update_memory(env.tree_states())
        # Nearest a scout first (scout 0 at (7, 7), scout 1 at (1, 9)), ties by (y, x); three slots.
        assert env.hand_coded_messages().tolist() == [[1, 7, 7], [1, 8, 7], [1, 7, 8]]
        assert env.coverage_targets() == [(7, 7), (8, 7), (7, 8), (2, 9)]
    finally:
        env.close()


def test_coverage_targets_are_the_known_fire_tiles():
    env = make(report_source="view")
    try:
        env.reset(seed=0)
        for i, pos in enumerate(POSITIONS):
            place(env, i, pos)
        set_burning(env, FIRE)
        assert env.coverage_targets() == [(7, 7), (8, 7), (7, 8)]
        # The closest extinguishers need 4 + 5, 5 + 5 and 5 + 5 moves.
        assert env.coverage_loss() == 9 + 10 + 10
    finally:
        env.close()


def test_reports_flow_through_step_and_observations():
    env = make(share_positions=True, global_critic_state=True)
    try:
        observations, _ = env.reset(seed=0)
        moves = {str(i): STILL for i in range(env.agent_count)}
        observations, *_ = env.step(env.joint_action(moves))
        assert env.messages.shape == (env.report_slots, 3)
        for key, observation in observations.items():
            assert env.observation_space[key].contains(observation)
        states = encode_observations(env, observations)
        # Positions, building states, reports, share burning and time.
        size = 2 * env.agent_count + 2 * len(env.buildings) + 3 * env.report_slots + 2
        assert states[GLOBAL_STATE].shape == (size,)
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
        "variant": "meta_map",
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
              rollout_steps=16, eval_episodes=1, size=9, max_steps=20, variant="meta_map")
