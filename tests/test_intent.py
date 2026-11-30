import numpy as np
import pytest

from fighting_fire_together.env import STILL, make_env
from fighting_fire_together.intent import MOVES, IntentEnv
from fighting_fire_together.ppo import encode_observations


def make(**options):
    env = make_env(variant="intent", size=11, fire_stage="1", alpha=0.0, share_positions=True,
                   **options)
    env.reset(seed=0)
    return env


def place(env, positions):
    for i, pos in enumerate(positions):
        env.upstream.agents[i].pos = np.asarray(pos)


# Two reports: a 4-fire cluster at (2, 5) and a 2-fire cluster at (8, 5).
REPORTS = [[1, 2, 5, 4], [1, 8, 5, 2], [0, 0, 0, 0]]


def test_movement_intent_follows_the_report_each_move_approaches():
    env = make()
    try:
        assert isinstance(env, IntentEnv)
        env.messages[:] = REPORTS
        place(env, [(5, 5), (5, 6), (2, 2), (8, 8), (5, 1)])
        env._previous = {2: (2, 2), 3: (8, 8), 4: (5, 1)}
        place(env, [(5, 5), (5, 6), (1, 3), (9, 7), (5, 1)])  # 2 and 3 move; 4 stays.
        observations = env._observations()
        assert env.intent_slots() == {2: 0, 3: 1}
        horizon = env.upstream.max_steps
        # Extinguisher 4 hears: one teammate on each report, with its ETA; and its own ETAs.
        own = [env.eta(4, 0), env.eta(4, 1)]
        assert env.eta(2, 0) == 2 * 1 + 2 * 1  # One move to cover, one square to clear.
        expected = [[0.5, env.eta(2, 0) / horizon, own[0] / horizon, 0],
                    [0.5, env.eta(3, 1) / horizon, own[1] / horizon, 0], [0, 0, 0, 0]]
        assert np.allclose(observations["4"]["intents"], expected)
        # Extinguisher 2 is the only one on report 0: no teammate there, and it is "mine".
        assert np.allclose(observations["2"]["intents"][0], [0, 1, env.eta(2, 0) / horizon, 1])
        assert not observations["0"]["intents"].any()  # Scouts do not take part.
        for key, observation in observations.items():
            assert env.observation_space[key].contains(observation)
        assert encode_observations(env, observations)["4"].ndim == 1
        with pytest.raises(ValueError):
            make(intent_source="telepathy")
    finally:
        env.close()


def test_learned_intent_is_part_of_the_action_and_only_for_reported_clusters():
    env = make(intent_source="learned")
    try:
        assert env.action_space["moves"]["2"].n == MOVES * 4
        assert env.action_space["moves"]["0"].n == MOVES  # Scouts only move.
        env.messages[:] = REPORTS
        mask = env.action_mask(2).reshape(4, MOVES)
        assert mask[0].any() and mask[1].any() and mask[2].any() and not mask[3].any()
        assert env.move_of(2, 2 * MOVES + STILL) == STILL and env.move_of(0, STILL) == STILL
        moves = {str(i): STILL for i in range(env.agent_count)}
        moves["2"] = 2 * MOVES + STILL  # Extinguisher 2 announces report 1.
        observations, *_ = env.step({"moves": moves, "messages": np.asarray(REPORTS)})
        assert env._intent[2] == (8, 5) and env.intent_slots() == {2: 1}
        assert observations["3"]["intents"][1][0] == 0.5  # Its teammates hear it.
        for key, observation in observations.items():
            assert env.observation_space[key].contains(observation)
    finally:
        env.close()


@pytest.mark.parametrize("source", ["movement", "learned"])
def test_intent_variants_train_save_and_evaluate(tmp_path, source):
    from fighting_fire_together.curriculum import Stage
    from fighting_fire_together.evaluation import run_episodes
    from fighting_fire_together.policies import LearnedPolicy
    from fighting_fire_together.training import load_checkpoint, train

    options = {"variant": "intent", "intent_source": source, "report_source": "memory",
               "global_critic_state": True, "share_positions": True, "agent_coverage": True}
    train("mappo_global", curriculum=[Stage("1", 0.03, 32)], output=tmp_path, rollout_steps=16,
          eval_episodes=1, size=9, max_steps=20, **options)
    learner, saved = load_checkpoint(tmp_path / "model.pt")
    records = run_episodes(LearnedPolicy(learner), saved["env_config"], ("2", 0.05), episodes=1,
                           seed=0)
    assert len(records) == 1
