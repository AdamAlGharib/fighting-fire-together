"""Contract tests for symbol delivery, matched modes, and the trained policies."""

import numpy as np
import pytest
import torch

from fighting_fire_together.curriculum import Stage
from fighting_fire_together.env import GLOBAL_STATE, NORTH, STILL, make_env
from fighting_fire_together.evaluation import seed_everything
from fighting_fire_together.policies import policy_joint_action, trained_policy
from fighting_fire_together.ppo import encode_observations
from fighting_fire_together.qmix import QMIXConfig
from fighting_fire_together.training import load_checkpoint, train

WORLD = {
    "variant": "symbols", "global_critic_state": True, "size": 9, "max_steps": 16,
    "scout_count": 2, "extinguisher_count": 2,
}


def test_learned_channel_delivers_zero_and_four_one_step_later():
    env = make_env(**WORLD, message_mode="learned", fire_stage="1")
    try:
        before, _ = env.reset(seed=7)
        actions = {"0": 0, "1": 4, "2": STILL, "3": STILL}
        action = env.policy_action(actions)
        assert action == {
            "moves": {key: STILL for key in actions}, "messages": {"0": 0, "1": 4}
        }
        after, rewards, *_ = env.step(action)
        assert len(set(rewards.values())) == 1
        assert env.observation_space.contains(after)
        assert not before["2"]["messages"].any()
        assert not after["0"]["messages"].any()
        report = np.array([[1, 0, 0, 0, 0], [0, 0, 0, 0, 1]])
        for key in ("2", "3"):
            np.testing.assert_array_equal(after[key]["messages"], report)
        states = encode_observations(env, after)
        assert GLOBAL_STATE in states
        offset = after["2"]["map"].size + after["2"]["buildings"].size
        torch.testing.assert_close(states["2"][offset:offset + 10], torch.tensor(
            report.ravel(), dtype=torch.float32,
        ))
        cleared, _ = env.reset(seed=8)
        assert not cleared["2"]["messages"].any()
    finally:
        env.close()


def test_channel_modes_share_initial_inputs_and_fire_dynamics():
    reference = None
    for mode in ("none", "hand-coded", "learned"):
        env = make_env(**WORLD, message_mode=mode, random_spawn=True, fire_stage="1")
        try:
            seed_everything(5)
            initial, _ = env.reset(seed=5)
            assert not env.extinguishers_update_scout_memory
            states = encode_observations(env, initial)
            after, rewards, *_ = env.step(env.policy_action({key: STILL for key in initial}))
            snapshot = env.tree_states(), after["0"]["memory"], rewards, states
            if reference is None:
                reference = snapshot
            else:
                np.testing.assert_array_equal(snapshot[0], reference[0])
                np.testing.assert_array_equal(snapshot[1], reference[1])
                assert snapshot[2] == reference[2]
                for key in states:
                    torch.testing.assert_close(states[key], reference[3][key])
            if mode == "none":
                assert not after["2"]["messages"].any()
            else:
                np.testing.assert_array_equal(after["2"]["messages"].sum(axis=1), [1, 1])
        finally:
            env.close()


@pytest.mark.parametrize("algorithm", ["ippo", "mappo_global", "qmix"])
def test_learned_train_and_reload_uses_symbols(algorithm, tmp_path):
    qmix = QMIXConfig(
        batch_size=8, buffer_capacity=64, learning_starts=16, train_every=2,
        target_update_interval=8, epsilon_decay_steps=32,
    )
    env_config = {**WORLD, "message_mode": "learned"}
    _, log = train(algorithm, curriculum=[Stage("1", 0.03, 64)], output=tmp_path,
                   rollout_steps=16, eval_episodes=1, qmix=qmix, **env_config)
    assert log["updates"] and log["evaluations"]
    learner, saved = load_checkpoint(tmp_path / "model.pt")
    assert saved["protocol"] == "five_symbols_v1"
    env = make_env(**saved["env_config"])
    try:
        obs, _ = env.reset(seed=0)
        # Make the checkpoint prefer symbol 4, and in QMIX make an invalid north
        # pair look even better. It must still pick a valid move with symbol 4.
        with torch.no_grad():
            if algorithm == "qmix":
                assert learner.action_counts == {"0": 25, "1": 25, "2": 5, "3": 5}
                output = learner.agent_networks["0"].network[-1]
                output.weight.zero_()
                output.bias.zero_()
                output.bias[4] = 4
                output.bias[NORTH * 5 + 3] = 100
            else:
                output = learner.actors["0"].network[-1]
                output.weight[-5:].zero_()
                output.bias[-5:] = torch.arange(5)
        policy = trained_policy(learner, saved)
        action = policy_joint_action(policy, env, obs)
        assert env.action_space.contains(action)
        assert obs["0"]["action_mask"][action["moves"]["0"]]
        assert action["messages"]["0"] == 4
        following, *_ = env.step(action)
        np.testing.assert_array_equal(following["2"]["messages"][0], [0, 0, 0, 0, 1])
    finally:
        env.close()
