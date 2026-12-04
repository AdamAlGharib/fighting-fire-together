"""Contract tests for the message modes: symbol delivery, matched modes, and the trained policies."""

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

# The standard shaping and position sharing are on in every mode.
WORLD = {
    "variant": "meta_map", "report_source": "memory", "global_critic_state": True, "size": 9,
    "max_steps": 16, "scout_count": 2, "extinguisher_count": 2, "share_positions": True,
    "coverage_weight": 0.5, "agent_coverage": True,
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
        assert env.observation_space.contains(after)
        assert not before["2"]["messages"].any()
        assert not after["0"]["messages"].any()  # Scouts do not receive messages.
        report = np.array([[1, 0, 0, 0, 0], [0, 0, 0, 0, 1]])
        for key in ("2", "3"):
            np.testing.assert_array_equal(after[key]["messages"], report)
            assert not after[key]["closer_teammates"].any()  # No coordinates to compare.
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


def test_vocabulary_size_is_an_option():
    env = make_env(**WORLD, message_mode="learned", symbol_count=16, fire_stage="1")
    try:
        env.reset(seed=0)
        assert env.symbol_count("0") == 16 and env.symbol_count("2") == 0
        action = env.policy_action({"0": 15, "1": 16 * NORTH + 3, "2": STILL, "3": STILL})
        assert action["messages"] == {"0": 15, "1": 3}
        assert action["moves"]["1"] == NORTH
        after, *_ = env.step(action)
        assert after["2"]["messages"].shape == (2, 16)
    finally:
        env.close()
    with pytest.raises(ValueError):
        make_env(**WORLD, message_mode="learned", symbol_count=1)
    with pytest.raises(ValueError):
        make_env(**WORLD, message_mode="learned", threat_reports=True)
    with pytest.raises(ValueError):
        make_env(**WORLD, message_mode="none", communication_enabled=True)


def test_modes_share_fire_dynamics_shaping_and_critic_state():
    reference = None
    for mode in ("none", "hand-coded", "learned"):
        env = make_env(**WORLD, message_mode=mode, random_spawn=True, fire_stage="1")
        try:
            seed_everything(5)
            initial, _ = env.reset(seed=5)
            # The shared memory is the team's knowledge in every mode; scouts observe it only
            # with messages.
            assert env.extinguishers_update_scout_memory and env.private_memory == (mode == "none")
            first = encode_observations(env, initial)[GLOBAL_STATE]
            moves = {key: STILL for key in initial}
            after, rewards, *_ = env.step(env.policy_action(moves))
            # Every reward, the scouts' search rewards included, is the same in every mode.
            snapshot = (env.tree_states(), env.coverage_targets(), first,
                        encode_observations(env, after)[GLOBAL_STATE], rewards)
            if reference is None:
                reference = snapshot
            else:
                np.testing.assert_array_equal(snapshot[0], reference[0])
                assert snapshot[1] == reference[1]
                torch.testing.assert_close(snapshot[2], reference[2])
                torch.testing.assert_close(snapshot[3], reference[3])
                assert snapshot[4] == reference[4]
            if mode == "none":
                assert not after["2"]["messages"].any()
            elif mode == "learned":
                np.testing.assert_array_equal(after["2"]["messages"].sum(axis=1), [1, 1])
        finally:
            env.close()


@pytest.mark.parametrize("mode", ["none", "hand-coded", "learned"])
def test_scouts_share_a_map_only_with_messages(mode):
    # The study's map size: on a small map one scout's view covers almost everything.
    env = make_env(**{**WORLD, "size": 21, "max_steps": 30}, message_mode=mode, fire_stage="1")
    try:
        env.reset(seed=0)
        # Scouts in opposite corners, extinguishers in between; then two steps of looking around.
        for i, pos in enumerate([(3, 3), (17, 17), (10, 3), (3, 10)]):
            env.upstream.agents[i].pos = np.asarray(pos)
        for _ in range(2):
            observations, *_ = env.step(env.policy_action({str(i): STILL for i in range(4)}))
        shared = env._memory_observation()
        inner = slice(1, env.size - 1)
        for i in range(env.scout_count):
            memory = observations[str(i)]["memory"]
            if mode != "none":
                np.testing.assert_array_equal(memory, shared)
                continue
            # Never seen = fully stale; a private memory has seen exactly this scout's views.
            seen = env._own_last_seen[i][inner, inner].ravel() >= 0
            staleness = memory[seen.size:]
            np.testing.assert_array_equal(staleness < 1, seen)
            assert seen.sum() < (env._last_seen[inner, inner] >= 0).sum()
        if mode == "none":
            assert not np.array_equal(observations["0"]["memory"], observations["1"]["memory"])
    finally:
        env.close()


def test_hand_coded_critic_reports_are_the_messages_sent():
    env = make_env(**WORLD, message_mode="hand-coded", fire_stage="2")
    try:
        observations, _ = env.reset(seed=3)
        for _ in range(4):
            action = env.joint_action({key: STILL for key in observations})
            observations, *_ = env.step(action)
            np.testing.assert_array_equal(env._critic_reports, env.messages)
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
    assert saved["protocol"] == "learned_symbols_v1"
    env = make_env(**saved["env_config"])
    try:
        obs, _ = env.reset(seed=0)
        # Make the checkpoint prefer symbol 4, and in QMIX make an invalid north
        # pair look even better. It must still pick a valid move with symbol 4.
        with torch.no_grad():
            if algorithm == "qmix":
                assert learner.action_counts == {"0": 25, "1": 25, "2": 5, "3": 5}
                network = learner.agent_networks["0"]
                output = network.head if learner.recurrent else network.network[-1]
                output.weight.zero_()
                output.bias.zero_()
                output.bias[4] = 4
                output.bias[NORTH * 5 + 3] = 100
            else:
                output = learner.actors["0"].network[-1]
                output.weight[-5:].zero_()
                output.bias[-5:] = torch.arange(5)
        assert not obs["0"]["action_mask"][NORTH]  # Scout 0 starts at the north wall.
        policy = trained_policy(learner, saved)
        action = policy_joint_action(policy, env, obs)
        assert env.action_space.contains(action)
        assert obs["0"]["action_mask"][action["moves"]["0"]]
        assert action["messages"]["0"] == 4
        following, *_ = env.step(action)
        np.testing.assert_array_equal(following["2"]["messages"][0], [0, 0, 0, 0, 1])
    finally:
        env.close()


def test_held_messages_keep_the_last_symbol_with_age_and_sender():
    env = make_env(**WORLD, message_mode="learned", symbol_count=16, held_messages=True,
                   fire_stage="1")
    try:
        env.reset(seed=7)
        width = 16 + 3
        sender = np.asarray(env.agent_position(0), dtype=np.float32)
        still = {"2": STILL, "3": STILL}
        # Scout 0 says 5, scout 1 is silent (symbol 0).
        after, *_ = env.step(env.policy_action({"0": 5, "1": 0, **still}))
        assert env.observation_space.contains(after)
        assert not after["0"]["messages"].any()  # Scouts do not receive messages.
        inbox = after["2"]["messages"]
        assert inbox.shape == (2, width)
        expected = np.zeros(width, dtype=np.float32)
        expected[5] = 1
        expected[17:] = sender
        np.testing.assert_array_equal(inbox[0], expected)
        assert not inbox[1].any()
        # Next step scout 0 is silent: its message stays, one step older; scout 1 says 3.
        after, *_ = env.step(env.policy_action({"0": 0, "1": 16 * STILL + 3, **still}))
        inbox = after["2"]["messages"]
        expected[16] = 1 / env.upstream.max_steps
        np.testing.assert_allclose(inbox[0], expected)
        assert inbox[1, 3] == 1 and inbox[1, 16] == 0
        # Encoded: the sender's offset from the receiver; rows never heard stay zero.
        position = after["2"]["position"].astype(np.float32)
        encoded = env.encode_reports(inbox, position)
        np.testing.assert_allclose(encoded[0, 17:], (sender - position) / (env.size - 1))
        np.testing.assert_array_equal(encoded[0, :17], inbox[0, :17])
        env.reset(seed=8)
        assert not env.messages.any()
    finally:
        env.close()
    with pytest.raises(ValueError):
        make_env(**WORLD, message_mode="hand-coded", held_messages=True)


def test_held_messages_train_and_reload(tmp_path):
    env_config = {**WORLD, "message_mode": "learned", "symbol_count": 16, "held_messages": True}
    _, log = train("mappo_global", curriculum=[Stage("1", 0.03, 64)], output=tmp_path,
                   rollout_steps=16, eval_episodes=1, **env_config)
    assert log["updates"] and log["evaluations"]
    learner, saved = load_checkpoint(tmp_path / "model.pt")
    assert saved["env_config"]["held_messages"]
    env = make_env(**saved["env_config"])
    try:
        obs, _ = env.reset(seed=0)
        policy = trained_policy(learner, saved)
        for _ in range(3):
            action = policy_joint_action(policy, env, obs)
            assert env.action_space.contains(action)
            obs, *_ = env.step(action)
            assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_held_messages_without_sender_positions():
    env = make_env(**WORLD, message_mode="learned", symbol_count=16, held_messages=True,
                   sender_positions=False, fire_stage="1")
    try:
        env.reset(seed=7)
        after, *_ = env.step(env.policy_action({"0": 5, "1": 0, "2": STILL, "3": STILL}))
        assert env.observation_space.contains(after)
        inbox = after["2"]["messages"]
        assert inbox.shape == (2, 17)  # Symbol and age only.
        assert inbox[0, 5] == 1 and inbox[0].sum() == 1 and not inbox[1].any()
        position = after["2"]["position"].astype(np.float32)
        np.testing.assert_array_equal(env.encode_reports(inbox, position), inbox)
    finally:
        env.close()
    with pytest.raises(ValueError):
        make_env(**WORLD, message_mode="learned", sender_positions=False)



def test_pointing_messages_carry_the_pointed_tile():
    env = make_env(**{**WORLD, "size": 21}, message_mode="learned", symbol_count=10,
                   held_messages=True, pointing=True, fire_stage="1")
    try:
        env.reset(seed=7)
        env.upstream.agents[0].pos = np.asarray((10, 10))
        env.upstream.agents[1].pos = np.asarray((2, 2))
        still = {"2": STILL, "3": STILL}
        # Scout 0 points at the top-left block, scout 1 (near the corner) at the bottom-right one.
        after, *_ = env.step(env.policy_action({"0": 10 * STILL + 1, "1": 10 * STILL + 9, **still}))
        assert env.observation_space.contains(after)
        inbox = after["2"]["messages"]
        np.testing.assert_array_equal(inbox[0, 11:], [7, 7])
        np.testing.assert_array_equal(inbox[1, 11:], [5, 5])
        assert env.message_tile(0, 5) == (10, 10)  # The centre block is the scout's own tile.
        assert env.message_tile(1, 1) == (1, 1)  # Clipped to the interior.
    finally:
        env.close()
    for bad in ({"symbol_count": 16}, {"held_messages": False}, {"sender_positions": False}):
        with pytest.raises(ValueError):
            make_env(**WORLD, **{"message_mode": "learned", "symbol_count": 10,
                                 "held_messages": True, "pointing": True, **bad})
