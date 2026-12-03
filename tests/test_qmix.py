"""QMIX: trains, saves and reloads, and plays through the same evaluation as the PPO learners."""

import pytest
import torch

from fighting_fire_together.curriculum import Stage
from fighting_fire_together.env import GLOBAL_STATE, make_env
from fighting_fire_together.evaluation import evaluation_suite
from fighting_fire_together.policies import LearnedPolicy, QMIXPolicy, trained_policy
from fighting_fire_together.ppo import encode_observations
from fighting_fire_together.qmix import QMIXConfig
from fighting_fire_together.training import load_checkpoint, train

# Small enough that updates and target syncs happen within a few dozen steps.
# Feed-forward agent networks (the recurrent default has its own tests below).
TINY = QMIXConfig(batch_size=8, buffer_capacity=64, learning_starts=16, train_every=2,
                  target_update_interval=8, epsilon_decay_steps=32, recurrent=False)
TINY_RNN = QMIXConfig(**{**TINY.__dict__, "recurrent": True, "batch_size": 2, "learning_starts": 8})
MAP = {"size": 9, "max_steps": 20}
META_MAP = {"variant": "meta_map", "report_source": "memory", "global_critic_state": True,
            "share_positions": True, "agent_coverage": True}


@pytest.mark.parametrize("options", [{}, META_MAP], ids=["one-tile reports", "meta-map, global state"])
def test_qmix_trains_saves_reloads_and_evaluates(tmp_path, options):
    learner, log = train("qmix", curriculum=[Stage("1", 0.03, 64)], output=tmp_path, eval_episodes=1,
                         qmix=TINY, **MAP, **options)
    assert log["updates"], "no QMIX update ran"
    assert GLOBAL_STATE not in learner.agent_keys
    env = make_env(**{**MAP, **options, "fire_stage": "1", "alpha": 0.03})
    try:
        observations, _ = env.reset(seed=0)
        states = encode_observations(env, observations)
    finally:
        env.close()
    # The mixer conditions on the privileged global state when the environment provides one.
    mixer_input = learner.mixer.hyper_w1.in_features
    if options:
        assert learner.global_state and mixer_input == len(states[GLOBAL_STATE])
    else:
        assert not learner.global_state
        assert mixer_input == sum(len(states[key]) for key in learner.agent_keys)

    reloaded, saved = load_checkpoint(tmp_path / "model.pt")
    for name, tensor in learner.state_dict().items():
        assert torch.equal(tensor, reloaded.state_dict()[name]), name
    policy = trained_policy(reloaded, saved)
    assert isinstance(policy, QMIXPolicy)
    results = evaluation_suite(policy, saved["env_config"], [("1", 0.03)], episodes=1, seed=0)
    assert 0.0 <= results["1@0.03"]["contained_fraction"] <= 1.0


def test_trained_policy_keeps_ppo_checkpoints_on_their_actors(tmp_path):
    train("mappo", curriculum=[Stage("1", 0.03, 32)], output=tmp_path, rollout_steps=16,
          eval_episodes=1, **MAP)
    learner, saved = load_checkpoint(tmp_path / "model.pt")
    assert isinstance(trained_policy(learner, saved), LearnedPolicy)


def test_qmix_keeps_its_replay_buffer_across_scenarios_by_default(tmp_path):
    two_stages = [Stage("1", 0.03, 48), Stage("2", 0.05, 48)]
    logs = {}
    for name, keep in (("kept", True), ("cleared", False)):
        config = QMIXConfig(**{**TINY.__dict__, "keep_buffer": keep})
        _, logs[name] = train("qmix", curriculum=two_stages, output=tmp_path / name, eval_episodes=1,
                              replay=0.5, qmix=config, **MAP)
    assert QMIXConfig().keep_buffer
    # Keeping the buffer, learning never pauses at a scenario change.
    assert len(logs["kept"]["updates"]) > len(logs["cleared"]["updates"])
    assert logs["kept"]["reward"] == "task_reward"


def test_checkpoints_with_settings_of_removed_options_still_load(tmp_path):
    train("qmix", curriculum=[Stage("1", 0.03, 32)], output=tmp_path, eval_episodes=1, qmix=TINY, **MAP)
    saved = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=True)
    saved["qmix"]["shaped_reward"] = True  # An option tested and removed (report notes 4.20).
    torch.save(saved, tmp_path / "model.pt")
    learner, _ = load_checkpoint(tmp_path / "model.pt")
    assert learner.config.buffer_capacity == TINY.buffer_capacity


def test_registry_passes_qmix_settings_separately_from_the_environment():
    from fighting_fire_together.studies.meta_map import arm_spec, qmix_config

    _, options, _, _ = arm_spec("core-realistic", "qmix_buffer")
    assert "qmix" not in options
    config = qmix_config("core-realistic", "qmix_buffer")
    assert config.buffer_capacity == 20_000 and not config.keep_buffer
    assert qmix_config("core-realistic", "qmix") == QMIXConfig() and QMIXConfig().recurrent
    assert not qmix_config("core-realistic", "qmix_ff").recurrent
    assert qmix_config("core-realistic", "memory_critic") is None


def test_recurrent_qmix_trains_on_episodes_saves_reloads_and_evaluates(tmp_path):
    learner, log = train("qmix", curriculum=[Stage("1", 0.03, 80), Stage("2", 0.05, 40)], output=tmp_path,
                         eval_episodes=1, replay=0.5, qmix=TINY_RNN, **MAP, **META_MAP)
    assert learner.recurrent and log["updates"], "no recurrent update ran"
    reloaded, saved = load_checkpoint(tmp_path / "model.pt")
    assert reloaded.recurrent
    for name, tensor in learner.state_dict().items():
        assert torch.equal(tensor, reloaded.state_dict()[name]), name
    policy = trained_policy(reloaded, saved)
    results = evaluation_suite(policy, saved["env_config"], [("1", 0.03)], episodes=2, seed=0)
    assert 0.0 <= results["1@0.03"]["contained_fraction"] <= 1.0


def test_recurrent_update_masks_padding_of_shorter_episodes():
    from fighting_fire_together.qmix import RecurrentQMIXLearner

    sizes, counts = {"0": 6, "1": 6}, {"0": 2, "1": 2}
    learner = RecurrentQMIXLearner(sizes, counts, config=TINY_RNN)

    def step(t, done):
        obs = {k: torch.cat([torch.full((4,), float(t)), torch.ones(2)]) for k in sizes}
        return {"states": obs, "actions": {"0": 0, "1": 1}, "reward": 1.0, "next_states": obs, "done": done}

    short, long = [step(0, False), step(1, True)], [step(t, t == 4) for t in range(5)]
    _, _, _, rewards, dones, mask = learner._sequences([short, long])
    assert mask.tolist() == [[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]] and dones[0, 1] == 1 and rewards[0, 2] == 0
    stats = learner.update_episodes([short, long])
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())


def test_checkpoints_from_before_the_recurrent_default_load_as_feed_forward(tmp_path):
    train("qmix", curriculum=[Stage("1", 0.03, 32)], output=tmp_path, eval_episodes=1, qmix=TINY, **MAP)
    saved = torch.load(tmp_path / "model.pt", map_location="cpu", weights_only=True)
    del saved["qmix"]["recurrent"], saved["qmix"]["keep_buffer"]  # As saved before these options.
    torch.save(saved, tmp_path / "model.pt")
    learner, _ = load_checkpoint(tmp_path / "model.pt")
    assert not learner.recurrent and not learner.config.keep_buffer


def test_scout_reward_adds_the_scouts_search_rewards_to_the_team_reward(tmp_path):
    from fighting_fire_together.studies.meta_map import arm_spec, qmix_config

    config = QMIXConfig(**{**TINY.__dict__, "scout_reward": True})
    _, log = train("qmix", curriculum=[Stage("1", 0.03, 32)], output=tmp_path, eval_episodes=1,
                   qmix=config, explore_weight=0.02, spot_weight=0.5, **MAP)
    assert log["reward"] == "task_reward + scout search"
    assert qmix_config("qmix-scouts", "qmix_scout_reward").scout_reward
    assert not qmix_config("qmix-scouts", "qmix").scout_reward
    assert arm_spec("qmix-scouts", "qmix_scouts_move")[1]["scouts_always_move"]
