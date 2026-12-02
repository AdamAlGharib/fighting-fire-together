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
TINY = QMIXConfig(batch_size=8, buffer_capacity=64, learning_starts=16, train_every=2,
                  target_update_interval=8, epsilon_decay_steps=32)
MAP = {"size": 9, "max_steps": 20}
META_MAP = {"variant": "clusters", "report_source": "memory", "global_critic_state": True,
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
    assert qmix_config("core-realistic", "qmix") == QMIXConfig()
    assert qmix_config("core-realistic", "memory_critic") is None
