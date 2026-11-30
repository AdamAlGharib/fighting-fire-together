"""The studies package: registry of the meta-map studies and the analysis tools."""

import pytest

from fighting_fire_together.studies.meta_map import STUDIES, arm_spec, run_folder, study_budget


def test_study_arms_share_one_budget_and_list_their_folders():
    for study in STUDIES:
        study_budget(study)  # Raises if a study's arms differ in budget.
    assert study_budget("cluster-study") == 200_000
    assert study_budget("work-splitting") == 300_000
    _, _, stages, _ = arm_spec("work-splitting", "rebalanced")
    steps = {stage.label: stage.steps for stage in stages}
    assert steps["3@0.06"] + steps["random3@0.06"] == 150_000  # Half the budget on three fires.
    assert min(steps.values()) >= 45_000
    assert run_folder("work-splitting", "rebalanced", 7).parts[-3:] == (
        "300k", "work-splitting", "rebalanced_seed7")


def test_every_registered_arm_builds_its_environment():
    from fighting_fire_together.env import base_env_config, make_env
    from fighting_fire_together.studies.meta_map import SETTINGS

    for study, arms in STUDIES.items():
        for arm in arms:
            _, options, stages, _ = arm_spec(study, arm)
            config = {**SETTINGS["env_config"], **options, "fire_stage": stages[0].fire_stage}
            env = make_env(**config)
            env.reset(seed=0)
            env.close()
            assert "variant" not in base_env_config(config)


@pytest.mark.parametrize("source", ["movement", "learned"])
def test_diagnostics_decode_moves_of_intent_actions(tmp_path, source):
    from fighting_fire_together.curriculum import Stage
    from fighting_fire_together.studies.diagnostics import diagnose
    from fighting_fire_together.training import train

    options = {"variant": "intent", "intent_source": source, "report_source": "memory",
               "global_critic_state": True, "share_positions": True, "agent_coverage": True}
    train("mappo_global", curriculum=[Stage("1", 0.03, 32)], output=tmp_path, rollout_steps=16,
          eval_episodes=1, size=9, max_steps=20, **options)
    assert "Extinguisher movement turns" in diagnose(tmp_path / "model.pt", 1, 0, True)
