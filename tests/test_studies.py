"""The studies package: registry of the meta-map studies and the analysis tools."""

import numpy as np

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


def test_behaviour_measures_every_role_for_any_policy():
    from fighting_fire_together.studies import behaviour
    from fighting_fire_together.studies.meta_map import FINAL_SETUP, SETTINGS

    config = {**SETTINGS["env_config"], **FINAL_SETUP, "max_steps": 30}
    for policy in (behaviour.RandomPolicy(), behaviour.GreedyScoutPolicy()):
        recorder = behaviour.BehaviourRecorder()
        from fighting_fire_together.evaluation import run_episodes
        run_episodes(policy, config, ("3", 0.06), episodes=2, seed=0, recorder=recorder)
        for metric in ("idle", "at_wall", "rescanned", "stale_cells", "attended"):
            values = recorder.values[metric]
            assert values and all(v >= 0 for v in values)
        assert sum(len(v) for v in recorder.houses.values()) == 2 * 3  # Every house, every episode.


def test_greedy_scout_searches_more_than_random_movement():
    from fighting_fire_together.studies import behaviour
    from fighting_fire_together.studies.meta_map import FINAL_SETUP, SETTINGS

    config = {**SETTINGS["env_config"], **FINAL_SETUP, "max_steps": 40, "alpha": 0.0}
    rescanned = {}
    for name, policy in (("random", behaviour.RandomPolicy()), ("greedy", behaviour.GreedyScoutPolicy())):
        recorder = behaviour.BehaviourRecorder()
        from fighting_fire_together.evaluation import run_episodes
        run_episodes(policy, config, ("1", 0.0), episodes=2, seed=0, recorder=recorder)
        rescanned[name] = sum(recorder.values["rescanned"])
    assert rescanned["greedy"] > rescanned["random"]


def test_separate_fires_are_connected_burning_regions():
    from fighting_fire_together.studies.behaviour import separate_fires

    burning = np.zeros((7, 7), dtype=bool)
    burning[1, 1] = burning[2, 2] = True  # Touching at a corner: one fire.
    burning[4, 4] = burning[4, 5] = True  # [y, x]: tiles (4, 4) and (5, 4).
    assert sorted(sorted(fire) for fire in separate_fires(burning)) == [[(1, 1), (2, 2)], [(4, 4), (5, 4)]]
