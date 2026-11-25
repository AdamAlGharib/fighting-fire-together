import json

import pytest
import torch

from fighting_fire_together.__main__ import main
from fighting_fire_together.curriculum import Stage, parse_curriculum, parse_scenario
from fighting_fire_together.env import FightingFireTogetherEnv
from fighting_fire_together.evaluation import run_episodes, summarize
from fighting_fire_together.policies import LearnedPolicy, OraclePolicy, RandomPolicy
from fighting_fire_together.training import load_checkpoint, train

SMALL_ENV = {"size": 9, "max_steps": 20}


def test_parse_curriculum_and_scenarios():
    assert parse_curriculum("1@0.03:10, random:20") == [
        Stage("1", 0.03, 10),
        Stage("random", None, 20),
    ]
    assert parse_scenario("2@0.05") == ("2", 0.05)
    for bad in ("4:10", "1:0", "1", "1:ten", "1@fast:10", "1@2:10"):
        with pytest.raises(ValueError):
            parse_curriculum(bad)


def test_set_fire_stage_requires_stage_mode():
    env = FightingFireTogetherEnv(**SMALL_ENV)
    try:
        with pytest.raises(ValueError):
            env.set_fire_stage("2")
    finally:
        env.close()


@pytest.mark.parametrize("algorithm", ["ippo", "mappo"])
def test_curriculum_training_switches_stages_and_evaluates(tmp_path, algorithm):
    _, log = train(
        algorithm,
        curriculum=[Stage("1", 0.03, 40), Stage("2", None, 40)],
        output=tmp_path,
        rollout_steps=16,
        seed=3,
        eval_episodes=2,
        **SMALL_ENV,
    )
    stages_seen = [episode["scenario"] for episode in log["episodes"]]
    assert stages_seen[0] == "1@0.03" and "2" in stages_seen
    assert stages_seen == sorted(stages_seen)  # Never switches back.
    # One evaluation per stage boundary, each covering every curriculum scenario.
    assert [e["step"] for e in log["evaluations"]] == [48, 80]
    assert all(set(e["results"]) == {"1@0.03", "2"} for e in log["evaluations"])
    saved = json.loads((tmp_path / "training.json").read_text())
    assert saved["curriculum"] == [["1", 0.03, 40], ["2", None, 40]]


@pytest.mark.parametrize("algorithm", ["ippo", "mappo"])
def test_checkpoint_round_trip_and_reproducible_evaluation(tmp_path, algorithm):
    trained, _ = train(
        algorithm, curriculum=[Stage("1", None, 32)], output=tmp_path, rollout_steps=16,
        **SMALL_ENV,
    )
    learner, saved = load_checkpoint(tmp_path / "model.pt")
    assert type(learner) is type(trained)
    for key, actor in learner.actors.items():
        for loaded, original in zip(actor.parameters(), trained.actors[key].parameters()):
            torch.testing.assert_close(loaded, original)

    policy = LearnedPolicy(learner)
    # Evaluation during training must leave the training RNG streams untouched.
    torch.manual_seed(123)
    expected_next = torch.rand(1)
    torch.manual_seed(123)
    first = run_episodes(policy, saved["env_config"], ("1", None), episodes=2, seed=50)
    assert torch.rand(1) == expected_next
    second = run_episodes(policy, saved["env_config"], ("1", None), episodes=2, seed=50)
    assert first == second
    assert [r["seed"] for r in first] == [50, 51]


def test_oracle_contains_an_easy_fire_and_beats_random():
    config = {"size": 17, "fire_stage": "1"}
    scenario = ("1", 0.03)
    oracle = summarize(run_episodes(OraclePolicy(), config, scenario, episodes=3, seed=0))
    random = summarize(run_episodes(RandomPolicy(), config, scenario, episodes=3, seed=0))
    assert oracle["contained_fraction"] == 1.0
    assert oracle["task_reward"] > random["task_reward"]


def test_gif_recorder_writes_one_frame_per_state(tmp_path):
    import imageio.v3 as iio

    from fighting_fire_together.video import GifRecorder

    recorder = GifRecorder(tmp_path, fps=2)
    [record] = run_episodes(
        OraclePolicy(), SMALL_ENV, ("1", 0.03), episodes=1, seed=0, recorder=recorder
    )
    assert len(recorder.frames) == record["steps"] + 1  # After reset and every step.
    [path] = recorder.paths
    assert path.name == "1@0.03_seed0.gif"
    # The GIF encoder may merge identical consecutive frames, so only bound the count.
    assert 1 < len(iio.imread(path, index=None)) <= len(recorder.frames)


def test_command_line_train_then_evaluate(tmp_path, capsys):
    common = ["--size", "9", "--max-steps", "20"]
    main(
        ["train", "--algorithm", "mappo", "--curriculum", "1@0.03:32", "--rollout-steps", "16",
         "--eval-episodes", "1", "--output", str(tmp_path), *common]
    )
    capsys.readouterr()
    main(["evaluate", "--checkpoint", str(tmp_path / "model.pt"), "--episodes", "2"])
    report = json.loads(capsys.readouterr().out)
    assert set(report) == {"1@0.03"}
    main(["evaluate", "--policy", "oracle", "--scenarios", "1@0.03,random", "--episodes", "1",
          *common])
    assert set(json.loads(capsys.readouterr().out)) == {"1@0.03", "random"}
    main(["report", str(tmp_path)])
    table = capsys.readouterr().out.splitlines()
    assert table[0].startswith("| Step | Scenario | Task reward")
    assert table[2].startswith("| 32 | 1@0.03 |")
    assert (tmp_path / "training.png").stat().st_size > 0



@pytest.mark.parametrize("replay", [0.0, 0.5])
def test_replay_mixes_earlier_stages_into_later_ones(tmp_path, replay):
    _, log = train(
        "mappo",
        curriculum=[Stage("1", 0.03, 40), Stage("2", None, 200)],
        output=tmp_path,
        rollout_steps=16,
        eval_episodes=1,
        replay=replay,
        **SMALL_ENV,
    )
    later = [e for e in log["episodes"] if e["stage"] == "2"]
    replayed = [e for e in later if e["scenario"] == "1@0.03"]
    assert later and all(e["scenario"] in ("2", "1@0.03") for e in later)
    assert (len(replayed) > 0) == (replay > 0)
    assert log["replay"] == replay



def test_checkpoints_from_before_memory_removal_still_load(tmp_path):
    train("mappo", curriculum=[Stage("1", 0.03, 32)], output=tmp_path, rollout_steps=16,
          eval_episodes=1, **SMALL_ENV)
    saved = torch.load(tmp_path / "model.pt", weights_only=True)
    saved["ppo"].update(recurrent=False, chunk_length=16)
    saved["env_config"]["observe_previous_move"] = False
    torch.save(saved, tmp_path / "old.pt")
    load_checkpoint(tmp_path / "old.pt")
    saved["ppo"]["recurrent"] = True
    torch.save(saved, tmp_path / "recurrent.pt")
    with pytest.raises(ValueError, match="memory option"):
        load_checkpoint(tmp_path / "recurrent.pt")


def test_agent_coverage_gives_each_extinguisher_a_centralized_critic(tmp_path):
    options = {"coverage_weight": 0.1, "agent_coverage": True, "share_positions": True}
    train(
        "mappo",
        curriculum=[Stage("1", 0.03, 32)],
        output=tmp_path,
        rollout_steps=16,
        eval_episodes=1,
        **SMALL_ENV,
        **options,
    )
    learner, saved = load_checkpoint(tmp_path / "model.pt")
    assert set(learner.critics) == {"scouts", "extinguisher_2", "extinguisher_3", "extinguisher_4"}
    assert learner.groups["extinguisher_3"] == ["3"]
    run_episodes(LearnedPolicy(learner), saved["env_config"], ("1", 0.03), episodes=1, seed=0)


def test_runs_log_under_outputs_logs_or_inside_the_run_folder(tmp_path):
    from fighting_fire_together.paths import LOGS, budget_label, log_file, run_directory

    assert budget_label(100000) == "100k" and budget_label(500) == "500"
    run = run_directory("study/coord_cw0.5_seed7", 100000)
    assert run.as_posix() == "outputs/runs/100k/study/coord_cw0.5_seed7"
    assert log_file(run) == LOGS / "100k" / "study" / "coord_cw0.5_seed7.log"
    train("mappo", curriculum=[Stage("1", 0.03, 32)], output=tmp_path, rollout_steps=16,
          eval_episodes=1, **SMALL_ENV)
    assert "MAPPO: 32/32 steps" in (tmp_path / "train.log").read_text()
