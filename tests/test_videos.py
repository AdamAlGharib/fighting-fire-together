import json
from pathlib import Path

import imageio.v3 as iio

from fighting_fire_together.curriculum import Stage
from fighting_fire_together.studies import seed_ranking, side_by_side
from fighting_fire_together.training import load_checkpoint, train

MAP = {"size": 9, "max_steps": 12}


def test_seed_ranking_orders_seeds_by_containment_then_houses(tmp_path):
    for seed, contained, houses in ((7, 0.5, 2.0), (8, 0.9, 1.0), (9, 0.5, 3.0)):
        folder = tmp_path / f"mappo_hand_seed{seed}"
        folder.mkdir()
        results = {s: {"contained_fraction": contained, "buildings_saved": houses}
                   for s in ("3@0.06", "random3@0.06")}
        (folder / "reeval.json").write_text(json.dumps({"results": results}))
    assert seed_ranking.ranked(seed_ranking.seed_scores(tmp_path)["mappo_hand"]) == [8, 9, 7]
    assert seed_ranking.best_seed(tmp_path, "mappo_hand") == 8
    assert "| mappo_hand | 8 (90%) | 7 (50%) | 40 points |" in seed_ranking.summary(tmp_path)


def test_group_names():
    name = side_by_side.group_name
    assert name({"ippo": True, "mappo": True, "qmix": True}) == "all"
    assert name({"ippo": False, "mappo": True, "qmix": True}) == "mappo+qmix"
    assert name({"ippo": False, "mappo": False, "qmix": False}) == "none"


def test_side_by_side_gif_has_one_panel_per_algorithm_in_step(tmp_path):
    train("ippo", curriculum=[Stage("1", 0.03, 32)], output=tmp_path / "model", eval_episodes=1,
          random_spawn=True, **MAP)
    learner, saved = load_checkpoint(tmp_path / "model" / "model.pt")
    models = {a: (learner, saved, Path(f"{a}_hand_seed7")) for a in side_by_side.ALGORITHMS}
    path = tmp_path / "1@0.03" / "all_seed20000.gif"
    side_by_side.film(models, ("1", 0.03), 20000, path)
    frames = iio.imread(path)
    single = 600  # GifRecorder's panel width in pixels.
    assert frames.shape[2] == len(side_by_side.ALGORITHMS) * single
    assert not (tmp_path / "1@0.03" / "tmp").exists()
