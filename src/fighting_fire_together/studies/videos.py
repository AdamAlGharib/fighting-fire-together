"""Representative GIFs: best IPPO vs best MAPPO on the three unseen scenarios.

Models: the single IPPO and single MAPPO model (any arm and seed) with the highest mean
contained fraction over the unseen scenarios in the 100-episode re-evaluation (reeval.json
from ``studies.reevaluation``): the models that adapt best to spread rates never trained on.

Episodes, per unseen scenario:
1. Both models play the same 100 re-evaluation episodes (seeds 20000-20099).
2. Trivial starts are dropped: an extinguisher begins within 2 tiles (Chebyshev) of a
   burning tile, so one move and the 3x3 suppression put the fire out.
3. The remaining episodes are grouped by outcome: both contain, MAPPO only, IPPO only,
   neither. The first episode of each non-empty group is filmed with both models.

    <output>/<scenario>/<outcome>_seed<episode>_<ippo|mappo>.gif
    <output>/index.md   models, outcome counts, and which episodes were filmed

Run after ``studies.reevaluation --run`` on every model:

    python -m fighting_fire_together.studies.videos
    python -m fighting_fire_together.studies.videos \
        --root outputs/runs/350k --output outputs/videos/350k

The default (the 200k runs of report notes 4.11) uses cluster reports, which load on commit
199bd7d only; that set is archived in ``outputs/archive/videos-200k-old-fire/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
from pathlib import Path

import numpy as np

from fighting_fire_together.curriculum import scenario_label
from fighting_fire_together.env import BURNING, base_env_config, make_env
from fighting_fire_together.evaluation import run_episodes, seed_everything
from fighting_fire_together.paths import RUNS, VIDEOS
from fighting_fire_together.policies import trained_policy
from fighting_fire_together.studies.reevaluation import EPISODES, HELD_OUT, SEED
from fighting_fire_together.training import load_checkpoint
from fighting_fire_together.video import GifRecorder

ROOT = RUNS / "200k"
OUTPUT = VIDEOS / "unseen"
UNSEEN = [scenario_label(s, a) for s, a in HELD_OUT]
TRIVIAL_DISTANCE = 2
GROUPS = ["both", "mappo_only", "ippo_only", "neither"]


def unseen_score(run: Path) -> float:
    results = json.loads((run / "reeval.json").read_text())["results"]
    return statistics.mean(results[k]["contained_fraction"] for k in UNSEEN)


def arm_of(run: Path) -> str:
    return run.name.rsplit("_seed", 1)[0]


def trivial_seeds(env_config: dict, scenario: tuple) -> set[int]:
    """Episode seeds whose start puts an extinguisher within TRIVIAL_DISTANCE of a fire."""
    stage, alpha = scenario
    env = make_env(**{**base_env_config(env_config), "fire_stage": stage, "alpha": alpha})
    trivial = set()
    try:
        for seed in range(SEED, SEED + EPISODES):
            seed_everything(seed)  # As run_episodes does before each reset.
            env.reset(seed=seed)
            ys, xs = np.nonzero(env.tree_states() == BURNING)
            fires = np.stack([xs, ys], axis=1)
            extinguishers = np.asarray(
                [env.agent_position(i) for i in range(env.scout_count, env.agent_count)])
            gaps = np.abs(extinguishers[:, None, :] - fires[None, :, :]).max(axis=-1)
            if gaps.min() <= TRIVIAL_DISTANCE:
                trivial.add(seed)
    finally:
        env.close()
    return trivial


def choose_models(root: Path) -> tuple[list[Path], dict[str, Path]]:
    """Every re-evaluated run under ``root``, and the best IPPO and best MAPPO run among them."""
    runs = [p.parent for p in root.glob("*/*_seed*/reeval.json")]
    algorithm = {r: json.loads((r / "training.json").read_text())["algorithm"] for r in runs}
    chosen = {
        "ippo": max((r for r in runs if algorithm[r] == "ippo"), key=unseen_score),
        "mappo": max((r for r in runs if algorithm[r].startswith("mappo")), key=unseen_score),
    }
    return runs, chosen


def make_videos(root: Path, output: Path) -> None:
    runs, chosen = choose_models(root)
    models = {family: load_checkpoint(run / "model.pt") for family, run in chosen.items()}
    if output.exists():
        shutil.rmtree(output)  # Regenerated from scratch each time.
    output.mkdir(parents=True)
    lines = ["# GIFs: best IPPO vs best MAPPO on the unseen scenarios", "",
             f"Unseen scenarios: {', '.join(UNSEEN)} (spread rates never trained on).", "",
             "## Models", "",
             "Best = the single model (any arm and seed) with the highest mean contained "
             f"fraction over the unseen scenarios in the {EPISODES}-episode re-evaluation. Its "
             "arm's mean over seeds is shown too, since one seed can be far from typical.", ""]
    for family, run in chosen.items():
        siblings = [r for r in runs if arm_of(r) == arm_of(run)]
        arm_mean = statistics.mean(map(unseen_score, siblings))
        lines.append(f"- **{family.upper()}**: `{run}`: {unseen_score(run):.0%} unseen contained; "
                     f"arm `{arm_of(run)}` averages {arm_mean:.0%} over {len(siblings)} seeds.")
    lines += ["", "## Episodes", "",
              f"Both models play the same {EPISODES} episodes per scenario (seeds {SEED}-"
              f"{SEED + EPISODES - 1}). Trivial starts (an extinguisher within {TRIVIAL_DISTANCE} "
              "tiles of a fire) are dropped; the rest are grouped by outcome, and the first "
              "episode of each group is filmed with both models. Counts show how common each "
              "outcome is.", ""]
    for scenario in HELD_OUT:
        lines += film_scenario(scenario, models, chosen, output)
    (output / "index.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def film_scenario(scenario: tuple, models: dict, chosen: dict[str, Path],
                  output: Path) -> list[str]:
    """Group one scenario's episodes by outcome and film the first of each group; index lines."""
    label = scenario_label(*scenario)
    trivial = trivial_seeds(models["mappo"][1]["env_config"], scenario)
    contained = {}
    for family, (learner, saved) in models.items():
        records = run_episodes(trained_policy(learner, saved), saved["env_config"], scenario,
                               episodes=EPISODES, seed=SEED)
        contained[family] = {SEED + i: r["contained"] for i, r in enumerate(records)}
    groups: dict[str, list[int]] = {g: [] for g in GROUPS}
    for seed in range(SEED, SEED + EPISODES):
        if seed in trivial:
            continue
        m, i = contained["mappo"][seed], contained["ippo"][seed]
        outcome = "both" if m and i else "mappo_only" if m else "ippo_only" if i else "neither"
        groups[outcome].append(seed)
    lines = [f"### {label}", f"{len(trivial)} trivial starts dropped; of the other "
             f"{EPISODES - len(trivial)}: "
             + ", ".join(f"{g.replace('_', ' ')} {len(groups[g])}" for g in GROUPS) + "."]
    for group in GROUPS:
        if not groups[group]:
            continue
        seed = groups[group][0]
        for family, (learner, saved) in models.items():
            folder = output / label / "tmp"
            title = f"{family.upper()} {chosen[family].name}  |  {group}"
            recorder = GifRecorder(folder, title=title)
            run_episodes(trained_policy(learner, saved), saved["env_config"], scenario,
                         episodes=1, seed=seed, recorder=recorder)
            for path in recorder.paths:
                path.rename(output / label / f"{group}_seed{seed}_{family}.gif")
            shutil.rmtree(folder, ignore_errors=True)
        lines.append(f"- {group.replace('_', ' ')}: episode {seed} -> "
                     f"`{label}/{group}_seed{seed}_*.gif`")
    print(f"[videos] {label}: " + ", ".join(f"{g} {len(groups[g])}" for g in GROUPS)
          + f" (trivial {len(trivial)})", flush=True)
    return [*lines, ""]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="Studies whose re-evaluated runs compete (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=OUTPUT,
                        help="Replaced by the new GIFs and index.md (default: %(default)s)")
    args = parser.parse_args(argv)
    make_videos(args.root, args.output)


if __name__ == "__main__":
    main()
