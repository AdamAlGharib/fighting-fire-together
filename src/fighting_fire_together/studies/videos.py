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

    outputs/videos/unseen/<scenario>/<outcome>_seed<episode>_<ippo|mappo>.gif
    outputs/videos/unseen/index.md   models, outcome counts, and which episodes were filmed

    python -m fighting_fire_together.studies.videos     (after studies.reevaluation --run on every model)
"""

import json
import shutil
import statistics
from pathlib import Path

import numpy as np

from fighting_fire_together.studies.reevaluation import EPISODES, HELD_OUT, SEED

from fighting_fire_together.curriculum import scenario_label
from fighting_fire_together.env import BURNING, base_env_config, make_env
from fighting_fire_together.evaluation import run_episodes, seed_everything
from fighting_fire_together.policies import trained_policy
from fighting_fire_together.training import load_checkpoint
from fighting_fire_together.video import GifRecorder

ROOT = Path("outputs/runs/200k")
OUT = Path("outputs/videos/unseen")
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


runs = [p.parent for p in ROOT.glob("*/*_seed*/reeval.json")]
algorithm = {r: json.loads((r / "training.json").read_text())["algorithm"] for r in runs}
chosen = {
    "ippo": max((r for r in runs if algorithm[r] == "ippo"), key=unseen_score),
    "mappo": max((r for r in runs if algorithm[r] != "ippo"), key=unseen_score),
}
models = {family: load_checkpoint(run / "model.pt") for family, run in chosen.items()}

if OUT.exists():
    shutil.rmtree(OUT)  # Regenerated from scratch each time.
OUT.mkdir(parents=True)
lines = ["# GIFs: best IPPO vs best MAPPO on the unseen scenarios", "",
         f"Unseen scenarios: {', '.join(UNSEEN)} (spread rates never trained on).", "",
         "## Models", "",
         "Best = the single model (any arm and seed) with the highest mean contained fraction over "
         f"the unseen scenarios in the {EPISODES}-episode re-evaluation. Its arm's mean over seeds "
         "is shown too, since one seed can be far from typical.", ""]
for family, run in chosen.items():
    siblings = [r for r in runs if arm_of(r) == arm_of(run)]
    lines.append(f"- **{family.upper()}**: `{run}`: {unseen_score(run):.0%} unseen contained; "
                 f"arm `{arm_of(run)}` averages {statistics.mean(map(unseen_score, siblings)):.0%} "
                 f"over {len(siblings)} seeds.")
lines += ["", "## Episodes", "",
          f"Both models play the same {EPISODES} episodes per scenario (seeds {SEED}-"
          f"{SEED + EPISODES - 1}). Trivial starts (an extinguisher within {TRIVIAL_DISTANCE} tiles of "
          "a fire) are dropped; the rest are grouped by outcome, and the first episode of each group "
          "is filmed with both models. Counts show how common each outcome is.", ""]

for scenario in HELD_OUT:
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
        groups["both" if m and i else "mappo_only" if m else "ippo_only" if i else "neither"].append(seed)
    kept = EPISODES - len(trivial)
    lines.append(f"### {label}")
    lines.append(f"{len(trivial)} trivial starts dropped; of the other {kept}: " + ", ".join(
        f"{g.replace('_', ' ')} {len(groups[g])}" for g in GROUPS) + ".")
    for group in GROUPS:
        if not groups[group]:
            continue
        seed = groups[group][0]
        for family, (learner, saved) in models.items():
            folder = OUT / label / "tmp"
            recorder = GifRecorder(folder, title=f"{family.upper()} {chosen[family].name}  |  {group}")
            run_episodes(trained_policy(learner, saved), saved["env_config"], scenario,
                         episodes=1, seed=seed, recorder=recorder)
            for path in recorder.paths:
                path.rename(OUT / label / f"{group}_seed{seed}_{family}.gif")
            shutil.rmtree(folder, ignore_errors=True)
        lines.append(f"- {group.replace('_', ' ')}: episode {seed} -> `{label}/{group}_seed{seed}_*.gif`")
    lines.append("")
    print(f"[videos] {label}: " + ", ".join(f"{g} {len(groups[g])}" for g in GROUPS)
          + f" (trivial {len(trivial)})", flush=True)

(OUT / "index.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
