"""Re-evaluate finished runs on a larger, fresh test set (report notes 4.10-4.20).

Training-time evaluations use 20 episodes per scenario from seed 10000, on the
curriculum scenarios themselves: fixed ignition tiles (stages 1-3) and fixed
buildings, so only spawns, the random-stage ignition, and spread randomness
differ from training. This script plays each final checkpoint on

- the four trained scenarios, 100 episodes each from seed 20000 (never used before), and
- three held-out scenarios with spread rates no stage was trained on:
  2@0.08 and 3@0.08 (fixed ignitions, faster spread) and random@0.10.

    python -m fighting_fire_together.studies.reevaluation --run outputs/runs/200k/cluster-study/memory_seed7
    python -m fighting_fire_together.studies.reevaluation --summarize cluster-study ippo-cluster-study

``--run`` writes ``reeval.json`` in the run folder; ``--summarize`` reads every
``<study>/<arm>_seed<seed>/reeval.json`` and writes ``runs/<budget>/reevaluation/summary.md``
(``summary-<study>.md`` when summarizing a single study, so studies at one budget do not overwrite each other)
with random and oracle references on the same episodes.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from fighting_fire_together.curriculum import scenario_label
from fighting_fire_together.env import base_env_config
from fighting_fire_together.evaluation import evaluation_suite
from fighting_fire_together.paths import RUNS
from fighting_fire_together.policies import OraclePolicy, RandomPolicy, trained_policy
from fighting_fire_together.training import load_checkpoint

TRAINED = [("1", 0.03), ("2", 0.05), ("3", 0.06), ("random", 0.08)]
HELD_OUT = [("2", 0.08), ("3", 0.08), ("random", 0.10)]
# Three fires at random tiles: an ignition layout the fixed stages never show. Unseen for every
# arm except those whose curriculum includes it (work-splitting study, 4.15).
LAYOUT = [("random3", 0.06)]
SCENARIOS = TRAINED + HELD_OUT + LAYOUT
EPISODES = 100
SEED = 20000
ROOT = RUNS / "200k"
# (better, baseline) pairs to compare per seed, when both arms exist.
PAIRS = [
    # Communication and centralized training (4.10-4.11, and on the final environment 4.20).
    ("memory_critic", "nearest"), ("memory", "nearest"), ("view", "nearest"),
    ("memory", "view"), ("view_critic", "view"), ("memory_critic", "memory"),
    ("memory_critic", "view_critic"), ("ippo_memory", "ippo_nearest"),
    ("memory_critic", "ippo_memory"), ("memory", "ippo_memory"), ("nearest", "ippo_nearest"),
    # Clustering ablation (4.20): clusters vs remembered single tiles; those vs one-tile reports.
    ("memory_critic", "memory_tiles"), ("memory_tiles", "nearest"),
    # QMIX (4.20): against the PPO setups; recurrent vs feed-forward; the first implementation's tuning.
    ("memory_critic", "qmix"), ("qmix", "ippo_memory"), ("qmix", "memory"), ("qmix", "qmix_ff"),
    ("qmix_ff", "qmix_clear"), ("qmix_buffer", "qmix_clear"), ("qmix_epsilon", "qmix_clear"),
    ("qmix_target", "qmix_clear"),
    # QMIX scouts: their search rewards in the team reward; scouts that cannot stay put.
    ("qmix_scout_reward", "qmix"), ("qmix_scouts_move", "qmix"),
    # Learned-message vocabulary; against hand-coded reports (no-clusters' memory_critic).
    ("learned_16", "learned_5"), ("memory_critic", "learned_5"), ("memory_critic", "learned_16"),
    # Held learned messages (symbol 0 silence; last message kept with age and sender position).
    ("learned_16_held", "learned_16"), ("memory_critic", "learned_16_held"),
    # Held-message variants (message-held-variants), each against the held control.
    *[(f"held_{name}", "learned_16_held") for name in ("no_position", "two_symbols", "pointing")],
    ("memory_critic", "held_pointing"),
    # Communication: each message mode within an algorithm, and the algorithms within a mode.
    *[pair for name in ("ippo", "mappo", "qmix") for pair in (
        (f"{name}_hand", f"{name}_none"), (f"{name}_learned", f"{name}_none"),
        (f"{name}_hand", f"{name}_learned"))],
    *[pair for mode in ("none", "hand", "learned") for pair in (
        (f"mappo_{mode}", f"ippo_{mode}"), (f"mappo_{mode}", f"qmix_{mode}"),
        (f"qmix_{mode}", f"ippo_{mode}"))],
    # Work splitting (4.15).
    ("rebalanced", "memory_critic"),
    # Scout search (4.16): each scout fix against the control.
    *[(arm, "memory_critic") for arm in ("scouts_move", "scouts_explore", "scouts_explore_move",
                                         "scouts_explore_high", "scouts_coverage",
                                         "scouts_explore_move_mid", "scouts_explore_move_high")],
    # Houses (4.17-4.19): house-aware options against the control and on top of the scout fix.
    ("threat_reports", "memory_critic"), ("scouts", "memory_critic"),
    ("scouts_threat", "scouts"), ("scouts_penalty", "scouts"), ("scouts_threat_penalty", "scouts"),
    ("scouts_threat", "memory_critic"), ("scouts_threat", "threat_reports"),
]
# Outcomes summarized per arm: (reeval.json key, title, scale for display, unit of differences).
METRICS = [("contained_fraction", "Contained", 100, "points"),
           ("buildings_saved", "Houses saved per episode", 1, "houses")]
T_975 = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26}


def describe(label: str) -> str:
    """Column title for a scenario label: "2@0.05" -> "2 fires, spread 0.05 (trained)"."""
    stage, alpha = label.split("@")
    count = stage[len("random"):] if stage.startswith("random") else stage
    fires = f"{count or 1} fire{'s' if count not in ('', '1') else ''}"
    if stage.startswith("random"):
        fires += " at random tiles" if count else " at a random tile"
    kind = {**{scenario_label(*s): "trained" for s in TRAINED},
            **{scenario_label(*s): "unseen" for s in HELD_OUT},
            **{scenario_label(*s): "random layout" for s in LAYOUT}}.get(label, "other")
    return f"{fires}, spread {alpha} ({kind})"


def study_path(study: str) -> Path:
    """A study folder: "cluster-study" (under 200k) or "<budget>/<study>", e.g. "300k/work-splitting"."""
    return RUNS / study if "/" in study else ROOT / study


def output_dir(studies: list[str]) -> Path:
    """reevaluation/ under the studies' budget folder (200k unless they all share another)."""
    budgets = {study_path(s).parent for s in studies}
    return (budgets.pop() if len(budgets) == 1 else ROOT) / "reevaluation"


def evaluate_run(run: Path) -> None:
    learner, saved = load_checkpoint(run / "model.pt")
    results = evaluation_suite(
        trained_policy(learner, saved), saved["env_config"], SCENARIOS, EPISODES, SEED
    )
    record = {"episodes": EPISODES, "seed": SEED, "held_out": [f"{s}@{a}" for s, a in HELD_OUT],
              "results": results}
    (run / "reeval.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v["contained_fraction"] for k, v in results.items()}), flush=True)


def references(env_config: dict) -> dict[str, dict]:
    """Random movement and the oracle on the same episodes (base environment)."""
    base = base_env_config(env_config)
    return {name: evaluation_suite(policy, base, SCENARIOS, EPISODES, SEED)
            for name, policy in [("random", RandomPolicy()), ("oracle", OraclePolicy())]}


def summarize(studies: list[str]) -> str:
    results: dict[str, dict[int, dict[str, dict]]] = defaultdict(dict)
    env_config = None
    for study in studies:
        for path in sorted(study_path(study).glob("*_seed*/reeval.json")):
            arm, seed = re.fullmatch(r"(.+)_seed(\d+)", path.parent.name).groups()
            results[arm][int(seed)] = json.loads(path.read_text())["results"]
            if env_config is None:
                env_config = json.loads((path.parent / "training.json").read_text()).get(
                    "env_config")
    if not results:
        raise SystemExit("no reeval.json found")
    present = {k for by_seed in results.values() for r in by_seed.values() for k in r}
    labels = [k for k in map(lambda s: scenario_label(*s), SCENARIOS) if k in present]
    head = ("| study | " + " | ".join(describe(k) for k in labels)
            + " |\n|---|" + "---|" * len(labels))
    refs = references(env_config) if env_config else {}

    def value(r: dict, k: str, metric: str) -> float | None:
        return r[k][metric] if k in r and metric in r[k] else None

    lines = [f"# Re-evaluation: {EPISODES} episodes per scenario from seed {SEED}", "",
             f"Studies: {', '.join(studies)}. Unseen: spread rates never trained on; random "
             "layout: three fires at random tiles (trained only by curricula that include it). "
             "'-': not evaluated for that run (re-evaluated before the scenario was added)."]
    for metric, title, scale, unit in METRICS:
        fmt = "{:.0f}" if scale == 100 else "{:.2f}"
        pct = "%" if scale == 100 else ""
        lines += ["", f"## {title} (mean ± sd over seeds)", "", head]
        for arm, by_seed in results.items():
            cells = []
            for k in labels:
                values = [scale * v for r in by_seed.values()
                          if (v := value(r, k, metric)) is not None]
                sd = statistics.stdev(values) if len(values) > 1 else 0.0
                cells.append(f"{fmt.format(statistics.mean(values))} ± {fmt.format(sd)}{pct}"
                             if values else "-")
            lines.append(f"| {arm} (n={len(by_seed)}) | " + " | ".join(cells) + " |")
        for name, ref in refs.items():
            lines.append(f"| {name} (reference) | " + " | ".join(
                f"{fmt.format(scale * ref[k][metric])}{pct}" for k in labels) + " |")

    lines += ["", f"## Per seed: contained out of {EPISODES}", ""]
    for arm, by_seed in results.items():
        seeds = sorted(by_seed)
        lines.append(f"- `{arm}` (seeds {'/'.join(map(str, seeds))}): " + ", ".join(
            f"{k} " + "/".join(str(round(EPISODES * by_seed[s][k]["contained_fraction"]))
                               for s in seeds)
            for k in labels if all(k in by_seed[s] for s in seeds)))

    for metric, title, scale, unit in METRICS:
        rows = []
        for better, base in PAIRS:
            if better not in results or base not in results:
                continue
            seeds = sorted(set(results[better]) & set(results[base]))
            cells = []
            for k in labels:
                diffs = [scale * (a - b) for s in seeds
                         if (a := value(results[better][s], k, metric)) is not None
                         and (b := value(results[base][s], k, metric)) is not None]
                if not diffs:
                    cells.append("-")
                    continue
                mean = statistics.mean(diffs)
                half = (T_975.get(len(diffs) - 1, 2.0) * statistics.stdev(diffs)
                        / len(diffs) ** 0.5 if len(diffs) > 1 else float("nan"))
                up, down = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
                mark = "**" if len(diffs) > 1 and abs(mean) > half else ""
                fmt = "{:+.0f} ± {:.0f}" if scale == 100 else "{:+.2f} ± {:.2f}"
                cells.append(f"{mark}{fmt.format(mean, half)}{mark} ({up}/{down})")
            rows.append(f"| `{better}` − `{base}` | " + " | ".join(cells) + " |")
        if rows:
            lines += ["", f"## Paired differences: {title.lower()} ({unit}; 95% CI over seeds; "
                      "seeds better/worse)", "", head.replace("| study |", "| comparison |", 1),
                      *rows]
    lines += ["", "Bold: the 95% confidence interval of the mean paired difference excludes 0."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path, help="Run folder with model.pt")
    group.add_argument("--summarize", nargs="+", metavar="STUDY",
                       help='Study folders under 200k, or "<budget>/<study>"')
    args = parser.parse_args()
    if args.run:
        evaluate_run(args.run)
        return
    output = output_dir(args.summarize)
    output.mkdir(parents=True, exist_ok=True)
    text = summarize(args.summarize)
    name = "summary.md" if len(args.summarize) > 1 else f"summary-{Path(args.summarize[0]).name}.md"
    (output / name).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
