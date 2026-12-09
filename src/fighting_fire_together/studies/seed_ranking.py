"""Best and worst training seed of every arm of a study, from the 100-episode re-evaluation.

A seed's score is its contained fraction averaged over every re-evaluation scenario (trained,
unseen spread rates, three fires at random tiles; ``studies.reevaluation``), with houses saved
per episode as the tie-break. Writes ``<study>/seed_ranking.md``:

    python -m fighting_fire_together.studies.seed_ranking 350k/communication
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

from fighting_fire_together.paths import RUNS


def seed_scores(study: Path) -> dict[str, dict[int, tuple[float, float]]]:
    """arm -> seed -> (mean contained fraction, mean houses saved) over all scenarios."""
    scores: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
    for path in sorted(study.glob("*_seed*/reeval.json")):
        arm, seed = path.parent.name.rsplit("_seed", 1)
        results = json.loads(path.read_text())["results"].values()
        scores[arm][int(seed)] = (statistics.mean(r["contained_fraction"] for r in results),
                                  statistics.mean(r["buildings_saved"] for r in results))
    return dict(scores)


def ranked(seeds: dict[int, tuple[float, float]]) -> list[int]:
    """Seeds from best to worst."""
    return sorted(seeds, key=lambda seed: seeds[seed], reverse=True)


def best_seed(study: Path, arm: str) -> int:
    return ranked(seed_scores(study)[arm])[0]


def summary(study: Path) -> str:
    lines = [f"# Seed ranking: {study.relative_to(RUNS) if study.is_relative_to(RUNS) else study}",
             "", "Score: contained, averaged over every re-evaluation scenario (100 episodes "
             "each); tie-break: houses saved per episode. Definitions: `studies/seed_ranking.py`.",
             "", "| arm | best seed | worst seed | spread (best − worst) | all seeds, best first |",
             "|---|---|---|---|---|"]
    for arm, seeds in seed_scores(study).items():
        order = ranked(seeds)
        best, worst = order[0], order[-1]
        everyone = ", ".join(f"{s} ({100 * seeds[s][0]:.0f}%)" for s in order)
        lines.append(f"| {arm} | {best} ({100 * seeds[best][0]:.0f}%) | {worst} "
                     f"({100 * seeds[worst][0]:.0f}%) | "
                     f"{100 * (seeds[best][0] - seeds[worst][0]):.0f} points | {everyone} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("study", help="Study folder under outputs/runs, e.g. 350k/communication")
    args = parser.parse_args(argv)
    study = RUNS / args.study
    (study / "seed_ranking.md").write_text(summary(study))
    print(summary(study))


if __name__ == "__main__":
    main()
