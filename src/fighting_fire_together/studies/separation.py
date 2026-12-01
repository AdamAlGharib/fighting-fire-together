"""Division of labour: do extinguishers split between separate fires? (report notes 4.14)

Plays each final checkpoint on the multi-fire scenarios (two and three fixed ignitions,
trained and unseen spread rates), 50 episodes each from seed 20000, and at every step on
which the true fire forms at least two clusters (``clustering.cluster_fires``, radius 2)
records, for the extinguishers:

- spread:     distinct clusters that are some extinguisher's closest, divided by
              min(clusters, extinguishers); 1 = every extinguisher on its own cluster
              (or every cluster attended), lower = bunched on fewer clusters.
- all_on_one: share of those steps on which every extinguisher's closest cluster is the same.
- attended:   share of clusters with an extinguisher within ATTEND_MOVES moves of having its
              centre in the 3x3 suppression square: is somebody actually working each fire?
              Spread alone rewards scattering (agents far apart are closest to different
              clusters), so read it together with attended and the random/oracle references.
- doubled:    share of those steps on which two or more extinguishers work the same cluster
              (it is the closest cluster of each, within ATTEND_MOVES) while another cluster has
              nobody within ATTEND_MOVES: the "piling on" failure of division of labour.
- away:       share of extinguishers within ATTEND_MOVES of no cluster at all, on steps with an
              unattended cluster: the "not there yet / wandering" failure.

Measured on the true fire, not on each arm's own reports, so every arm is scored alike.
"Closest" counts moves until the cluster centre is inside the 3x3 suppression square.

    python -m fighting_fire_together.studies.separation --run outputs/runs/200k/cluster-study/memory_critic_seed7
    python -m fighting_fire_together.studies.separation --summarize cluster-study source-study intent-study

``--run`` writes ``separation.json`` in the run folder; ``--summarize`` writes
``runs/<budget>/separation/summary.md`` (``summary-<study>.md`` for a single study; mean ± sd over seeds per arm, with random movement and
the oracle on the same episodes as references).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from fighting_fire_together.clustering import cluster_fires
from fighting_fire_together.curriculum import scenario_label
from fighting_fire_together.env import BURNING, base_env_config
from fighting_fire_together.evaluation import run_episodes
from fighting_fire_together.paths import RUNS
from fighting_fire_together.policies import LearnedPolicy, OraclePolicy, RandomPolicy
from fighting_fire_together.training import load_checkpoint

SCENARIOS = [("2", 0.05), ("3", 0.06), ("2", 0.08), ("3", 0.08), ("random3", 0.06)]
UNSEEN = {("2", 0.08), ("3", 0.08)}
LAYOUT = {("random3", 0.06)}  # Three fires at random tiles (see studies.reevaluation.LAYOUT).
EPISODES = 50
SEED = 20000
RADIUS = 2
ATTEND_MOVES = 2
METRICS = ("spread", "all_on_one", "attended", "doubled", "away")
ROOT = RUNS / "200k"


def study_path(study: str) -> Path:
    """A study folder: "cluster-study" (under 200k) or "<budget>/<study>"."""
    return RUNS / study if "/" in study else ROOT / study


class SeparationRecorder:
    """Evaluation recorder (see ``evaluation.Recorder``) that scores every multi-cluster step."""

    def __init__(self) -> None:
        self.spread: list[float] = []
        self.all_on_one: list[float] = []
        self.attended: list[float] = []
        self.doubled: list[float] = []
        self.away: list[float] = []
        self.steps = 0

    def begin(self, env, scenario: str, seed: int) -> None:
        self.capture(env, {})

    def capture(self, env, info: dict) -> None:
        ys, xs = np.nonzero(env.tree_states() == BURNING)
        clusters = cluster_fires(zip(xs.tolist(), ys.tolist(), strict=True), RADIUS)
        if len(clusters) < 2:
            return
        self.steps += 1
        moves = np.asarray([[env._moves_to_cover(env.agent_position(i), c[:2], 1) for c in clusters]
                            for i in range(env.scout_count, env.agent_count)])  # [agent, cluster]
        closest = {int(np.argmin(row)) for row in moves}  # argmin: first (largest) cluster on ties.
        self.spread.append(len(closest) / min(len(clusters), env.extinguisher_count))
        self.all_on_one.append(float(len(closest) == 1))
        near = moves <= ATTEND_MOVES
        attended = near.any(axis=0)
        self.attended.append(float(attended.mean()))
        working = [int(np.argmin(row)) for row, ok in zip(moves, near.any(axis=1)) if ok]
        piled = any(working.count(c) >= 2 for c in set(working))
        self.doubled.append(float(piled and not attended.all()))
        if not attended.all():
            self.away.append(float((~near.any(axis=1)).mean()))

    def end(self, record: dict) -> None:
        pass


def measure(policy, env_config: dict) -> dict[str, dict]:
    results = {}
    for scenario in SCENARIOS:
        recorder = SeparationRecorder()
        records = run_episodes(policy, env_config, scenario, episodes=EPISODES, seed=SEED,
                               recorder=recorder)
        values = {m: getattr(recorder, m) for m in METRICS}
        results[scenario_label(*scenario)] = {
            **{m: statistics.mean(v) if v else None for m, v in values.items()},
            "multi_cluster_steps": recorder.steps,
            "contained_fraction": statistics.mean(r["contained"] for r in records),
        }
    return results


def measure_run(run: Path) -> None:
    learner, saved = load_checkpoint(run / "model.pt")
    results = measure(LearnedPolicy(learner), saved["env_config"])
    record = {"episodes": EPISODES, "seed": SEED, "radius": RADIUS, "results": results}
    (run / "separation.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(results), flush=True)


def summarize(studies: list[str]) -> str:
    values: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)))
    env_config = None
    for study in studies:
        for path in sorted(study_path(study).glob("*_seed*/separation.json")):
            arm = re.fullmatch(r"(.+)_seed\d+", path.parent.name).group(1)
            if env_config is None:
                env_config = json.loads((path.parent / "training.json").read_text())["env_config"]
            for label, result in json.loads(path.read_text())["results"].items():
                for metric in METRICS:
                    if result.get(metric) is not None:
                        values[metric][arm][label].append(100 * result[metric])
    if env_config is not None:  # References on the same episodes, base environment.
        base = base_env_config(env_config)
        for name, policy in (("random (reference)", RandomPolicy()),
                             ("oracle (reference)", OraclePolicy())):
            for label, result in measure(policy, base).items():
                for metric in METRICS:
                    if result[metric] is not None:
                        values[metric][name][label].append(100 * result[metric])
    labels = [scenario_label(*s) for s in SCENARIOS]
    titles = [f"{label} ({'random layout' if s in LAYOUT else 'unseen' if s in UNSEEN else 'trained'})"
              for label, s in zip(labels, SCENARIOS, strict=True)]
    lines = [f"# Division of labour: {EPISODES} episodes per scenario from seed {SEED}", "",
             "Steps with at least two true fire clusters (radius 2). Spread: distinct clusters "
             "that are some extinguisher's closest / min(clusters, extinguishers); higher is "
             "better split, but scattering also scores high. All on one: share of those steps "
             "with every extinguisher closest to the same cluster; lower is better split. "
             f"Attended: share of clusters with an extinguisher within {ATTEND_MOVES} moves of "
             "covering it; higher means more fires are being worked on. Mean ± sd over seeds.", ""]
    for metric, title in (("attended", "Attended"), ("doubled", "Doubled while a cluster is unattended"),
                          ("away", "Extinguishers away from every cluster (unattended steps)"),
                          ("spread", "Spread"), ("all_on_one", "All on one")):
        lines += [f"## {title}", "", "| study | " + " | ".join(titles) + " |",
                  "|---|" + "---|" * len(labels)]
        for arm, by_label in values[metric].items():
            cells = []
            for label in labels:
                v = by_label.get(label, [])
                cells.append(f"{statistics.mean(v):.0f} ± {statistics.stdev(v):.0f}%"
                             if len(v) > 1 else (f"{v[0]:.0f}%" if v else "-"))
            n = max(len(v) for v in by_label.values())
            lines.append(f"| {arm} (n={n}) | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path, help="Run folder with model.pt")
    group.add_argument("--summarize", nargs="+", metavar="STUDY", help='Study folders under 200k, or "<budget>/<study>"')
    args = parser.parse_args()
    if args.run:
        measure_run(args.run)
        return
    output = study_path(args.summarize[0]).parent / "separation"
    if any(study_path(s).parent != output.parent for s in args.summarize):
        output = ROOT / "separation"
    output.mkdir(parents=True, exist_ok=True)
    text = summarize(args.summarize)
    name = "summary.md" if len(args.summarize) > 1 else f"summary-{Path(args.summarize[0]).name}.md"
    (output / name).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
