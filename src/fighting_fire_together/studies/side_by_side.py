"""Side-by-side GIFs: IPPO, MAPPO and QMIX on the same episode, one panel each, in step.

Models: the best seed (``studies.seed_ranking``) of each algorithm's arm with one message mode
of the communication study (default: hand-coded reports, the final method).

Episodes, per re-evaluation scenario (all eight: trained, unseen spread rates, random layout):
1. Each model plays the 100 re-evaluation episodes (seeds 20000-20099), as in the re-evaluation.
2. Trivial starts are dropped (an extinguisher begins within 2 tiles of a fire; ``videos``).
3. The rest are grouped by which algorithms contained the fire (e.g. ``all``, ``mappo+qmix``,
   ``none``), and the first episode of each group is filmed.

Each model plays a filmed episode on its own, exactly as in the evaluation (same seed, so the
same spawns and ignitions; the fire then evolves with each team's actions). The three recordings
are aligned step by step; a panel whose episode has ended holds its last frame.

    <output>/<scenario>/<group>_seed<episode>.gif
    <output>/<scenario>/index.md   outcome counts and the filmed episodes of one scenario
    <output>/index.md              the models, then every scenario's index

    python -m fighting_fire_together.studies.side_by_side                  # hand-coded
    python -m fighting_fire_together.studies.side_by_side --mode learned   # side-by-side-learned/
    python -m fighting_fire_together.studies.side_by_side --scenarios 3@0.06   # one scenario
    python -m fighting_fire_together.studies.side_by_side --index-only    # after per-scenario jobs
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from fighting_fire_together.curriculum import scenario_label
from fighting_fire_together.evaluation import run_episodes
from fighting_fire_together.paths import RUNS, VIDEOS
from fighting_fire_together.policies import trained_policy
from fighting_fire_together.studies.reevaluation import EPISODES, SCENARIOS, SEED
from fighting_fire_together.studies.seed_ranking import ranked, seed_scores
from fighting_fire_together.studies.videos import trivial_seeds
from fighting_fire_together.training import load_checkpoint
from fighting_fire_together.video import GifRecorder

STUDY = RUNS / "350k" / "communication"
ALGORITHMS = ("ippo", "mappo", "qmix")
MODES = ("none", "hand", "learned")


class FrameRecorder(GifRecorder):
    """A GifRecorder that keeps its frames instead of writing a GIF."""

    def end(self, record: dict) -> None:
        self.record = record


def choose_models(study: Path, mode: str) -> dict[str, tuple[Path, float]]:
    """algorithm -> (best run folder, its score) among the arm's seeds."""
    scores = seed_scores(study)
    chosen = {}
    for algorithm in ALGORITHMS:
        seeds = scores[f"{algorithm}_{mode}"]
        best = ranked(seeds)[0]
        chosen[algorithm] = (study / f"{algorithm}_{mode}_seed{best}", seeds[best][0])
    return chosen


def group_name(contained: dict[str, bool]) -> str:
    """"all", "none", or the algorithms that contained the fire, e.g. "mappo+qmix"."""
    winners = [a for a in ALGORITHMS if contained[a]]
    return "all" if len(winners) == len(ALGORITHMS) else "+".join(winners) or "none"


def film(models: dict, scenario: tuple, seed: int, path: Path) -> None:
    """Play one episode with every model and write the panels side by side, step by step."""
    import imageio.v3 as iio

    panels = []
    for algorithm, (learner, saved, run) in models.items():
        training_seed = run.name.rsplit("_seed", 1)[1]
        recorder = FrameRecorder(path.parent / "tmp",
                                 title=f"{algorithm.upper()}, training seed {training_seed}")
        run_episodes(trained_policy(learner, saved), saved["env_config"], scenario, episodes=1,
                     seed=seed, recorder=recorder)
        outcome = "contained" if recorder.record["contained"] else "not contained"
        print(f"  {algorithm}: {outcome} in {len(recorder.frames) - 1} steps", flush=True)
        panels.append(recorder.frames)
    shutil.rmtree(path.parent / "tmp", ignore_errors=True)
    length = max(len(frames) for frames in panels)
    frames = [np.concatenate([p[min(step, len(p) - 1)] for p in panels], axis=1)
              for step in range(length)]
    durations = [1000 / 6] * length
    durations[-1] = 2500  # Pause on the outcome before looping.
    path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, frames, duration=durations, loop=0)


def film_scenario(models: dict, scenario: tuple, output: Path) -> None:
    """Group one scenario's episodes by outcome, film one per group, write <label>/index.md."""
    label = scenario_label(*scenario)
    folder = output / label
    if folder.exists():
        shutil.rmtree(folder)  # Regenerated from scratch each time.
    trivial = trivial_seeds(models["mappo"][1]["env_config"], scenario)
    contained = {}
    for algorithm, (learner, saved, _) in models.items():
        records = run_episodes(trained_policy(learner, saved), saved["env_config"], scenario,
                               episodes=EPISODES, seed=SEED)
        contained[algorithm] = [r["contained"] for r in records]
    groups: dict[str, list[int]] = {}
    for i in range(EPISODES):
        if SEED + i not in trivial:
            outcome = group_name({a: contained[a][i] for a in ALGORITHMS})
            groups.setdefault(outcome, []).append(SEED + i)
    by_size = sorted(groups.items(), key=lambda group: -len(group[1]))
    counts = ", ".join(f"{group} {len(seeds)}" for group, seeds in by_size)
    print(f"[side-by-side] {label}: {counts} (trivial {len(trivial)})", flush=True)
    lines = [f"### {label}", "", f"{len(trivial)} trivial starts dropped; of the other "
             f"{EPISODES - len(trivial)}, contained by: {counts}.", ""]
    for group, seeds in by_size:
        path = folder / f"{group}_seed{seeds[0]}.gif"
        film(models, scenario, seeds[0], path)
        lines.append(f"- {group}: episode {seeds[0]} -> `{label}/{path.name}`")
    (folder / "index.md").write_text("\n".join(lines) + "\n")


def write_index(study: Path, mode: str, output: Path) -> None:
    """<output>/index.md: the models, then every filmed scenario's index, in suite order."""
    lines = [f"# Side by side: IPPO, MAPPO and QMIX ({mode} messages)", "",
             "Panels, left to right: " + ", ".join(a.upper() for a in ALGORITHMS) + ". Each "
             "model is the best seed of its arm (`seed_ranking.md`): contained, averaged over "
             "every re-evaluation scenario.", ""]
    lines += [f"- **{algorithm.upper()}**: `{run}` ({100 * score:.0f}%)"
              for algorithm, (run, score) in choose_models(study, mode).items()]
    lines += ["", f"Every model plays the same {EPISODES} episodes per scenario (seeds {SEED}-"
              f"{SEED + EPISODES - 1}), each on its own as in the re-evaluation; the panels are "
              "aligned step by step, and a finished episode holds its last frame. Trivial starts "
              "are dropped; the rest are grouped by which algorithms contained the fire, and the "
              "first episode of each group is filmed.", ""]
    for scenario in SCENARIOS:
        index = output / scenario_label(*scenario) / "index.md"
        if index.exists():
            lines += [index.read_text()]
    output.mkdir(parents=True, exist_ok=True)
    (output / "index.md").write_text("\n".join(lines))
    print(output / "index.md")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", choices=MODES, default="hand",
                        help="Message mode (default: hand)")
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--output", type=Path, help="Default: outputs/videos/side-by-side-<mode>")
    parser.add_argument("--scenarios", nargs="+", metavar="LABEL",
                        help="Re-evaluation scenarios to film, e.g. 3@0.06 (default: all)")
    parser.add_argument("--index-only", action="store_true",
                        help="Only rebuild index.md from the scenarios already filmed")
    args = parser.parse_args(argv)
    scenarios = [s for s in SCENARIOS
                 if not args.scenarios or scenario_label(*s) in args.scenarios]
    output = args.output or VIDEOS / f"side-by-side-{args.mode}"
    if not args.index_only:
        chosen = choose_models(args.study, args.mode)
        models = {a: (*load_checkpoint(run / "model.pt"), run) for a, (run, _) in chosen.items()}
        for scenario in scenarios:
            film_scenario(models, scenario, output)
    write_index(args.study, args.mode, output)


if __name__ == "__main__":
    main()
