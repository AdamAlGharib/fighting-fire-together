"""Report figures that need trained models to play (the rest come from saved results, ``figures``).

1. ``environment.png``: one step of the final environment, played by the best MAPPO seed with
   hand-coded reports, with the roles, views, reports and houses labelled.
2. ``episode_hand_vs_learned.png``: one three-fire episode (spread 0.06) played by the best MAPPO
   seed with hand-coded reports (top row) and the best with learned symbols (bottom row), at the
   same four steps. The episode is the first re-evaluation episode (seeds 20000-20099, trivial
   starts dropped) that hand-coded MAPPO contains and learned MAPPO does not.

Best seeds: ``seed_ranking``. Both figures use the video renderer (``video.GifRecorder``).

    python -m fighting_fire_together.studies.report_figures     # -> outputs/figures/report/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fighting_fire_together.env import BURNING, BURNT, HEALTHY
from fighting_fire_together.evaluation import run_episodes
from fighting_fire_together.paths import FIGURES
from fighting_fire_together.policies import trained_policy
from fighting_fire_together.studies.reevaluation import EPISODES, SEED
from fighting_fire_together.studies.seed_ranking import best_seed
from fighting_fire_together.studies.side_by_side import STUDY
from fighting_fire_together.studies.videos import trivial_seeds
from fighting_fire_together.training import load_checkpoint
from fighting_fire_together.video import CELL_COLORS, EXTINGUISHER, INK, SCOUT, GifRecorder

THREE_FIRES = ("3", 0.06)
CROP = (slice(77, 637), slice(20, 580))  # The map inside a 600 x 700 renderer frame.


def load_best(mode: str):
    seed = best_seed(STUDY, f"mappo_{mode}")
    learner, saved = load_checkpoint(STUDY / f"mappo_{mode}_seed{seed}" / "model.pt")
    return trained_policy(learner, saved), saved["env_config"], seed


class StateLog:
    """Recorder that logs what a snapshot needs at every step, without drawing."""

    def begin(self, env, scenario, seed):
        self.seed, self.steps = seed, []

    def capture(self, env, info):
        positions = [env.agent_position(i) for i in range(env.agent_count)]
        gaps = [abs(a[0] - b[0]) + abs(a[1] - b[1])
                for i, a in enumerate(positions) for b in positions[i + 1:]]
        self.steps.append((len(env.reported_fire_positions()), info["burning_trees"], min(gaps)))

    def end(self, record):
        self.contained = record["contained"]


class Snapshot(GifRecorder):
    """Draws one step with labels for every element and saves it as a figure."""

    def __init__(self, step: int, path: Path) -> None:
        super().__init__(path.parent)
        self.step, self.path = step, path

    def capture(self, env, info) -> None:
        super().capture(env, info)
        if info["steps"] == self.step:
            self.annotate(env)

    def end(self, record: dict) -> None:
        pass

    def annotate(self, env) -> None:
        ax, figure = self.cells.axes, self.canvas.figure
        figure.set_size_inches(11, 7)
        ax.set_position((0.0, 0.09, 0.58, 0.8))
        figure.legends[0].set_bbox_to_anchor((0.29, 0.0), transform=figure.transFigure)
        self.header.set_text("Final environment: 21 x 21 map, 2 scouts, 3 extinguishers, 3 houses")
        # Label the right-most example of each element, so arrows stay short and do not cross.
        def rightmost(points):
            return max(points, key=lambda p: (p[0], -p[1]))

        positions = [env.agent_position(i) for i in range(env.agent_count)]
        reported = sorted(env.reported_fire_positions())
        ys, xs = np.nonzero(env.tree_states() == BURNING)
        burning = [(x, y) for x, y in zip(xs, ys) if (x, y) not in set(reported)] or reported
        house = rightmost([rightmost(b) for b in env.buildings])
        notes = [
            (rightmost(positions[: env.scout_count]),
             "Scout (x2): sees 9 x 9, moves every step,\nsearches and finds fires", SCOUT),
            (rightmost(positions[env.scout_count:]), "Extinguisher (x3): sees 5 x 5, moves every\n"
             "other step, puts out fire in its 3 x 3 square", INK),
            (rightmost(reported or burning), "Hand-coded report: up to 3 remembered burning\n"
             "tiles, sent to every extinguisher", SCOUT),
            (rightmost(burning), "Fire spreads to neighbouring trees at random;\n"
             "a tile burns about 20 steps", CELL_COLORS[BURNING]),
            (house, "House (x3): losing one costs 20 reward;\nfires start at least 3 tiles away",
             INK),
        ]
        notes.sort(key=lambda note: (note[0][1], note[0][0]))  # Top to bottom, as the text slots.
        for i, ((x, y), text, colour) in enumerate(notes):
            ax.annotate(text, xy=(x, y), xytext=(1.06, 0.92 - 0.2 * i), textcoords="axes fraction",
                        fontsize=10, color=INK, va="center", annotation_clip=False,
                        arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 1.4,
                                    "shrinkB": 6, "relpos": (0, 0.5)})
        self.canvas.draw()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(self.path, dpi=200, bbox_inches="tight", facecolor="white")
        print(self.path, flush=True)


def environment_figure(output: Path) -> None:
    policy, config, _ = load_best("hand")
    best = None
    for episode in range(SEED, SEED + 20):
        log = StateLog()
        run_episodes(policy, config, THREE_FIRES, episodes=1, seed=episode, recorder=log)
        for step, (reports, burning, gap) in enumerate(log.steps[:25]):
            if step >= 6 and reports >= 2 and 5 <= burning <= 25:
                score = (min(reports, 3), gap)  # Several reports, agents apart.
                if best is None or score > best[0]:
                    best = (score, episode, step)
    _, episode, step = best
    print(f"environment: episode {episode}, step {step}", flush=True)
    run_episodes(policy, config, THREE_FIRES, episodes=1, seed=episode,
                 recorder=Snapshot(step, output / "environment.png"))


class Frames(GifRecorder):
    """Keeps the frames and the burning count per step instead of writing a GIF."""

    def begin(self, env, scenario, seed):
        super().begin(env, scenario, seed)
        self.burning = []

    def capture(self, env, info):
        super().capture(env, info)
        self.burning.append(info["burning_trees"])

    def end(self, record):
        self.record = record


def episode_figure(output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    hand, learned = load_best("hand"), load_best("learned")
    trivial = trivial_seeds(hand[1], THREE_FIRES)
    outcomes = [run_episodes(policy, config, THREE_FIRES, episodes=EPISODES, seed=SEED)
                for policy, config, _ in (hand, learned)]
    episode = next(SEED + i for i in range(EPISODES) if SEED + i not in trivial
                   and outcomes[0][i]["contained"] and not outcomes[1][i]["contained"]
                   and outcomes[0][i]["steps"] >= 25)
    rows = []
    for policy, config, _ in (hand, learned):
        recorder = Frames(output / "tmp")
        run_episodes(policy, config, THREE_FIRES, episodes=1, seed=episode, recorder=recorder)
        rows.append(recorder)
    end = len(rows[0].frames) - 1  # The step hand-coded MAPPO puts out the last fire.
    steps = [0, round(end / 3), round(2 * end / 3), end]
    print(f"episode figure: episode {episode}, steps {steps}; learned: "
          f"{'contained' if rows[1].record['contained'] else 'not contained'} after "
          f"{len(rows[1].frames) - 1} steps", flush=True)
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.1))
    names = [f"Hand-coded reports\n(MAPPO, seed {hand[2]})",
             f"Learned symbols\n(MAPPO, seed {learned[2]})"]
    for r, (recorder, name) in enumerate(zip(rows, names)):
        for c, step in enumerate(steps):
            ax = axes[r, c]
            t = min(step, len(recorder.frames) - 1)
            ax.imshow(recorder.frames[t][CROP])
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            note = "all out" if recorder.burning[t] == 0 else f"{recorder.burning[t]} burning"
            ax.set_title(f"step {step}: {note}", fontsize=10)
            if c == 0:
                ax.set_ylabel(name, fontsize=10)
    handles = [Patch(fc=CELL_COLORS[k], label=label) for k, label in
               ((HEALTHY, "healthy forest"), (BURNING, "burning"), (BURNT, "burnt"))]
    handles += [Patch(fc="none", ec=INK, lw=2, label="house"),
                Line2D([], [], ls="", marker="^", ms=9, mfc=SCOUT, mec="white", label="scout"),
                Line2D([], [], ls="", marker="o", ms=9, mfc=EXTINGUISHER, mec=INK,
                       label="extinguisher"),
                Line2D([], [], ls="", marker="x", ms=8, mew=2.5, mec=SCOUT, label="report")]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = output / "episode_hand_vs_learned.png"
    fig.savefig(path, dpi=200, facecolor="white")
    print(path, flush=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=FIGURES / "report")
    parser.add_argument("--only", choices=("environment", "episode"))
    args = parser.parse_args(argv)
    if args.only != "episode":
        environment_figure(args.output)
    if args.only != "environment":
        episode_figure(args.output)


if __name__ == "__main__":
    main()
