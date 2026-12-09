"""Render evaluation episodes as animated GIFs, one file per episode.

Pass a ``GifRecorder`` to ``evaluation.run_episodes`` (or ``evaluate --video DIR``).
Each frame shows forest state, buildings, agents and their views, and the fire
coordinates the scouts last reported.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .env import BURNING, BURNT, HEALTHY, NO_TREE, FightingFireTogetherEnv

CELL_COLORS = {NO_TREE: "#e4e3df", HEALTHY: "#5f9e5f", BURNING: "#f05a28", BURNT: "#3b3a38"}
SCOUT, EXTINGUISHER, INK, MUTED = "#2a78d6", "#ffffff", "#0b0b0b", "#52514e"


class GifRecorder:
    """Collects one frame per step and writes ``<scenario>_seed<seed>.gif`` per episode."""

    def __init__(self, directory: str | Path, title: str = "", fps: int = 6) -> None:
        self.directory = Path(directory)
        self.title = title
        self.fps = fps
        self.paths: list[Path] = []

    def begin(self, env: FightingFireTogetherEnv, scenario: str, seed: int) -> None:
        # Object API with an explicit Agg canvas: no pyplot or global backend state.
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import ListedColormap
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch, Rectangle
        from matplotlib.patheffects import withStroke

        outline = [withStroke(linewidth=3, foreground=INK)]  # Legible on every cell colour.

        self.scenario, self.seed = scenario, seed
        self.frames: list[np.ndarray] = []
        self.task_reward = 0.0
        figure = Figure(figsize=(6, 7), dpi=100, facecolor="white")
        self.canvas = FigureCanvasAgg(figure)
        ax = figure.add_axes((0.02, 0.09, 0.96, 0.8))
        ax.set_axis_off()
        states = sorted(CELL_COLORS)
        self.cells = ax.imshow(
            env.tree_states(),
            cmap=ListedColormap([CELL_COLORS[s] for s in states]),
            vmin=states[0] - 0.5,
            vmax=states[-1] + 0.5,
            interpolation="nearest",
        )
        for building in env.buildings:  # One outline per house, around all its tiles.
            xs, ys = [x for x, _ in building], [y for _, y in building]
            ax.add_patch(Rectangle((min(xs) - 0.5, min(ys) - 0.5), max(xs) - min(xs) + 1,
                                   max(ys) - min(ys) + 1, fill=False, ec=INK, lw=2.5, zorder=2))
        self.views = [
            ax.add_patch(
                Rectangle((0, 0), 0, 0, fill=False, lw=1.2, ls="--", zorder=3, ec=SCOUT)
                if i < env.scout_count
                else Rectangle((0, 0), 0, 0, fill=False, lw=1.2, ls="--", zorder=3,
                               ec=EXTINGUISHER, path_effects=outline)
            )
            for i in range(env.agent_count)
        ]
        # S0, S1 for scouts and E2, E3, ... for extinguishers: the agent keys.
        self.labels = [
            ax.text(0, 0, f"{'S' if i < env.scout_count else 'E'}{i}", fontsize=7,
                    color="white", fontweight="bold", zorder=6, path_effects=outline)
            for i in range(env.agent_count)
        ]
        self.reports = ax.scatter([], [], marker="x", s=90, c=SCOUT, linewidths=2.5, zorder=4)
        self.scouts = ax.scatter(
            [], [], marker="^", s=150, c=SCOUT, edgecolors="white", linewidths=1.2, zorder=5
        )
        self.extinguishers = ax.scatter(
            [], [], marker="o", s=130, c=EXTINGUISHER, edgecolors=INK, linewidths=1.5, zorder=5
        )
        self.header = figure.text(0.03, 0.975, "", fontsize=11, color=INK, va="top")
        self.status = figure.text(0.03, 0.935, "", fontsize=9, color=MUTED, va="top")
        legend = [
            Patch(fc=CELL_COLORS[HEALTHY], label="healthy forest"),
            Patch(fc=CELL_COLORS[BURNING], label="burning"),
            Patch(fc=CELL_COLORS[BURNT], label="burnt"),
            Patch(fc="none", ec=INK, lw=2, label="building"),
            Line2D([], [], ls="", marker="^", ms=9, mfc=SCOUT, mec="white", label="scout"),
            Line2D([], [], ls="", marker="o", ms=9, mfc=EXTINGUISHER, mec=INK,
                   label="extinguisher"),
            Line2D([], [], ls="--", color=SCOUT, label="scout view"),
            Line2D([], [], ls="--", color=EXTINGUISHER, path_effects=outline,
                   label="extinguisher view"),
        ]
        if env.communication_enabled and getattr(env, "message_mode", None) != "learned":
            legend.append(Line2D([], [], ls="", marker="x", ms=8, mew=2.5, mec=SCOUT,
                                 label="fire reported last step"))
        figure.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=8)

    def capture(self, env: FightingFireTogetherEnv, info: dict) -> None:
        self.task_reward += info.get("task_reward", 0.0)
        self.cells.set_data(env.tree_states())
        positions = [env.agent_position(i) for i in range(env.agent_count)]
        last = env.size - 2
        for i, (x, y) in enumerate(positions):
            r = env.view_radius(i)
            x0, y0 = max(1, x - r) - 0.5, max(1, y - r) - 0.5
            self.views[i].set_bounds(x0, y0, min(last, x + r) + 0.5 - x0, min(last, y + r) + 0.5 - y0)
            self.labels[i].set_position((x + 0.3, y - 0.3))
        self.scouts.set_offsets(positions[: env.scout_count])
        self.extinguishers.set_offsets(positions[env.scout_count :])
        reported = sorted(env.reported_fire_positions())
        self.reports.set_offsets(reported if reported else np.empty((0, 2)))
        if getattr(env, "message_mode", None) == "learned":
            for index, report in enumerate(env.messages):
                symbol = report[: env.symbols]  # Held messages add age and sender position.
                label = f"S{index}: {int(symbol.argmax())}" if symbol.any() else f"S{index}"
                self.labels[index].set_text(label)
        self.header.set_text(f"{self.title}   scenario {self.scenario}   episode {self.seed}".strip())
        self.status.set_text(
            f"step {info['steps']}/{env.upstream.max_steps}   burning {info['burning_trees']}   "
            f"burnt {info['burnt_trees']}   buildings {info['buildings_saved']}/"
            f"{len(env.buildings)}   task reward {self.task_reward:.0f}"
        )
        self.canvas.draw()
        self.frames.append(np.asarray(self.canvas.buffer_rgba())[..., :3].copy())

    def end(self, record: dict) -> None:
        import imageio.v3 as iio

        durations = [1000 / self.fps] * len(self.frames)
        durations[-1] = 2000  # Pause on the outcome before looping.
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{self.scenario}_seed{self.seed}.gif"
        iio.imwrite(path, self.frames, duration=durations, loop=0)
        self.paths.append(path)
