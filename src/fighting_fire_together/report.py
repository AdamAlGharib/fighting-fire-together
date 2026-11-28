"""Shareable summaries of a training run: a Markdown table and training curves.

Reads only ``training.json``, so it works on any finished run without retraining.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

# (summary key, column title, format); missing or None renders as "-".
TABLE_COLUMNS = (
    ("task_reward", "Task reward", "{:.1f}"),
    ("forest_saved", "Forest saved", "{:.1f}"),
    ("buildings_saved", "Buildings saved", "{:.2f}"),
    ("contained_fraction", "Contained", "{:.0%}"),
    ("mean_time_to_contain", "Steps to contain", "{:.1f}"),
    ("scout_backtrack", "Scout back-and-forth", "{:.0%}"),
    ("extinguisher_backtrack", "Ext. back-and-forth", "{:.0%}"),
)

# Validated categorical order (light surface); one colour per curriculum scenario.
SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
SURFACE, TEXT, MUTED_TEXT, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def load_log(run: str | Path) -> dict:
    """Load ``training.json`` from a run directory (or the file itself)."""
    path = Path(run)
    return json.loads((path / "training.json" if path.is_dir() else path).read_text())


def evaluation_table(log: dict) -> str:
    """Markdown table: one row per (evaluation step, scenario)."""
    header = ["Step", "Scenario", *(title for _, title, _ in TABLE_COLUMNS)]
    rows = [header, ["---"] * len(header)]
    for evaluation in log["evaluations"]:
        for scenario, summary in evaluation["results"].items():
            cells = ["-" if summary.get(key) is None else fmt.format(summary[key])
                     for key, _, fmt in TABLE_COLUMNS]
            rows.append([f"{evaluation['step']:,}", scenario, *cells])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def moving_average(values: list[float], window: int) -> np.ndarray:
    """Trailing mean; the first episodes average over what exists so far."""
    sums = np.cumsum(np.insert(np.asarray(values, dtype=float), 0, 0.0))
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(0, ends - window)
    return (sums[ends] - sums[starts]) / (ends - starts)


def spread_labels(values: list[float], min_gap: float) -> list[float]:
    """Nudge label positions apart (keeping their order) so none are closer than min_gap."""
    order = np.argsort(values, kind="stable")
    placed = np.asarray(values, dtype=float).copy()
    for previous, current in pairwise(order):
        placed[current] = max(placed[current], placed[previous] + min_gap)
    return placed.tolist()


def plot_training(log: dict, path: str | Path, window: int = 20) -> Path:
    """Save two panels over training episodes: reward per episode, and evaluation containment."""
    from matplotlib.figure import Figure  # Object API: no global pyplot/backend state.

    episodes = log["episodes"]
    if not episodes:
        raise ValueError("the run has no completed episodes to plot")
    numbers = np.arange(1, len(episodes) + 1)
    rewards = [episode["task_reward"] for episode in episodes]
    end_steps = np.array([episode["end_step"] for episode in episodes])

    fig = Figure(figsize=(10, 7), layout="constrained", facecolor=SURFACE)
    reward_ax, eval_ax = fig.subplots(2, 1, sharex=True)
    fig.suptitle(f"{log['algorithm'].upper()} training, seed {log['seed']}", color=TEXT)

    reward_ax.plot(numbers, rewards, "o", ms=3, color=SERIES_COLORS[0], alpha=0.25, mew=0)
    reward_ax.plot(numbers, moving_average(rewards, window), lw=2, color=SERIES_COLORS[0])
    reward_ax.set_title(
        f"Task reward per episode (dots) and {window}-episode mean (line)",
        loc="left", fontsize=10, color=TEXT,
    )
    reward_ax.set_ylabel("task reward")

    # Stage boundaries: the first episode of each curriculum stage. Episodes also
    # record the scenario played, which differs when an earlier stage is replayed.
    stages = [episode.get("stage", episode["scenario"]) for episode in episodes]
    for i in range(len(episodes)):
        if i == 0 or stages[i] != stages[i - 1]:
            for ax in (reward_ax, eval_ax):
                if i:
                    ax.axvline(numbers[i] - 0.5, color=MUTED_TEXT, lw=1, ls="--")
            reward_ax.annotate(
                stages[i], (numbers[i], 1), xycoords=("data", "axes fraction"),
                xytext=(4, -12), textcoords="offset points", fontsize=8, color=MUTED_TEXT,
            )

    # Each evaluation is placed at the number of episodes finished by its step.
    evaluations = log["evaluations"]
    scenarios = list(evaluations[0]["results"]) if evaluations else []
    at_episode = [int(np.searchsorted(end_steps, e["step"], side="right")) for e in evaluations]
    final = []
    for color, scenario in zip(SERIES_COLORS, scenarios):
        contained = [100 * e["results"][scenario]["contained_fraction"] for e in evaluations]
        eval_ax.plot(at_episode, contained, "-o", lw=2, ms=6, color=color, label=scenario,
                     mec=SURFACE, mew=1.5)
        final.append(contained[-1])
    for scenario, y in zip(scenarios, spread_labels(final, min_gap=7)):
        eval_ax.annotate(scenario, (at_episode[-1], y), xytext=(8, 0),
                         textcoords="offset points", va="center", fontsize=8, color=TEXT)
    eval_ax.set_title(
        f"Episodes contained on the fixed evaluation suite ({log['evaluation']['episodes']} "
        "per scenario)",
        loc="left", fontsize=10, color=TEXT,
    )
    eval_ax.set(ylabel="contained (%)", xlabel="training episode", ylim=(-5, 105))
    if scenarios:
        eval_ax.legend(frameon=False, fontsize=8, loc="upper left")

    for ax in (reward_ax, eval_ax):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED_TEXT, labelsize=8)
        ax.yaxis.label.set_color(MUTED_TEXT)
        ax.xaxis.label.set_color(MUTED_TEXT)

    path = Path(path)
    fig.savefig(path, dpi=130)
    return path
