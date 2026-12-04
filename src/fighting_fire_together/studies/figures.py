"""Figures for the communication study (report notes 4.21), from the saved results only.

Reads what the other studies wrote (``training.json``, ``reeval.json``, ``behaviour.json``,
``message_probe.json`` and the re-evaluation summary's reference rows) and trains or evaluates
nothing, so it is quick and can run anywhere the outputs are.

    python -m fighting_fire_together.studies.figures            # -> outputs/figures/communication/

1. learning_curves: containment at the end of each curriculum stage (training-time evaluation,
   20 episodes), per algorithm and message mode.
2. containment: the 100-episode re-evaluation, per scenario; bars are means, dots are seeds.
3. message_effect: what messages add over none (paired by seed, 95% CI).
4. houses: houses saved per episode on the three-fire scenarios.
5. behaviour: how scouts and extinguishers behave on three fires (studies/behaviour.py).
6. held_ablation: the learned-message variants on MAPPO, against no messages and hand-coded.
7. message_probe: do the extinguishers use the messages, and do learned symbols say where fire is.
8. training_time: wall-clock training time per run (one CPU core, 350k environment steps).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..paths import FIGURES, RUNS
from .reevaluation import T_975, describe

ROOT = RUNS / "350k"
OUTPUT = FIGURES / "communication"
SEEDS = (7, 8, 9, 10, 11)
ALGORITHMS = (("ippo", "IPPO"), ("mappo", "MAPPO"), ("qmix", "QMIX"))
# Message modes: label, colour (validated categorical slots 1-3, all pairs, colour-blind safe),
# marker (a second cue besides colour).
MODES = {"none": ("No messages", "#257de0", "o"), "hand": ("Hand-coded", "#f47230", "s"),
         "learned": ("Learned", "#00b894", "^")}
TEXT, MUTED, GRID, REFERENCE = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
STAGES = ("1 fire", "2 fires", "3 fires", "random")
SCENARIOS = ("2@0.05", "3@0.06", "3@0.08", "random@0.1", "random3@0.06")
THREE_FIRES = ("3@0.06", "3@0.08", "random3@0.06")
# MAPPO arms of the learned-message design studies, in the order they are shown, with the mode
# whose colour they take.
HELD_ARMS = (
    ("No messages", "communication/mappo_none", "none"),
    ("Learned, 16 symbols (final)", "message-vocab/learned_16", "learned"),
    ("Held, no sender position", "message-held-variants/held_no_position", "learned"),
    ("Held + sender position", "message-held/learned_16_held", "learned"),
    ("Held + position, 2 symbols", "message-held-variants/held_two_symbols", "learned"),
    ("Held + pointing", "message-held-variants/held_pointing", "learned"),
    ("Hand-coded", "no-clusters/memory_critic", "hand"),
)
BEHAVIOUR = (("idle", "Scouts idle", 100, "% of scout steps"),
             ("stale_cells", "Stale cells on the map", 1, "cells"),
             ("attended", "Fires attended", 100, "% of fires, per step"),
             ("backtrack", "Extinguisher back-and-forth", 100, "% of moves"))


def short(label: str, lines: bool = True) -> str:
    """Scenario name for a figure: "random3@0.06" -> "3 fires\\nrandom tiles\\nspread 0.06\\n(random
    layout)" for tick labels, or "3 fires, random tiles, spread 0.06 (random layout)" for titles."""
    name, kind = describe(label).rsplit(" (", 1)  # "3 fires at random tiles, spread 0.06", "...)"
    fires, spread = name.split(", ")
    parts = fires.replace(" at a random tile", " at random tile").split(" at ") + [spread]
    return "\n".join([*parts, f"({kind}"]) if lines else ", ".join(parts) + f" ({kind}"


def style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT, "axes.titlecolor": TEXT, "xtick.color": MUTED,
        "ytick.color": MUTED, "text.color": TEXT, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
        "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
    })


def by_seed(folder: str, name: str) -> dict[int, dict]:
    """The given JSON file of each seed of an arm, by training seed (missing seeds skipped)."""
    paths = {seed: ROOT / f"{folder}_seed{seed}" / name for seed in SEEDS}
    return {seed: json.loads(p.read_text()) for seed, p in paths.items() if p.exists()}


def load(folder: str, name: str) -> list[dict]:
    return list(by_seed(folder, name).values())


def arm(algorithm: str, mode: str) -> str:
    return f"communication/{algorithm}_{mode}"


def ci(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return T_975.get(len(values) - 1, 2.0) * statistics.stdev(values) / len(values) ** 0.5


def references() -> dict[str, dict[str, float]]:
    """Random and oracle containment (%) per scenario, from the re-evaluation summary."""
    path = ROOT / "reevaluation" / "summary-communication.md"
    if not path.exists():
        return {}
    lines = path.read_text().split("## Houses")[0].splitlines()
    header = next(line for line in lines if line.startswith("| study |"))
    columns = [c.strip() for c in header.strip("|").split("|")][1:]
    labels = {describe(s): s for s in (*SCENARIOS, "1@0.03", "random@0.08", "2@0.08")}
    found = {}
    for line in lines:
        match = re.match(r"\| (random|oracle) \(reference\) \|(.*)\|$", line)
        if match:
            values = [float(v.strip().rstrip("%")) for v in match.group(2).split("|")]
            found[match.group(1)] = {labels[c]: v for c, v in zip(columns, values) if c in labels}
    return found


def save(fig, output: Path, name: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{name}.png")
    plt.close(fig)
    print(output / f"{name}.png")


def mode_legend(fig, modes=("none", "hand", "learned"), extra=()) -> None:
    handles = [Line2D([], [], color=MODES[m][1], marker=MODES[m][2], linewidth=2, markersize=7,
                      label=MODES[m][0]) for m in modes]
    fig.legend(handles=[*handles, *extra], loc="upper center", ncol=len(handles) + len(extra),
               bbox_to_anchor=(0.5, 1.02))


def stage_containment(evaluation: dict, scenario: str | None) -> float:
    """Contained (%) in one training-time evaluation: one scenario, or the mean of all of them."""
    results = evaluation["results"]
    keys = [scenario] if scenario else list(results)
    return 100 * statistics.mean(results[k]["contained_fraction"] for k in keys)


def learning_curves(output: Path) -> None:
    rows = (("3@0.06", "3 fires, spread 0.06"), (None, "Mean of the 4 trained scenarios"))
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), sharex=True, sharey=True)
    for (algorithm, title), column in zip(ALGORITHMS, axes.T):
        for mode, (_, colour, marker) in MODES.items():
            logs = load(arm(algorithm, mode), "training.json")  # Large files: read once.
            if not logs:
                continue
            steps = [e["step"] / 1000 for e in logs[0]["evaluations"]]
            for (scenario, _), ax in zip(rows, column):
                per_seed = [[stage_containment(e, scenario) for e in log["evaluations"]]
                            for log in logs]
                mean = [statistics.mean(v) for v in zip(*per_seed)]
                sd = [statistics.stdev(v) if len(v) > 1 else 0.0 for v in zip(*per_seed)]
                ax.fill_between(steps, [m - d for m, d in zip(mean, sd)],
                                [m + d for m, d in zip(mean, sd)], color=colour, alpha=0.12,
                                linewidth=0)
                ax.plot(steps, mean, color=colour, marker=marker, linewidth=2, markersize=6,
                        markeredgecolor="white", markeredgewidth=1)
                ax.set_xticks(steps, [f"{x:g}k\n{stage}" for x, stage in zip(steps, STAGES)])
        for (_, row_title), ax in zip(rows, column):
            ax.set_ylim(0, 100)
            if algorithm == "ippo":
                ax.set_ylabel(f"{row_title}\ncontained (%)")
        column[0].set_title(title)
        column[1].set_xlabel("training steps, and the stage just finished")
    mode_legend(fig)
    fig.text(0.5, -0.03, "Training-time evaluation: 20 episodes at the end of each curriculum "
             "stage; line = mean of 5 seeds, band = ± 1 sd.", ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, output, "1_learning_curves")


def grouped(ax, groups: list[str], values: dict, refs: dict | None = None) -> None:
    """Bars per group and mode (mean), seed dots on top, optional reference tick per group."""
    width = 0.26
    for i, mode in enumerate(MODES):
        colour = MODES[mode][1]
        for g, group in enumerate(groups):
            seeds = values.get((mode, group), [])
            if not seeds:
                continue
            x = g + (i - 1) * (width + 0.02)
            ax.bar(x, statistics.mean(seeds), width, color=colour, alpha=0.85, linewidth=0)
            ax.scatter([x] * len(seeds), seeds, s=10, color=TEXT, alpha=0.55, zorder=3,
                       linewidths=0)
    if refs:
        for g, group in enumerate(groups):
            if group in refs:
                ax.hlines(refs[group], g - 0.45, g + 0.45, colors=REFERENCE, linestyles="--",
                          linewidth=1.2, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.grid(axis="x", visible=False)


def containment(output: Path) -> None:
    refs = references().get("random")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for (algorithm, title), ax in zip(ALGORITHMS, axes):
        values = {(mode, s): [100 * r["results"][s]["contained_fraction"]
                              for r in load(arm(algorithm, mode), "reeval.json")]
                  for mode in MODES for s in SCENARIOS}
        grouped(ax, list(SCENARIOS), values, refs)
        ax.set_xticklabels([short(s) for s in SCENARIOS], fontsize=7)
        ax.set_title(title)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("contained (%)")
    reference = Line2D([], [], color=REFERENCE, linestyle="--", label="random movement")
    seed = Line2D([], [], color=TEXT, marker="o", linestyle="", alpha=0.55, markersize=3,
                  label="one seed")
    mode_legend(fig, extra=[reference, seed])
    fig.text(0.5, -0.04, "Re-evaluation: 100 fresh episodes per scenario; bar = mean of 5 seeds. "
             "The oracle contains 100% everywhere.", ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, output, "2_containment")


def message_effect(output: Path) -> None:
    fig, axes = plt.subplots(1, len(THREE_FIRES), figsize=(11, 3.4), sharey=True)
    rows = [(algorithm, title, mode)
            for algorithm, title in ALGORITHMS for mode in ("hand", "learned")]
    for scenario, ax in zip(THREE_FIRES, axes):
        for y, (algorithm, title, mode) in enumerate(rows):
            ours = by_seed(arm(algorithm, mode), "reeval.json")
            none = by_seed(arm(algorithm, "none"), "reeval.json")
            diffs = [100 * (ours[s]["results"][scenario]["contained_fraction"]
                            - none[s]["results"][scenario]["contained_fraction"])
                     for s in sorted(set(ours) & set(none))]
            mean, half = statistics.mean(diffs), ci(diffs)
            _, colour, marker = MODES[mode]
            significant = abs(mean) > half
            ax.hlines(-y, mean - half, mean + half, color=colour, linewidth=2)
            ax.plot(mean, -y, marker=marker, markersize=8, color=colour if significant else "white",
                    markeredgecolor=colour, markeredgewidth=1.5, linestyle="")
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_title(short(scenario, lines=False))
        ax.set_xlabel("contained: messages − no messages (points)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([-y for y in range(len(rows))])
    axes[0].set_yticklabels([f"{title}, {MODES[mode][0].lower()}" for _, title, mode in rows])
    for y in (1.5, 3.5):
        for ax in axes:
            ax.axhline(-y, color=GRID, linewidth=0.8)
    fig.text(0.5, -0.06, "Paired by seed: mean difference and 95% CI over 5 seeds. Filled marker: "
             "the CI excludes 0.", ha="center", color=MUTED, fontsize=8)
    fig.tight_layout()
    save(fig, output, "3_message_effect")


def houses(output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for (algorithm, title), ax in zip(ALGORITHMS, axes):
        values = {(mode, s): [r["results"][s]["buildings_saved"]
                              for r in load(arm(algorithm, mode), "reeval.json")]
                  for mode in MODES for s in THREE_FIRES}
        grouped(ax, list(THREE_FIRES), values)
        ax.set_xticklabels([short(s) for s in THREE_FIRES], fontsize=7)
        ax.set_title(title)
        ax.set_ylim(0, 3.1)
    axes[0].set_ylabel("houses saved per episode (of 3)")
    mode_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, output, "4_houses")


def behaviour(output: Path) -> None:
    fig, axes = plt.subplots(1, len(BEHAVIOUR), figsize=(12, 3.2))
    groups = [title for _, title in ALGORITHMS]
    for (key, title, scale, unit), ax in zip(BEHAVIOUR, axes):
        values = {(mode, name): [scale * r["results"]["3@0.06"][key]
                                 for r in load(arm(algorithm, mode), "behaviour.json")]
                  for mode in MODES for algorithm, name in ALGORITHMS}
        grouped(ax, groups, values)
        ax.set_xticklabels(groups)
        ax.set_title(title)
        ax.set_ylabel(unit)
    mode_legend(fig)
    fig.text(0.5, -0.04, "Three fires, spread 0.06; 50 episodes per seed; bar = mean of 5 seeds. "
             "Lower is better for idle, stale cells and back-and-forth; higher for fires attended.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, output, "5_behaviour")


def held_ablation(output: Path) -> None:
    scenarios = ("3@0.06", "random3@0.06")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for scenario, ax in zip(scenarios, axes):
        for y, (label, folder, mode) in enumerate(HELD_ARMS):
            seeds = [100 * r["results"][scenario]["contained_fraction"]
                     for r in load(folder, "reeval.json")]
            if not seeds:
                continue
            ax.barh(-y, statistics.mean(seeds), 0.6, color=MODES[mode][1], alpha=0.85)
            ax.scatter(seeds, [-y] * len(seeds), s=10, color=TEXT, alpha=0.55, zorder=3,
                       linewidths=0)
            ax.text(max(seeds) + 2, -y, f"{statistics.mean(seeds):.0f}%",
                    va="center", fontsize=7, color=TEXT)
        ax.set_xlim(0, 105)
        ax.set_title(short(scenario, lines=False))
        ax.set_xlabel("contained (%)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([-y for y in range(len(HELD_ARMS))])
    axes[0].set_yticklabels([label for label, _, _ in HELD_ARMS])
    fig.legend(handles=[Patch(color=MODES[m][1], label=MODES[m][0]) for m in MODES],
               loc="upper center", ncol=3, bbox_to_anchor=(0.6, 1.04))
    fig.text(0.5, -0.04, "MAPPO with the global-state critic, 350k steps; bar = mean of 5 seeds, "
             "dots = seeds. Held: symbol 0 is silence, each scout's last symbol is kept with its "
             "age.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, output, "6_held_ablation")


def message_probe(output: Path) -> None:
    arms = [(label, folder, mode) for label, folder, mode in HELD_ARMS if mode != "none"]
    probes = {label: load(folder, "message_probe.json") for label, folder, _ in arms}
    arms = [a for a in arms if probes[a[0]]]
    if not arms:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for y, (label, _, mode) in enumerate(arms):
        drops = [100 * statistics.mean(
            p["scenarios"][s]["natural"]["contained_fraction"]
            - p["scenarios"][s]["shuffled"]["contained_fraction"] for s in p["scenarios"])
            for p in probes[label]]
        mean, half = statistics.mean(drops), ci(drops)
        colour, marker = MODES[mode][1], MODES[mode][2]
        left.hlines(-y, mean - half, mean + half, color=colour, linewidth=2)
        left.plot(mean, -y, marker=marker, markersize=8, linestyle="",
                  color=colour if abs(mean) > half else "white", markeredgecolor=colour,
                  markeredgewidth=1.5)
        if mode != "learned":
            continue
        for offset, feature, fill in ((0.15, "nearest_fire_region", True),
                                      (-0.15, "own_region", False)):
            shares = [100 * statistics.mean(p["scenarios"][s]["speaker"][feature]["share"]
                                            for s in p["scenarios"]) for p in probes[label]]
            right.barh(-y + offset, statistics.mean(shares), 0.28, linewidth=1.2,
                       color=colour if fill else "white", edgecolor=colour, alpha=0.9)
            right.scatter(shares, [-y + offset] * len(shares), s=8, color=TEXT, alpha=0.5,
                          zorder=3, linewidths=0)
    left.axvline(0, color=MUTED, linewidth=1)
    left.set_xlabel("containment lost when messages come\nfrom another episode (points)")
    left.set_title("Listener: do extinguishers use the messages?")
    right.set_xlabel("share of the information carried by the symbol (%)")
    right.set_title("Speaker: what does a learned symbol say?")
    learned = MODES["learned"][1]
    right.legend(handles=[Patch(facecolor=learned, label="where the nearest known fire is"),
                          Patch(facecolor="white", edgecolor=learned,
                                label="where the scout itself is")],
                 loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    for ax in (left, right):
        ax.grid(axis="y", visible=False)
    left.set_yticks([-y for y in range(len(arms))])
    left.set_yticklabels([label for label, _, _ in arms])
    fig.text(0.5, -0.12, "100 episodes per scenario (3 fires at fixed and at random tiles), MAPPO. "
             "Left: mean and 95% CI over 5 seeds; filled = CI excludes 0. Right: mutual "
             "information as a share of the feature's entropy (4 x 4 map regions); chance < 0.3%.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout()
    save(fig, output, "7_message_probe")


def training_time(output: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    groups = [title for _, title in ALGORITHMS]
    values = {(mode, name): [log["seconds"] / 60
                             for log in load(arm(algorithm, mode), "training.json")]
              for mode in MODES for algorithm, name in ALGORITHMS}
    grouped(ax, groups, values)
    ax.set_xticklabels(groups)
    ax.set_ylabel("training time (minutes)")
    mode_legend(fig)
    note = ("350k environment steps on one CPU core of a shared cluster, including the "
            "training-time evaluations;\nbar = mean of 5 seeds, dots = seeds. Differences under "
            "about 10% are within node-to-node variation.")
    fig.text(0.5, -0.06, note, ha="center", color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, output, "8_training_time")


PLOTS = {"learning_curves": learning_curves, "containment": containment,
         "message_effect": message_effect, "houses": houses, "behaviour": behaviour,
         "held_ablation": held_ablation, "message_probe": message_probe,
         "training_time": training_time}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=list(PLOTS), help="Draw only these figures")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    style()
    for name in args.only or PLOTS:
        PLOTS[name](args.output)


if __name__ == "__main__":
    main()
