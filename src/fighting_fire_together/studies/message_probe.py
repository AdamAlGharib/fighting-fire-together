"""Do learned messages carry fire information, and do the extinguishers use them?

Two diagnostics per trained run, on fresh episodes (greedy policies, as in ``reevaluation``):

- Speaker (learned messages only): the mutual information between the symbol a scout sends and
  what it knows when it sends it: whether the team knows of any fire, whether a fire is in its
  own view, the 4x4 region of the known fire nearest to it, and, as a control, its own 4x4
  region. Each is also given as a share of what there is to know (I / H(feature)). Plug-in
  estimates are biased upward, so the same statistic with the symbols shuffled across steps
  (chance) is reported next to it.
- Listener (any message mode): the message-shuffle test of ``communication_pilot``. The
  extinguishers receive inboxes from other episodes of the same scenario (same step parity);
  if they rely on the messages, containment drops and their greedy moves change.

    python -m fighting_fire_together.studies.message_probe \
        --run outputs/runs/350k/message-vocab/learned_16_seed7
    python -m fighting_fire_together.studies.message_probe --summarize OUT RUN [RUN ...]

The first writes ``message_probe.json`` into the run folder; the second tables several runs.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from ..curriculum import scenario_label
from ..env import BURNING
from ..evaluation import run_episodes, summarize
from ..policies import trained_policy
from ..training import load_checkpoint
from .communication_pilot import InboxProbe

# Fixed ignition tiles (where fires start can be learned without messages) and random tiles.
SCENARIOS = (("3", 0.06), ("random3", 0.06))
EPISODES = 100
SEED = 20000
REGIONS = 4  # Per axis.
FEATURES = ("team_knows_fire", "fire_in_view", "nearest_fire_region", "own_region")


def region(env, x: int, y: int) -> int:
    """Index of the REGIONS x REGIONS block of the map interior that holds (x, y)."""
    inner = env.size - 2
    return min(REGIONS - 1, (y - 1) * REGIONS // inner) * REGIONS + min(
        REGIONS - 1, (x - 1) * REGIONS // inner
    )


class Speaker:
    """Play a policy and record each scout's symbol with what it knew when sending it."""

    def __init__(self, inner):
        self.inner = inner
        self.rows: list[tuple[int, ...]] = []

    def joint_action(self, env, observations):
        action = self.inner.joint_action(env, observations)
        known = env._known_fire  # The shared memory, which scouts observe with messages.
        burning = env.tree_states() == BURNING
        fires = np.argwhere(known)  # (y, x)
        for i in range(env.scout_count):
            x, y = env.agent_position(i)
            if len(fires):
                fy, fx = fires[np.abs(fires - (y, x)).sum(axis=1).argmin()]
                nearest = region(env, int(fx), int(fy))
            else:
                nearest = REGIONS * REGIONS  # No known fire.
            in_view = bool((burning & env._world_view(i)).any())
            self.rows.append((int(action["messages"][str(i)]), int(bool(len(fires))),
                              int(in_view), nearest, region(env, x, y)))
        return action


def entropy(values: np.ndarray) -> float:
    _, counts = np.unique(values, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log2(p)).sum())


def mutual_information(a: np.ndarray, b: np.ndarray) -> float:
    pairs = a.astype(np.int64) * (int(b.max()) + 1) + b
    return entropy(a) + entropy(b) - entropy(pairs)


def speaker_statistics(rows: list[tuple[int, ...]], seed: int) -> dict:
    data = np.asarray(rows, dtype=np.int64)
    symbols = data[:, 0]
    shuffled = np.random.default_rng(seed).permutation(symbols)
    used = np.bincount(symbols)
    result = {
        "steps": len(symbols), "symbol_entropy_bits": entropy(symbols),
        "symbols_used": int((used > 0).sum()), "top_symbol_share": float(used.max() / used.sum()),
    }
    for column, name in enumerate(FEATURES, start=1):
        feature = data[:, column]
        h = entropy(feature)
        mi, chance = mutual_information(symbols, feature), mutual_information(shuffled, feature)
        result[name] = {"bits": mi, "chance_bits": chance, "feature_entropy_bits": h,
                        "share": mi / h if h else 0.0, "chance_share": chance / h if h else 0.0}
    return result


def probe(run: Path, episodes: int = EPISODES, seed: int = SEED) -> dict:
    learner, saved = load_checkpoint(run / "model.pt")
    policy = trained_policy(learner, saved)
    config = saved["env_config"]
    mode = config.get("message_mode") or (
        "hand-coded" if config.get("communication_enabled", True) else "none")
    result = {"run": str(run), "message_mode": mode, "episodes": episodes, "seed": seed,
              "scenarios": {}}
    for scenario in SCENARIOS:
        natural = InboxProbe(policy, seed=seed)
        player = Speaker(natural) if mode == "learned" else natural
        records = run_episodes(player, config, scenario, episodes=episodes, seed=seed)
        entry = {"natural": summarize(records)}
        if mode == "learned":
            entry["speaker"] = speaker_statistics(player.rows, seed)
        if mode != "none":
            shuffled = InboxProbe(policy, donors=natural.inboxes, seed=seed + 1)
            altered = run_episodes(shuffled, config, scenario, episodes=episodes, seed=seed)
            entry.update(
                shuffled=summarize(altered),
                changed_inboxes=shuffled.changed_inboxes,
                delivered_inboxes=shuffled.delivered_inboxes,
                changed_moves=shuffled.changed_moves, compared_moves=shuffled.compared_moves,
            )
        result["scenarios"][scenario_label(*scenario)] = entry
        print(f"{run.name} {scenario_label(*scenario)} done", flush=True)
    (run / "message_probe.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def _cell(values: list[float], fmt: str) -> str:
    if not values:
        return "-"
    spread = f" ± {format(stdev(values), fmt)}" if len(values) > 1 else ""
    return f"{format(mean(values), fmt)}{spread}"


def summarize_runs(output: Path, runs: list[Path]) -> None:
    """Table the probes of several runs, grouped by arm (the folder name without _seed<n>)."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        probe_result = json.loads((run / "message_probe.json").read_text())
        groups[run.name.rsplit("_seed", 1)[0]].append(probe_result)
    labels = [scenario_label(*s) for s in SCENARIOS]
    first = next(iter(groups.values()))[0]
    lines = ["# Message probe", "",
             f"{first['episodes']} episodes per scenario from seed {first['seed']}; mean ± sd over "
             "seeds. Definitions: `studies/message_probe.py`.", "",
             "## Listener: extinguishers given another episode's messages", "",
             "| arm | scenario | contained | contained, shuffled | houses | houses, shuffled "
             "| moves changed |", "|---|---|---|---|---|---|---|"]
    for arm, results in groups.items():
        for label in labels:
            entries = [r["scenarios"][label] for r in results
                       if "shuffled" in r["scenarios"][label]]
            if not entries:
                continue
            get = lambda key, part: [100 * e[part][key] if key == "contained_fraction"  # noqa: E731
                                     else e[part][key] for e in entries]
            changed = [100 * e["changed_moves"] / max(1, e["compared_moves"]) for e in entries]
            cells = [f"{_cell(get('contained_fraction', 'natural'), '.0f')}%",
                     f"{_cell(get('contained_fraction', 'shuffled'), '.0f')}%",
                     _cell(get("buildings_saved", "natural"), ".2f"),
                     _cell(get("buildings_saved", "shuffled"), ".2f"),
                     f"{_cell(changed, '.0f')}%"]
            lines.append(f"| {arm} (n={len(entries)}) | {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Speaker: what a scout's symbol tells about what it knows", "",
              "Mutual information in bits, then as a share of the feature's entropy; chance: the "
              "same with symbols shuffled across steps.", "",
              "| arm | scenario | symbols used | symbol entropy | "
              + " | ".join(FEATURES) + " |", "|---|---|---|---|" + "---|" * len(FEATURES)]
    for arm, results in groups.items():
        for label in labels:
            stats = [r["scenarios"][label]["speaker"] for r in results
                     if "speaker" in r["scenarios"][label]]
            if not stats:
                continue
            cells = []
            for name in FEATURES:
                bits = [s[name]["bits"] for s in stats]
                share = [100 * s[name]["share"] for s in stats]
                chance = [100 * s[name]["chance_share"] for s in stats]
                cells.append(f"{_cell(bits, '.3f')} ({_cell(share, '.0f')}%; "
                             f"chance {_cell(chance, '.1f')}%)")
            used = _cell([s["symbols_used"] for s in stats], ".0f")
            bits = _cell([s["symbol_entropy_bits"] for s in stats], ".2f")
            lines.append(f"| {arm} (n={len(stats)}) | {label} | {used} | {bits} | "
                         + " | ".join(cells) + " |")
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    print(output / "summary.md")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path, help="Probe one trained run (folder with model.pt)")
    group.add_argument("--summarize", nargs="+", type=Path, metavar=("OUTPUT", "RUN"),
                       help="Write OUTPUT/summary.md from the probes of the given runs")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    args = parser.parse_args(argv)
    if args.run:
        probe(args.run, episodes=args.episodes)
    else:
        output, *runs = args.summarize
        summarize_runs(output, runs)


if __name__ == "__main__":
    main()
