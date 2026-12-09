"""How the team behaves: scouts, extinguishers and houses on the same episodes (report notes 4.14-4.20).

Each final checkpoint plays the multi-fire scenarios (two and three fires, trained and unseen
spread rates, three fires at random tiles), 50 episodes each from seed 20000. Recorders read
positions and the map after every step, so every policy is measured the same way, including
the references: random movement, the oracle (privileged extinguishers, scouts stay put), and a
greedy scout (scouts move to wherever the most stale cells enter their view; oracle
extinguishers), which shows what searching with the stale map can achieve.

Scouts (per scout step):
- idle:            share of steps on which a scout did not move.
- at_wall:         share of steps next to the outer wall.
- rescanned:       stale cells (unseen for ``stale_after`` steps, or never) brought into view.
- stale_cells:     stale interior cells (lower = fresher team map).
- missed_fire:     share of burning cells the team memory does not hold.
- phantom_reports: share of broadcast reports of a tile that no longer burns: remembered fire
                   that has burnt out or been put out (meta-map reports only).

Extinguishers (steps with at least two separate fires; a fire is a connected burning region, tiles
touching on a side or corner; "working" a fire = within 2 moves of having one of its tiles in the
3x3 suppression square):
- attended:        share of fires somebody is working (higher = more fires fought at once).
- doubled:         share of those steps on which two or more extinguishers work the same fire
                   while another fire has nobody (piling on).
- away:            share of extinguishers working no fire, on steps with an unattended fire.
- backtrack:       share of extinguisher moves back to the tile left on the previous move.

Houses:
- lost_near / lost_mid / lost_far: share of houses lost, by Chebyshev distance from the house to
                   the nearest fire at the start: at most 1 tile, 2-3 tiles, 4 or more.

    python -m fighting_fire_together.studies.behaviour --run outputs/runs/300k/core-realistic/memory_critic_seed7
    python -m fighting_fire_together.studies.behaviour --summarize 300k/core-realistic

``--run`` writes ``behaviour.json`` in the run folder; ``--summarize`` writes
``runs/<budget>/behaviour/summary-<study>.md`` (``summary.md`` for several studies): mean ± sd
over seeds per arm, with the references on the same episodes.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from fighting_fire_together.curriculum import scenario_label
from fighting_fire_together.env import BURNING, BURNT, MOVE_OFFSETS, STILL, base_env_config
from fighting_fire_together.evaluation import run_episodes
from fighting_fire_together.policies import OraclePolicy, RandomPolicy, trained_policy
from fighting_fire_together.studies.reevaluation import describe, output_dir, study_path
from fighting_fire_together.training import load_checkpoint

SCENARIOS = [("2", 0.05), ("3", 0.06), ("2", 0.08), ("3", 0.08), ("random3", 0.06)]
EPISODES = 50
SEED = 20000
ATTEND_MOVES = 2
ROLES = {
    "Scouts": [("idle", "Idle", "%"), ("at_wall", "Next to the wall", "%"),
               ("rescanned", "Stale cells re-scanned per scout step", "{:.1f}"),
               ("stale_cells", "Stale cells", "{:.0f}"), ("missed_fire", "Burning cells not in memory", "%"),
               ("phantom_reports", "Reports of burnt-out fire", "%")],
    "Extinguishers": [("attended", "Fires attended", "%"),
                      ("doubled", "Doubled up while a fire is unattended", "%"),
                      ("away", "Away from every fire (unattended steps)", "%"),
                      ("backtrack", "Back-and-forth", "%")],
    "Houses": [("lost_near", "Houses lost, fire started within 1 tile", "%"),
               ("lost_mid", "Houses lost, fire started 2-3 tiles away", "%"),
               ("lost_far", "Houses lost, fire started 4+ tiles away", "%")],
}
METRICS = [metric for rows in ROLES.values() for metric, _, _ in rows]


def separate_fires(burning: np.ndarray) -> list[list[tuple[int, int]]]:
    """Connected burning regions (tiles touching on a side or corner), each a list of (x, y)."""
    left = {(int(x), int(y)) for y, x in np.argwhere(burning)}
    fires = []
    while left:
        stack, fire = [left.pop()], []
        while stack:
            x, y = stack.pop()
            fire.append((x, y))
            for neighbour in [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]:
                if neighbour in left:
                    left.remove(neighbour)
                    stack.append(neighbour)
        fires.append(fire)
    return fires


class BehaviourRecorder:
    """Evaluation recorder (see ``evaluation.Recorder``): sums per scenario, over its episodes."""

    def __init__(self) -> None:
        self.values: dict[str, list[float]] = defaultdict(list)
        self.houses: dict[str, list[bool]] = defaultdict(list)

    def begin(self, env, scenario: str, seed: int) -> None:
        self.env, self.after_reset = env, True
        self.positions = [env.agent_position(i) for i in range(env.scout_count)]
        self.stale = env._stale_cells()
        fire = [(int(x), int(y)) for y, x in np.argwhere(env.tree_states() == BURNING)]
        self.start_distance = [min((max(abs(x - fx), abs(y - fy)) for x, y in b for fx, fy in fire),
                                   default=99) for b in env.buildings]

    def capture(self, env, info: dict) -> None:
        if self.after_reset:  # The state right after reset: nothing has happened yet.
            self.after_reset = False
            return
        states = env.tree_states()
        burning = states == BURNING
        self._scouts(env, burning)
        self._extinguishers(env, burning)

    def end(self, record: dict) -> None:
        """Houses lost, by distance from the starting fire (still burning when time runs out = lost)."""
        states = self.env.tree_states()
        for building, distance in zip(self.env.buildings, self.start_distance, strict=True):
            lost = any(states[y, x] == BURNT or (not record["contained"] and states[y, x] == BURNING)
                       for x, y in building)
            key = "lost_near" if distance <= 1 else "lost_mid" if distance <= 3 else "lost_far"
            self.houses[key].append(lost)

    def _scouts(self, env, burning) -> None:
        edge = {1, env.size - 2}
        seen = np.zeros_like(burning)
        for i in range(env.scout_count):
            position = env.agent_position(i)
            self.values["idle"].append(float(position == self.positions[i]))
            self.values["at_wall"].append(float(position[0] in edge or position[1] in edge))
            self.positions[i] = position
            seen |= env._world_view(i)
        self.values["rescanned"].append(float((self.stale & seen).sum()) / env.scout_count)
        self.stale = env._stale_cells()
        self.values["stale_cells"].append(float(self.stale.sum()))
        if burning.any():
            self.values["missed_fire"].append(float((burning & ~env._known_fire).sum() / burning.sum()))
        if getattr(env, "message_mode", None) == "hand-coded":  # Meta-map tile reports only.
            for has, x, y in env.hand_coded_messages():
                if has:
                    self.values["phantom_reports"].append(float(not burning[y, x]))

    def _extinguishers(self, env, burning) -> None:
        fires = separate_fires(burning)
        if len(fires) < 2:
            return
        moves = np.asarray([[min(env._moves_to_cover(env.agent_position(i), tile, 1) for tile in fire)
                             for fire in fires]
                            for i in range(env.scout_count, env.agent_count)])  # [agent, fire]
        near = moves <= ATTEND_MOVES
        attended = near.any(axis=0)
        self.values["attended"].append(float(attended.mean()))
        working = [int(np.argmin(row)) for row, ok in zip(moves, near.any(axis=1)) if ok]
        piled = any(working.count(c) >= 2 for c in set(working))
        self.values["doubled"].append(float(piled and not attended.all()))
        if not attended.all():
            self.values["away"].append(float((~near.any(axis=1)).mean()))


class GreedyScoutPolicy:
    """Reference: scouts step to wherever the most stale cells enter their view (STILL only if
    no move would add any); extinguishers follow the oracle."""

    def __init__(self) -> None:
        self.oracle = OraclePolicy()

    def moves(self, env, observations):
        moves = self.oracle.moves(env, observations)
        stale, r = env._stale_cells(), env.scout_view_radius
        for i in range(env.scout_count):
            x, y = env.agent_position(i)
            mask = env.action_mask(i)
            best, gain = STILL, 0
            for action, (dx, dy) in MOVE_OFFSETS.items():
                if mask[action]:
                    nx, ny = x + dx, y + dy
                    g = int(stale[max(1, ny - r):ny + r + 1, max(1, nx - r):nx + r + 1].sum())
                    if g > gain:
                        best, gain = action, g
            if not mask[best]:
                best = int(np.flatnonzero(mask)[0])
            moves[str(i)] = best
        return moves


def measure(policy, env_config: dict) -> dict[str, dict]:
    results = {}
    for scenario in SCENARIOS:
        recorder = BehaviourRecorder()
        records = run_episodes(policy, env_config, scenario, episodes=EPISODES, seed=SEED,
                               recorder=recorder)
        values = {m: statistics.mean(v) for m, v in recorder.values.items() if v}
        values.update({m: statistics.mean(map(float, v)) for m, v in recorder.houses.items() if v})
        values["backtrack"] = statistics.mean(r["extinguisher_backtrack"] for r in records)
        results[scenario_label(*scenario)] = {m: values.get(m) for m in METRICS}
    return results


def measure_run(run: Path) -> None:
    learner, saved = load_checkpoint(run / "model.pt")
    results = measure(trained_policy(learner, saved), saved["env_config"])
    record = {"episodes": EPISODES, "seed": SEED, "results": results}
    (run / "behaviour.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(results), flush=True)


def summarize(studies: list[str]) -> str:
    values: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)))
    env_config = None
    for study in studies:
        for path in sorted(study_path(study).glob("*_seed*/behaviour.json")):
            arm = re.fullmatch(r"(.+)_seed\d+", path.parent.name).group(1)
            if env_config is None:
                env_config = json.loads((path.parent / "training.json").read_text())["env_config"]
            for label, result in json.loads(path.read_text())["results"].items():
                for metric in METRICS:
                    if result.get(metric) is not None:
                        values[metric][arm][label].append(result[metric])
    if env_config is None:
        raise SystemExit("no behaviour.json found")
    base = base_env_config(env_config)  # References on the same episodes, base environment.
    for name, policy in (("random (reference)", RandomPolicy()), ("oracle (reference)", OraclePolicy()),
                         ("greedy scout (reference)", GreedyScoutPolicy())):
        for label, result in measure(policy, base).items():
            for metric in METRICS:
                if result[metric] is not None:
                    values[metric][name][label].append(result[metric])
    labels = [scenario_label(*s) for s in SCENARIOS]
    lines = [f"# Behaviour: {EPISODES} episodes per scenario from seed {SEED}", "",
             f"Studies: {', '.join(studies)}. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.", ""]
    for role, rows in ROLES.items():
        lines += [f"## {role}", ""]
        for metric, title, fmt in rows:
            if not values[metric]:
                continue
            lines += [f"### {title}", "", "| study | " + " | ".join(describe(k) for k in labels) + " |",
                      "|---|" + "---|" * len(labels)]
            for arm, by_label in values[metric].items():
                cells = []
                for label in labels:
                    v = [100 * x for x in by_label.get(label, [])] if fmt == "%" else by_label.get(label, [])
                    f = "{:.0f}" if fmt == "%" else fmt
                    unit = "%" if fmt == "%" else ""
                    if len(v) > 1:
                        cells.append(f"{f.format(statistics.mean(v))} ± {f.format(statistics.stdev(v))}{unit}")
                    else:
                        cells.append(f"{f.format(v[0])}{unit}" if v else "-")
                n = max(len(v) for v in by_label.values())
                lines.append(f"| {arm} (n={n}) | " + " | ".join(cells) + " |")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", type=Path, help="Run folder with model.pt")
    group.add_argument("--summarize", nargs="+", metavar="STUDY",
                       help='Study folders under 200k, or "<budget>/<study>"')
    args = parser.parse_args()
    if args.run:
        measure_run(args.run)
        return
    output = output_dir(args.summarize).parent / "behaviour"
    output.mkdir(parents=True, exist_ok=True)
    text = summarize(args.summarize)
    name = "summary.md" if len(args.summarize) > 1 else f"summary-{Path(args.summarize[0]).name}.md"
    (output / name).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
