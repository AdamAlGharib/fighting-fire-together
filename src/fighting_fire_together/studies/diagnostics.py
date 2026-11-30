"""Why do extinguishers move back and forth? Replay a checkpoint on the fixed evaluation suite.

Every extinguisher movement turn is classified by what the agent knew before moving:

- ``fire_in_own_view``: a burning tile inside its own view;
- ``report_closest`` / ``report_not_closest``: only scout reports, and whether it is
  the extinguisher closest (Manhattan) to the nearest reported fire;
- ``no_info``: neither.

Per class it reports the back-and-forth rate (return to the tile of two movement
turns ago), standing still, moving toward the nearest report, and how often that
report changed since the agent's previous report turn. It also reports why
reversals happen when no fire is in view (did the reported fire move or vanish?)
and, per report, how often the closest extinguisher (rank 0) and the others move
toward it (division of labour).

    python -m fighting_fire_together.studies.diagnostics outputs/runs/100k/jitter-study/coord_cw0.5_seed7

writes ``extinguisher-diagnostics.txt`` into the run folder and prints it.
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

import torch

from fighting_fire_together.env import BURNING, MOVE_OFFSETS, STILL, make_env
from fighting_fire_together.evaluation import seed_everything
from fighting_fire_together.ppo import encode_observations
from fighting_fire_together.training import load_checkpoint

SCENARIOS = [("1", 0.03), ("2", 0.05), ("3", 0.06), ("random", 0.08)]
KINDS = ("no_info", "report_closest", "report_not_closest", "fire_in_own_view")


def distance(a, b) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def moves_toward(position, move, target) -> bool:
    if move == STILL:
        return False
    dx, dy = MOVE_OFFSETS[move]
    return distance((position[0] + dx, position[1] + dy), target) < distance(position, target)


def diagnose(checkpoint: Path, episodes: int, seed: int, deterministic: bool) -> str:
    learner, saved = load_checkpoint(checkpoint)
    turns = collections.Counter()  # (kind, measure) -> count
    reversals = collections.Counter()
    dispatch_turns, dispatch_toward = collections.Counter(), collections.Counter()
    for stage, alpha in SCENARIOS:
        env = make_env(**{**saved["env_config"], "fire_stage": stage, "alpha": alpha})
        for episode in range(episodes):
            episode_seed = seed + episode
            seed_everything(episode_seed)
            observations, _ = env.reset(seed=episode_seed)
            tracks = {i: [env.agent_position(i)] for i in range(env.agent_count)}
            previous_target: dict[int, tuple] = {}
            last_turn: dict[int, tuple] = {}  # agent -> (position, move, nearest report)
            done = False
            while not done:
                movers = env.moving_agents()
                with torch.no_grad():
                    actions, _ = learner.act(
                        encode_observations(env, observations), deterministic=deterministic
                    )
                actions = {key: int(action) for key, action in actions.items()}
                # Variants whose actions carry more than a move (e.g. "intent") say which part moves.
                move_of = getattr(env, "move_of", lambda i, a: a)
                moves = {key: move_of(int(key), action) for key, action in actions.items()}
                fires = env.tree_states() == BURNING
                reports = [(int(x), int(y)) for has, x, y in env.messages[:, :3] if has]
                context = {}
                for i in range(env.scout_count, env.agent_count):
                    if i not in movers:
                        continue
                    position = env.agent_position(i)
                    sees_fire = bool((fires & env._world_view(i)).any())
                    target = min(reports, key=lambda r: distance(r, position)) if reports else None
                    others = [
                        env.agent_position(j)
                        for j in range(env.scout_count, env.agent_count)
                        if j != i
                    ]
                    if sees_fire:
                        kind = "fire_in_own_view"
                    elif target is None:
                        kind = "no_info"
                    elif all(distance(target, o) > distance(target, position) for o in others):
                        kind = "report_closest"
                    else:
                        kind = "report_not_closest"
                    context[i] = (kind, target)
                    move = moves[str(i)]
                    if kind.startswith("report"):
                        turns[kind, "toward"] += moves_toward(position, move, target)
                    if not sees_fire:
                        count_reversal(reversals, last_turn.get(i), position, move, target)
                        ranks = env.closer_teammates(i)
                        for r, (has, x, y) in enumerate(env.messages[:, :3]):
                            if has:
                                dispatch_turns[int(ranks[r])] += 1
                                dispatch_toward[int(ranks[r])] += moves_toward(
                                    position, move, (int(x), int(y))
                                )
                    last_turn[i] = (position, move, target)
                observations, _, terminated, truncated, _ = env.step(env.joint_action(actions))
                done = terminated or truncated
                for i in movers:
                    tracks[i].append(env.agent_position(i))
                    if i not in context or len(tracks[i]) < 3:
                        continue
                    kind, target = context[i]
                    a, b, c = tracks[i][-3:]
                    turns[kind, "turns"] += 1
                    turns[kind, "still"] += b == c
                    turns[kind, "aba"] += a == c != b
                    if kind.startswith("report"):
                        turns[kind, "changed"] += previous_target.get(i) not in (None, target)
                        previous_target[i] = target
        env.close()

    mode = "deterministic" if deterministic else "sampled"
    lines = [f"{checkpoint} ({mode}, {episodes} episodes per scenario from seed {seed})", ""]
    lines.append("Extinguisher movement turns by what the agent knew:")
    for kind in KINDS:
        n = turns[kind, "turns"]
        if n:
            lines.append(
                f"  {kind:18s} turns={n:5d}  back-and-forth={turns[kind, 'aba'] / n:6.1%}  "
                f"still={turns[kind, 'still'] / n:6.1%}  "
                f"toward report={turns[kind, 'toward'] / n:6.1%}  "
                f"report changed={turns[kind, 'changed'] / n:6.1%}"
            )
    lines += ["", "No fire in own view: reports and reversals:"]
    lines += [f"  {key:38s} {value}" for key, value in reversals.items()]
    lines += ["", "Per report, moves toward it by rank (0 = closest extinguisher):"]
    lines += [
        f"  rank {rank}: {dispatch_toward[rank] / dispatch_turns[rank]:.0%} "
        f"of {dispatch_turns[rank]} turns"
        for rank in sorted(dispatch_turns)
    ]
    return "\n".join(lines)


def count_reversal(counts, last, position, move, target) -> None:
    """Classify a movement turn without a fire in view against the agent's previous turn."""
    counts["turns without fire in view"] += 1
    counts["  with a report"] += target is not None
    if last is None or last[2] is None:
        return
    last_position, last_move, last_target = last
    counts["  had a report on the previous turn"] += 1
    counts["    report gone now"] += target is None
    if target is None:
        return
    counts["    report on both turns"] += 1
    counts["      reported fire moved >= 3 tiles"] += distance(target, last_target) >= 3
    if move == STILL or last_move == STILL:
        return
    (dx0, dy0), (dx1, dy1) = MOVE_OFFSETS[last_move], MOVE_OFFSETS[move]
    if (dx0, dy0) != (-dx1, -dy1):
        return
    counts["      reversals"] += 1
    counts["        same reported fire"] += target == last_target
    counts["        each move toward its own report"] += moves_toward(
        last_position, last_move, last_target
    ) and moves_toward(position, move, target)
    counts["        away from an unchanged report"] += target == last_target and not moves_toward(
        position, move, target
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="Run folder (with model.pt) or a checkpoint file")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--eval-seed", type=int, default=10000)
    parser.add_argument("--sample-actions", action="store_true")
    args = parser.parse_args()
    checkpoint = args.run / "model.pt" if args.run.is_dir() else args.run
    report = diagnose(checkpoint, args.episodes, args.eval_seed, not args.sample_actions)
    (checkpoint.parent / "extinguisher-diagnostics.txt").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
