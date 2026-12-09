"""Train the small matched communication study and test receiver reliance.

Every arm uses the final setup (memory reports, global state, standard shaping and position
sharing; ``meta_map.FINAL_SETUP``) and differs only in ``message_mode`` (``reports.py``).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from ..curriculum import Stage, scenario_label
from ..evaluation import run_episodes, summarize
from ..policies import policy_joint_action, trained_policy
from ..qmix import QMIXConfig
from ..reports import MESSAGE_MODES
from ..training import load_checkpoint, train
from .meta_map import FINAL_SETUP, SETTINGS

ALGORITHMS = ("ippo", "mappo_global", "qmix")
SCENARIOS = (("random", 0.05), ("random3", 0.06))
# The study settings without communication_enabled, which each message_mode sets.
ENVIRONMENT = {
    **{key: value for key, value in SETTINGS["env_config"].items()
       if key != "communication_enabled"},
    **FINAL_SETUP,
}


class InboxProbe:
    """Record natural inboxes, or replace them with one from another episode."""

    def __init__(self, policy, *, donors=None, seed: int):
        self.policy = policy
        self.donors = donors
        self.rng = np.random.default_rng(seed)
        self.inboxes: list[dict[int, list[np.ndarray]]] = []
        self.replacements: dict[int, list[np.ndarray]] = {}
        self.changed_moves = 0
        self.compared_moves = 0
        self.changed_inboxes = 0
        self.delivered_inboxes = 0
        self.episode = -1

    def moves(self, env, observations):
        return self.joint_action(env, observations)["moves"]

    def joint_action(self, env, observations):
        step = env.upstream.step_count
        if step == 0:
            self.episode += 1
            self.inboxes.append(defaultdict(list))
            if self.donors is not None:
                # Use another clean evaluation episode in the same scenario.
                # Match parity because extinguishers move only every other step.
                self.replacements = {
                    parity: [
                        row for index, trace in enumerate(self.donors) if index != self.episode
                        for row in trace.get(parity, ())
                    ]
                    for parity in (0, 1)
                }
            return policy_joint_action(self.policy, env, observations)

        receiver_keys = [str(i) for i in range(env.scout_count, env.agent_count)]
        inbox = observations[receiver_keys[0]]["messages"]
        self.inboxes[self.episode][step % 2].append(inbox.copy())
        candidates = self.replacements.get(step % 2)
        if not candidates:
            return policy_joint_action(self.policy, env, observations)

        self.delivered_inboxes += 1
        replacement = candidates[int(self.rng.integers(len(candidates)))]
        if np.array_equal(replacement, inbox):
            return policy_joint_action(self.policy, env, observations)
        self.changed_inboxes += 1

        altered = {**observations, **{
            key: {**observations[key], "messages": replacement} for key in receiver_keys
        }}
        if "closer_teammates" in observations[receiver_keys[0]]:
            # Position sharing describes the reports received: recompute it for the replacement,
            # or it would still point at the real reports.
            real = env.messages
            env.messages = replacement
            try:
                for key in receiver_keys:
                    altered[key]["closer_teammates"] = env.closer_teammates(int(key))
            finally:
                env.messages = real
        eligible = [
            key for key in receiver_keys if observations[key]["action_mask"].sum() > 1
        ]
        if not eligible:
            return policy_joint_action(self.policy, env, altered)

        # Both evaluation policies are greedy. Restore the Python RNG after the
        # extra QMIX forward pass so the probe does not affect the environment.
        state = random.getstate()
        try:
            natural = policy_joint_action(self.policy, env, observations)
        finally:
            random.setstate(state)
        shuffled = policy_joint_action(self.policy, env, altered)
        self.compared_moves += len(eligible)
        self.changed_moves += sum(natural["moves"][k] != shuffled["moves"][k] for k in eligible)
        return shuffled

    def symbol_counts(self) -> list[list[int]]:
        """Per scout, how often each symbol arrived (learned messages; other modes: per slot)."""
        rows = [inbox for trace in self.inboxes for inboxes in trace.values() for inbox in inboxes]
        return np.sum(rows, axis=0, dtype=np.int64).tolist() if rows else []


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def run_trial(job):
    algorithm, mode, seed, args = job
    run = args.output / f"{algorithm}_{mode}_seed{seed}"
    run.mkdir(parents=True, exist_ok=False)
    curriculum = [Stage("1", 0.03, args.steps // 2), Stage("2", 0.05, args.steps - args.steps // 2)]
    qmix = (
        QMIXConfig(epsilon_decay_steps=args.qmix_epsilon_decay_steps)
        if algorithm == "qmix" else None
    )
    with (run / "console.txt").open("w") as log, contextlib.redirect_stdout(log):
        _, history = train(
            algorithm, curriculum=curriculum, output=run, seed=seed, rollout_steps=256,
            qmix=qmix, eval_episodes=2, eval_seed=10000, message_mode=mode, **ENVIRONMENT,
        )
    learner, saved = load_checkpoint(run / "model.pt")
    policy = trained_policy(learner, saved)
    result = {
        "algorithm": algorithm, "mode": mode, "training_seed": seed,
        "seconds": history["seconds"], "updates": len(history["updates"]),
        "scenarios": {},
    }
    for scenario in SCENARIOS:
        natural = InboxProbe(policy, seed=args.eval_seed)
        run_options = {"episodes": args.episodes, "seed": args.eval_seed}
        clean_records = run_episodes(natural, saved["env_config"], scenario, **run_options)
        scenario_result = {
            "natural": summarize(clean_records),
            "natural_episodes": clean_records,
            "symbol_counts_by_scout": natural.symbol_counts() if mode == "learned" else None,
        }
        if mode != "none":
            shuffled = InboxProbe(policy, donors=natural.inboxes, seed=args.eval_seed + seed)
            altered_records = run_episodes(shuffled, saved["env_config"], scenario, **run_options)
            scenario_result.update(
                shuffled=summarize(altered_records), shuffled_episodes=altered_records,
                changed_inboxes=shuffled.changed_inboxes, delivered_inboxes=shuffled.delivered_inboxes,
                changed_moves=shuffled.changed_moves, compared_moves=shuffled.compared_moves,
            )
        result["scenarios"][scenario_label(*scenario)] = scenario_result
    write_json(run / "result.json", result)
    return result


def communication_table(results, comparison: str) -> list[str]:
    lines = [
        ("| Algorithm | Channel | Contained | Houses saved | Shuffled contained | "
         "Moves changed / compared |"),
        "|---|---|---:|---:|---:|---:|",
    ]
    for algorithm in ALGORITHMS:
        for mode in MESSAGE_MODES:
            scenarios = [
                r["scenarios"][comparison] for r in results
                if (r["algorithm"], r["mode"]) == (algorithm, mode)
            ]
            if not scenarios:
                continue
            contained = mean(s["natural"]["contained_fraction"] for s in scenarios)
            houses = mean(s["natural"]["buildings_saved"] for s in scenarios)
            shuffled = (
                mean(s["shuffled"]["contained_fraction"] for s in scenarios)
                if mode != "none" else None
            )
            tried = sum(s.get("compared_moves", 0) for s in scenarios)
            changed = sum(s.get("changed_moves", 0) for s in scenarios)
            shuffle_text = f"{shuffled:.1%}" if shuffled is not None else "—"
            response = f"{changed} / {tried}" if tried else "—"
            lines.append(
                f"| {algorithm} | {mode} | {contained:.1%} | {houses:.2f} | {shuffle_text} | {response} |"
            )
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 8])
    parser.add_argument("--episodes", type=int, default=16, help="Per scenario and seed")
    parser.add_argument("--eval-seed", type=int, default=21000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--qmix-epsilon-decay-steps", type=int,
        help="Set QMIX's exploration decay separately from the training budget",
    )
    args = parser.parse_args(argv)
    if args.steps < 512 or args.episodes < 2 or args.workers < 1:
        parser.error("need at least 512 training steps, two episodes and one worker")
    if len(args.seeds) != len(set(args.seeds)) or not all(s >= 0 for s in args.seeds):
        parser.error("training seeds must be distinct nonnegative integers")
    if args.qmix_epsilon_decay_steps is None:
        args.qmix_epsilon_decay_steps = max(256, args.steps * 3 // 4)
    elif args.qmix_epsilon_decay_steps < 1:
        parser.error("QMIX epsilon decay steps must be positive")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "settings.json", {
        "steps_per_run": args.steps, "seeds": args.seeds, "episodes_per_scenario": args.episodes,
        "eval_seed": args.eval_seed, "environment": ENVIRONMENT, "scenarios": SCENARIOS,
        "algorithms": ALGORITHMS, "modes": MESSAGE_MODES, "shuffle": "other episode, same parity",
        "curriculum": [
            ["1", 0.03, args.steps // 2], ["2", 0.05, args.steps - args.steps // 2],
        ],
        "qmix": asdict(QMIXConfig(epsilon_decay_steps=args.qmix_epsilon_decay_steps)),
    })
    jobs = [(a, m, s, args) for s in args.seeds for a in ALGORITHMS for m in MESSAGE_MODES]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_trial, jobs):
            results.append(result)
            print(
                f"{len(results)}/{len(jobs)} {result['algorithm']} {result['mode']} "
                f"seed {result['training_seed']}: {result['seconds']:.1f}s",
                flush=True,
            )
    write_json(args.output / "results.json", results)
    lines = [
        "# Communication pilot", "",
        (f"{args.steps:,} training steps per run, seeds {args.seeds}, two training stages, and "
         f"{args.episodes} fresh evaluations per training seed and scenario."), "",
        ("Houses saved counts up to three. Moves changed compares greedy decisions on the same "
         "observation, for legal movement turns when the replacement inbox differed. Shuffled "
         "containment measures the outcome when those replacement messages are used during play."),
        "",
    ]
    for scenario in SCENARIOS:
        label = scenario_label(*scenario)
        lines.extend([f"## {label}", "", *communication_table(results, label), ""])
    (args.output / "summary.md").write_text("\n".join(lines))
    print(args.output / "summary.md", flush=True)


if __name__ == "__main__":
    main()
