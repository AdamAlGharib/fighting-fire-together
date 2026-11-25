"""Memory study: does giving actors memory stop the back-and-forth and help them follow reports?

Three arms, identical except for the actors' memory:

- feedforward    the current policy (control)
- previous_move  agents also observe the move they made on their last movement turn
- recurrent      GRU actors trained on 16-step sequences (critics stay feed-forward)

Every arm uses the same curriculum, shaping, seeds, and fixed evaluation suite.
Runs go in parallel (one CPU thread each). Random movement and the privileged
oracle are scored on the same suite as reference points. Results land in
outputs/memory_study_<timestamp>/ (summary.md is the table to share).
"""

import contextlib
import json
import os
import statistics
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from fighting_fire_together.curriculum import parse_curriculum
from fighting_fire_together.evaluation import evaluation_suite
from fighting_fire_together.policies import OraclePolicy, RandomPolicy
from fighting_fire_together.ppo import PPOConfig
from fighting_fire_together.training import train

SETTINGS = {
    "algorithm": "mappo",
    "curriculum": "1@0.03:25000,2@0.05:25000,3@0.06:25000,random@0.08:25000",
    "training_seeds": [7, 8],
    "rollout_steps": 256,
    "replay": 0.3,
    "eval_episodes": 20,
    "eval_seed": 10000,
    "env_config": {
        "size": 17,
        "max_steps": 100,
        "scout_count": 2,
        "extinguisher_count": 3,
        "communication_enabled": True,
        "random_spawn": True,
        "coverage_weight": 0.1,
        "explore_weight": 0.02,
        "spot_weight": 0.5,
        "scout_coverage_weight": 0.01,
    },
    # What each arm changes relative to the settings above.
    "arms": {
        "feedforward": {"env": {}, "ppo": {}},
        "previous_move": {"env": {"observe_previous_move": True}, "ppo": {}},
        "recurrent": {"env": {}, "ppo": {"recurrent": True, "chunk_length": 16}},
    },
}
METRICS = (
    ("contained_fraction", "Contained", "{:.0%}"),
    ("task_reward", "Task reward", "{:.1f}"),
    ("scout_backtrack", "Scout back-and-forth", "{:.0%}"),
    ("extinguisher_backtrack", "Ext. back-and-forth", "{:.0%}"),
)


def run_arm(arm: str, seed: int, output: str) -> dict:
    """One training run (executed in its own process)."""
    changes = SETTINGS["arms"][arm]
    Path(output).mkdir(parents=True, exist_ok=True)
    with (Path(output) / "console.log").open("w") as log, contextlib.redirect_stdout(log):
        learner, training = train(
            SETTINGS["algorithm"],
            curriculum=parse_curriculum(SETTINGS["curriculum"]),
            output=output,
            rollout_steps=SETTINGS["rollout_steps"],
            seed=seed,
            ppo=PPOConfig(**changes["ppo"]),
            eval_episodes=SETTINGS["eval_episodes"],
            eval_seed=SETTINGS["eval_seed"],
            replay=SETTINGS["replay"],
            **{**SETTINGS["env_config"], **changes["env"]},
        )
    actor = next(iter(learner.actors.values()))  # All actors share one architecture.
    return {"arm": arm, "seed": seed, "seconds": training["seconds"],
            "actor_parameters": sum(p.numel() for p in actor.parameters()),
            "final": training["evaluations"][-1]["results"]}


def cost_table(runs: list[dict]) -> str:
    """Overhead per arm: model size and wall time, relative to the first (control) arm.

    All runs train at the same time on the same machine, so wall times are comparable.
    """
    arms = list(SETTINGS["arms"])
    rows = {
        arm: (
            statistics.mean(r["actor_parameters"] for r in runs if r["arm"] == arm),
            statistics.mean(r["seconds"] for r in runs if r["arm"] == arm),
        )
        for arm in arms
    }
    base_params, base_seconds = rows[arms[0]]
    lines = ["### Cost", "", "| arm | parameters per actor | training time | vs control |",
             "|---|---|---|---|"]
    for arm, (params, seconds) in rows.items():
        lines.append(
            f"| {arm} | {params:,.0f} ({params / base_params - 1:+.0%}) | {seconds / 60:.0f} min "
            f"| {seconds / base_seconds:.2f}x |"
        )
    return "\n".join(lines) + "\n"


def markdown_table(rows: dict[str, dict[str, dict]]) -> str:
    """rows: label -> scenario -> summary. One table per metric, scenarios as columns."""
    scenarios = list(next(iter(rows.values())))
    lines = []
    for key, title, fmt in METRICS:
        lines += [f"### {title}", "", "| | " + " | ".join(scenarios) + " |",
                  "|---" * (len(scenarios) + 1) + "|"]
        for label, results in rows.items():
            cells = ["-" if results[s].get(key) is None else fmt.format(results[s][key])
                     for s in scenarios]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def mean_over_seeds(runs: list[dict]) -> dict[str, dict]:
    scenarios = runs[0]["final"]
    return {
        scenario: {
            key: statistics.mean(r["final"][scenario][key] for r in runs)
            for key, _, _ in METRICS
        }
        for scenario in scenarios
    }


def main():
    root = Path("outputs") / time.strftime("memory_study_%Y%m%d_%H%M%S")
    root.mkdir(parents=True)
    (root / "settings.json").write_text(json.dumps(SETTINGS, indent=2))
    print(f"RESULTS_DIRECTORY={root.resolve()}", flush=True)

    jobs = [(arm, seed) for arm in SETTINGS["arms"] for seed in SETTINGS["training_seeds"]]
    workers = min(len(jobs), max(1, (os.cpu_count() or 2) - 2))
    runs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_arm, arm, seed, str(root / f"{arm}_seed{seed}")) for arm, seed in jobs
        ]
        print(f"STARTED {len(jobs)} runs on {workers} workers", flush=True)
        for future in as_completed(futures):
            run = future.result()
            runs.append(run)
            print(f"DONE {run['arm']} seed {run['seed']} in {run['seconds']:.0f}s", flush=True)

    curriculum = parse_curriculum(SETTINGS["curriculum"])
    scenarios = list(dict.fromkeys(stage.scenario for stage in curriculum))
    env_config = {**SETTINGS["env_config"], "fire_stage": curriculum[0].fire_stage}
    references = {
        name: evaluation_suite(
            policy, env_config, scenarios, SETTINGS["eval_episodes"], SETTINGS["eval_seed"]
        )
        for name, policy in (("random", RandomPolicy()), ("oracle", OraclePolicy()))
    }
    by_arm = {
        arm: mean_over_seeds([r for r in runs if r["arm"] == arm]) for arm in SETTINGS["arms"]
    }
    (root / "summary.json").write_text(
        json.dumps({"runs": runs, "mean_by_arm": by_arm, "references": references}, indent=2)
    )
    seeds = ", ".join(map(str, SETTINGS["training_seeds"]))
    table = markdown_table({**{f"{arm} (mean of seeds {seeds})": r for arm, r in by_arm.items()},
                            "random (reference)": references["random"],
                            "oracle (reference)": references["oracle"]})
    per_seed = markdown_table(
        {f"{r['arm']} seed {r['seed']}": r["final"]
         for r in sorted(runs, key=lambda r: (r["arm"], r["seed"]))}
    )
    (root / "summary.md").write_text(
        "# Memory study: final evaluation\n\n"
        f"{SETTINGS['algorithm'].upper()}, curriculum `{SETTINGS['curriculum']}`, "
        f"{SETTINGS['eval_episodes']} evaluation episodes per scenario (seeds "
        f"{SETTINGS['eval_seed']}+).\n\n" + cost_table(runs) + "\n" + table
        + "\n## Per training seed\n\nCompare with the means above: a difference between "
        "arms smaller than the spread between seeds is not evidence of an effect.\n\n"
        + per_seed
    )
    print(cost_table(runs) + "\n" + table, flush=True)
    print("STUDY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
