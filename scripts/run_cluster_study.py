"""Cluster (meta-map) study, report notes 4.10: do clustered fire reports help?

On a larger map (size 21, 150-step limit), every arm uses the best settings so
far (wait-step mask, coverage weight 0.5, position sharing, per-extinguisher
rewards) and differs only in what scouts report and what the critic sees:

- nearest          one fire tile per scout (current protocol), MAPPO
- view             clusters of the fires scouts see now, as reports and targets
- memory           clusters of the scouts' shared memory (team meta-map)
- view_critic      view, plus MAPPO critics on the privileged global state
- memory_critic    memory, plus MAPPO critics on the privileged global state

    outputs/runs/200k/<study>/<arm>_seed<seed>/   model, training.json, diagnostics
    outputs/runs/200k/<study>/summary.md
    outputs/logs/200k/<study>/<arm>_seed<seed>.log

    python scripts/run_cluster_study.py                     # all arms, seeds 7 and 8
    python scripts/run_cluster_study.py --arms memory --seeds 7 --no-summary   # one job
    python scripts/run_cluster_study.py --summarize          # table from finished runs

On a cluster, run one arm and seed per job (``--no-summary``), then
``--summarize`` once all jobs are done. Each run uses one CPU thread; a GPU does
not help (small networks, CPU-bound simulation).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from diagnose_extinguishers import diagnose

from fighting_fire_together.curriculum import parse_curriculum
from fighting_fire_together.evaluation import evaluation_suite
from fighting_fire_together.paths import run_directory
from fighting_fire_together.policies import OraclePolicy, RandomPolicy
from fighting_fire_together.training import train

CURRICULUM = "1@0.03:50000,2@0.05:50000,3@0.06:50000,random@0.08:50000"
SETTINGS = {
    "rollout_steps": 256,
    "replay": 0.3,
    "eval_episodes": 20,
    "eval_seed": 10000,
    "env_config": {
        "size": 21,
        "max_steps": 150,
        "scout_count": 2,
        "extinguisher_count": 3,
        "communication_enabled": True,
        "random_spawn": True,
        "coverage_weight": 0.5,
        "explore_weight": 0.02,
        "spot_weight": 0.5,
        "scout_coverage_weight": 0.01,
        "share_positions": True,
        "agent_coverage": True,
    },
}
CLUSTERS = {"variant": "clusters", "cluster_radius": 2, "cluster_slots": 3}
GLOBAL_CRITIC = {"global_critic_state": True}
ARMS = {  # arm -> (algorithm, environment options on top of SETTINGS)
    "nearest": ("mappo", {}),
    "view": ("mappo", {**CLUSTERS, "report_source": "view"}),
    "memory": ("mappo", {**CLUSTERS, "report_source": "memory"}),
    "view_critic": ("mappo_global", {**CLUSTERS, "report_source": "view", **GLOBAL_CRITIC}),
    "memory_critic": ("mappo_global", {**CLUSTERS, "report_source": "memory", **GLOBAL_CRITIC}),
}
CURRICULUM_STAGES = parse_curriculum(CURRICULUM)
STEPS = sum(stage.steps for stage in CURRICULUM_STAGES)
SCENARIOS = list(dict.fromkeys(stage.scenario for stage in CURRICULUM_STAGES))


def run_arm(study: str, arm: str, seed: int) -> Path:
    algorithm, options = ARMS[arm]
    output = run_directory(f"{study}/{arm}_seed{seed}", STEPS)
    train(
        algorithm,
        curriculum=CURRICULUM_STAGES,
        output=output,
        rollout_steps=SETTINGS["rollout_steps"],
        seed=seed,
        eval_episodes=SETTINGS["eval_episodes"],
        eval_seed=SETTINGS["eval_seed"],
        replay=SETTINGS["replay"],
        **SETTINGS["env_config"],
        **options,
    )
    report = diagnose(output / "model.pt", SETTINGS["eval_episodes"], SETTINGS["eval_seed"], True)
    (output / "extinguisher-diagnostics.txt").write_text(report + "\n")
    return output


def references() -> dict[str, dict]:
    """Random movement and the oracle on the same suite (base environment)."""
    config = {**SETTINGS["env_config"], "fire_stage": SCENARIOS[0][0]}
    args = (config, SCENARIOS, SETTINGS["eval_episodes"], SETTINGS["eval_seed"])
    return {"random": evaluation_suite(RandomPolicy(), *args),
            "oracle": evaluation_suite(OraclePolicy(), *args)}


def summary_table(rows: dict[str, list[dict]], metric: str, fmt: str) -> str:
    """One row per arm (mean over its runs' final evaluations), one column per scenario."""
    scenarios = list(next(iter(rows.values()))[0])
    lines = ["| arm | " + " | ".join(scenarios) + " |", "|---|" + "---|" * len(scenarios)]
    for name, results in rows.items():
        cells = [fmt.format(statistics.mean(r[s][metric] for r in results)) for s in scenarios]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", default="cluster-study", help="Folder name under runs/200k")
    parser.add_argument("--arms", default=",".join(ARMS), help="Comma-separated subset of arms")
    parser.add_argument("--seeds", default="7,8")
    parser.add_argument("--workers", type=int, help="Parallel runs (default: one per run)")
    parser.add_argument("--no-summary", action="store_true", help="Train only; summarize later")
    parser.add_argument(
        "--summarize", action="store_true", help="Skip training; summarize finished runs"
    )
    args = parser.parse_args()
    arms = args.arms.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    unknown = set(arms) - set(ARMS)
    if unknown:
        parser.error(f"unknown arms {sorted(unknown)}; choose from {list(ARMS)}")

    if not args.summarize:
        jobs = [(args.study, arm, seed) for arm in arms for seed in seeds]
        with ProcessPoolExecutor(max_workers=args.workers or len(jobs)) as pool:
            for output in pool.map(run_arm, *zip(*jobs, strict=True)):
                print(f"done: {output}", flush=True)
    if args.no_summary:
        return
    reference = references()

    rows = {
        f"{arm} (seeds {args.seeds})": [
            json.loads((run_directory(f"{args.study}/{arm}_seed{s}", STEPS) / "training.json")
                       .read_text())["evaluations"][-1]["results"]
            for s in seeds
        ]
        for arm in arms
    }
    rows.update({f"{name} (reference)": [results] for name, results in reference.items()})
    sections = [
        f"### {title}\n\n{summary_table(rows, metric, fmt)}"
        for title, metric, fmt in [
            ("Contained", "contained_fraction", "{:.0%}"),
            ("Task reward", "task_reward", "{:.1f}"),
            ("Extinguisher back-and-forth", "extinguisher_backtrack", "{:.0%}"),
        ]
    ]
    root = run_directory(args.study, STEPS)
    (root / "references.json").write_text(json.dumps(reference, indent=2))
    (root / "summary.md").write_text(
        f"# {args.study}\n\nCurriculum `{CURRICULUM}`; settings {json.dumps(SETTINGS)}; "
        f"arms {json.dumps({a: ARMS[a] for a in arms})}\n\n" + "\n\n".join(sections) + "\n"
    )
    print("\n\n".join(sections))


if __name__ == "__main__":
    main()
