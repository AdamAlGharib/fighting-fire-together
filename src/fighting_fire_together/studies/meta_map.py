"""Meta-map studies (report notes 4.10-4.14): every arm trained on the same larger task.

All studies share one setup: map size 21, 150-step limit, 200k-step curriculum (50k per
stage), and the best settings so far (wait-step mask, coverage weight 0.5, position
sharing, per-extinguisher rewards). They differ only in their arms (``STUDIES``):

- cluster-study (4.10): what scouts report and what the critic sees
    nearest        one fire tile per scout (the original protocol), MAPPO
    view           clusters of the fires scouts see now, as reports and targets
    memory         clusters of the scouts' shared memory (team meta-map)
    view_critic    view, plus MAPPO critics on the privileged global state
    memory_critic  memory, plus MAPPO critics on the privileged global state
- ippo-cluster-study (4.11): the same without centralized training
    ippo_nearest, ippo_memory
- source-study (4.12): messages vs coverage targets, on memory_critic
    msg_memory_tgt_view, msg_view_tgt_memory   (the other two corners: view_critic, memory_critic)
- critic-ablation (4.13): parts of memory_critic's global state zeroed
    critic_no_fires, critic_no_positions
- intent-study (4.14): extinguishers announce "I'm going to this fire, ETA N" (intent.py)
    intent_movement (inferred from moves), intent_learned (chosen by the policy)
- work-splitting (4.15): three fires at 300k steps, all on memory_critic
    memory_critic (control, default curriculum scaled to 300k), rebalanced (half the budget
    on three fires, incl. three fires at random tiles)

An arm may bring its own curriculum (and so its own budget, the folder under runs/); all arms
of a study share one budget.

    outputs/runs/200k/<study>/<arm>_seed<seed>/   model, training.json, diagnostics
    outputs/runs/200k/<study>/summary.md
    outputs/logs/200k/<study>/<arm>_seed<seed>.log

    python -m fighting_fire_together.studies.meta_map --study cluster-study --seeds 7,8      # all arms, in parallel
    python -m fighting_fire_together.studies.meta_map --study intent-study --arms intent_learned --seeds 7 --no-summary
    python -m fighting_fire_together.studies.meta_map --study intent-study --seeds 7,8,9,10,11 --summarize
    python -m fighting_fire_together.studies.meta_map --study work-splitting --seeds 7,8 --list-runs   # run folders

On a cluster, run one arm and seed per job (``--no-summary``), then ``--summarize`` once
all jobs are done. Each run uses one CPU thread; a GPU does not help (small networks,
CPU-bound simulation). Fresh-episode and held-out evaluation: ``studies.reevaluation``;
division of labour: ``studies.separation``.
"""

from __future__ import annotations

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fighting_fire_together.studies.diagnostics import diagnose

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
MEMORY_CRITIC = {**CLUSTERS, "report_source": "memory", **GLOBAL_CRITIC}  # Best setup of 4.10.
INTENT = {**MEMORY_CRITIC, "variant": "intent"}
# Work-splitting study (4.15): 1.5x the budget. The control scales the default curriculum; the
# rebalanced one spends half the budget on three fires (fixed and random tiles) while every
# other scenario keeps at least 45k steps (the default gives each 50k at 200k).
CURRICULUM_300K = "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"
REBALANCED_300K = "1@0.03:45000,2@0.05:60000,3@0.06:75000,random3@0.06:75000,random@0.08:45000"
STUDIES = {  # study -> arm -> (algorithm, environment options on top of SETTINGS[, curriculum])
    "cluster-study": {
        "nearest": ("mappo", {}),
        "view": ("mappo", {**CLUSTERS, "report_source": "view"}),
        "memory": ("mappo", {**CLUSTERS, "report_source": "memory"}),
        "view_critic": ("mappo_global", {**CLUSTERS, "report_source": "view", **GLOBAL_CRITIC}),
        "memory_critic": ("mappo_global", MEMORY_CRITIC),
    },
    "ippo-cluster-study": {
        "ippo_nearest": ("ippo", {}),
        "ippo_memory": ("ippo", {**CLUSTERS, "report_source": "memory"}),
    },
    "source-study": {
        "msg_memory_tgt_view": ("mappo_global", {**MEMORY_CRITIC, "target_source": "view"}),
        "msg_view_tgt_memory": (
            "mappo_global", {**MEMORY_CRITIC, "report_source": "view", "target_source": "memory"}),
    },
    "critic-ablation": {
        "critic_no_fires": ("mappo_global", {**MEMORY_CRITIC, "global_state_drop": ["fires"]}),
        "critic_no_positions": (
            "mappo_global", {**MEMORY_CRITIC, "global_state_drop": ["positions"]}),
    },
    "intent-study": {
        "intent_movement": ("mappo_global", {**INTENT, "intent_source": "movement"}),
        "intent_learned": ("mappo_global", {**INTENT, "intent_source": "learned"}),
    },
    "work-splitting": {
        "memory_critic": ("mappo_global", MEMORY_CRITIC, CURRICULUM_300K),
        "rebalanced": ("mappo_global", MEMORY_CRITIC, REBALANCED_300K),
    },
}
CURRICULUM_STAGES = parse_curriculum(CURRICULUM)
STEPS = sum(stage.steps for stage in CURRICULUM_STAGES)
SCENARIOS = list(dict.fromkeys(stage.scenario for stage in CURRICULUM_STAGES))


def arm_spec(study: str, arm: str) -> tuple[str, dict, list, int]:
    """(algorithm, options, curriculum stages, step budget) of one arm."""
    algorithm, options, *curriculum = STUDIES[study][arm]
    stages = parse_curriculum(curriculum[0]) if curriculum else CURRICULUM_STAGES
    return algorithm, options, stages, sum(stage.steps for stage in stages)


def study_budget(study: str) -> int:
    budgets = {arm_spec(study, arm)[3] for arm in STUDIES[study]}
    if len(budgets) != 1:
        raise ValueError(f"arms of {study} must share one step budget, got {sorted(budgets)}")
    return budgets.pop()


def run_folder(study: str, arm: str, seed: int) -> Path:
    return run_directory(f"{study}/{arm}_seed{seed}", study_budget(study))


def run_arm(study: str, arm: str, seed: int) -> Path:
    algorithm, options, stages, _ = arm_spec(study, arm)
    output = run_folder(study, arm, seed)
    train(
        algorithm,
        curriculum=stages,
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


def references(scenarios: list = SCENARIOS) -> dict[str, dict]:
    """Random movement and the oracle on the same suite (base environment)."""
    config = {**SETTINGS["env_config"], "fire_stage": scenarios[0][0]}
    args = (config, scenarios, SETTINGS["eval_episodes"], SETTINGS["eval_seed"])
    return {"random": evaluation_suite(RandomPolicy(), *args),
            "oracle": evaluation_suite(OraclePolicy(), *args)}


def summary_table(rows: dict[str, list[dict]], metric: str, fmt: str) -> str:
    """One row per arm (mean over its runs' final evaluations), one column per scenario
    that every row was evaluated on."""
    scenarios = [s for s in next(iter(rows.values()))[0]
                 if all(s in r for results in rows.values() for r in results)]
    lines = ["| arm | " + " | ".join(scenarios) + " |", "|---|" + "---|" * len(scenarios)]
    for name, results in rows.items():
        cells = [fmt.format(statistics.mean(r[s][metric] for r in results)) for s in scenarios]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", default="cluster-study", choices=STUDIES,
                        help="Which arms to run; also the folder name under runs/200k")
    parser.add_argument("--arms", help="Comma-separated subset of the study's arms (default: all)")
    parser.add_argument("--seeds", default="7,8")
    parser.add_argument("--workers", type=int, help="Parallel runs (default: one per run)")
    parser.add_argument("--no-summary", action="store_true", help="Train only; summarize later")
    parser.add_argument(
        "--summarize", action="store_true", help="Skip training; summarize finished runs"
    )
    parser.add_argument("--list-runs", action="store_true", help="Print the run folders and exit")
    args = parser.parse_args()
    study_arms = STUDIES[args.study]
    arms = args.arms.split(",") if args.arms else list(study_arms)
    seeds = [int(s) for s in args.seeds.split(",")]
    unknown = set(arms) - set(study_arms)
    if unknown:
        parser.error(f"unknown arms {sorted(unknown)} for {args.study}; choose from {list(study_arms)}")
    if args.list_runs:
        print("\n".join(str(run_folder(args.study, a, s).resolve()) for a in arms for s in seeds))
        return

    if not args.summarize:
        jobs = [(args.study, arm, seed) for arm in arms for seed in seeds]
        with ProcessPoolExecutor(max_workers=args.workers or len(jobs)) as pool:
            for output in pool.map(run_arm, *zip(*jobs, strict=True)):
                print(f"done: {output}", flush=True)
    if args.no_summary:
        return
    scenarios = list(dict.fromkeys(
        stage.scenario for arm in arms for stage in arm_spec(args.study, arm)[2]))
    reference = references(scenarios)

    rows = {
        f"{arm} (seeds {args.seeds})": [
            json.loads((run_folder(args.study, arm, s) / "training.json")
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
    root = run_directory(args.study, study_budget(args.study))
    (root / "references.json").write_text(json.dumps(reference, indent=2))
    (root / "summary.md").write_text(
        f"# {args.study}\n\nDefault curriculum `{CURRICULUM}`; settings {json.dumps(SETTINGS)}; "
        f"arms {json.dumps({a: study_arms[a] for a in arms})}\n\n" + "\n\n".join(sections) + "\n"
    )
    print("\n\n".join(sections))


if __name__ == "__main__":
    main()
