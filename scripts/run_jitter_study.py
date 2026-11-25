"""Jitter study (report notes 4.8): coverage weight and extinguisher coordination.

Arms differ only in the options listed in ``ARMS``; every arm masks wait steps
to STILL (always on in the environment). Runs train in parallel, then each is
diagnosed with ``diagnose_extinguishers.py`` and a summary is written:

    outputs/runs/100k/<study>/<arm>_seed<seed>/   model, training.json, diagnostics
    outputs/runs/100k/<study>/summary.md
    outputs/logs/100k/<study>/<arm>_seed<seed>.log

    python scripts/run_jitter_study.py
    python scripts/run_jitter_study.py --study repro-check --arms coord_cw0.5 --seeds 7
    python scripts/run_jitter_study.py --study ippo-study --algorithm ippo --arms mask_cw0.5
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
from fighting_fire_together.paths import run_directory
from fighting_fire_together.training import train

CURRICULUM = "1@0.03:25000,2@0.05:25000,3@0.06:25000,random@0.08:25000"
SETTINGS = {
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
        "explore_weight": 0.02,
        "spot_weight": 0.5,
        "scout_coverage_weight": 0.01,
    },
}
COORDINATION = {"agent_coverage": True, "share_positions": True}
ARMS = {
    "mask_cw0.1": {"coverage_weight": 0.1},
    "mask_cw0.5": {"coverage_weight": 0.5},
    "coord_cw0.1": {"coverage_weight": 0.1, **COORDINATION},
    "coord_cw0.5": {"coverage_weight": 0.5, **COORDINATION},
}
STEPS = sum(stage.steps for stage in parse_curriculum(CURRICULUM))


def run_arm(study: str, arm: str, seed: int, algorithm: str) -> Path:
    output = run_directory(f"{study}/{arm}_seed{seed}", STEPS)
    train(
        algorithm,
        curriculum=parse_curriculum(CURRICULUM),
        output=output,
        rollout_steps=SETTINGS["rollout_steps"],
        seed=seed,
        eval_episodes=SETTINGS["eval_episodes"],
        eval_seed=SETTINGS["eval_seed"],
        replay=SETTINGS["replay"],
        **SETTINGS["env_config"],
        **ARMS[arm],
    )
    report = diagnose(output / "model.pt", SETTINGS["eval_episodes"], SETTINGS["eval_seed"], True)
    (output / "extinguisher-diagnostics.txt").write_text(report + "\n")
    return output


def summary_table(study: str, arms: list[str], seeds: list[int]) -> str:
    metrics = [("contained_fraction", "{:.0%}"), ("task_reward", "{:.1f}"),
               ("extinguisher_backtrack", "{:.0%}")]
    sections = []
    for metric, fmt in metrics:
        rows, scenarios = [], None
        for arm in arms:
            results = [
                json.loads((run_directory(f"{study}/{arm}_seed{s}", STEPS) / "training.json")
                           .read_text())["evaluations"][-1]["results"]
                for s in seeds
            ]
            scenarios = list(results[0])
            cells = [fmt.format(statistics.mean(r[k][metric] for r in results)) for k in scenarios]
            rows.append(f"| {arm} | " + " | ".join(cells) + " |")
        header = "| arm (mean of seeds " + ", ".join(map(str, seeds)) + ") | " + " | ".join(scenarios)
        sections.append(f"### {metric}\n\n{header} |\n|---|" + "---|" * len(scenarios) + "\n"
                        + "\n".join(rows))
    return "\n\n".join(sections)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--study", default="jitter-study", help="Folder name under runs/100k")
    parser.add_argument("--arms", default=",".join(ARMS), help="Comma-separated subset of arms")
    parser.add_argument("--seeds", default="7,8")
    parser.add_argument("--algorithm", choices=("mappo", "ippo"), default="mappo")
    args = parser.parse_args()
    arms = args.arms.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    unknown = set(arms) - set(ARMS)
    if unknown:
        parser.error(f"unknown arms {sorted(unknown)}; choose from {list(ARMS)}")
    jobs = [(args.study, arm, seed, args.algorithm) for arm in arms for seed in seeds]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        for output in pool.map(run_arm, *zip(*jobs, strict=True)):
            print(f"done: {output}", flush=True)
    summary = summary_table(args.study, arms, seeds)
    path = run_directory(args.study, STEPS) / "summary.md"
    path.write_text(f"# {args.study} ({args.algorithm.upper()})\n\nCurriculum `{CURRICULUM}`, settings {json.dumps(SETTINGS)}\n\n"
                    f"{summary}\n")
    print(summary)


if __name__ == "__main__":
    main()
