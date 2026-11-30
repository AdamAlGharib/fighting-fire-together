"""Run a matched IPPO/MAPPO comparison on a shared curriculum and evaluation suite.

Both algorithms get the same curriculum, step budget, training seeds, and fixed
evaluation seeds. Random movement and the privileged oracle are scored on the
same suite as lower and upper reference points. Trains six runs one after another
(about an hour each at 100k steps): run it inside a Slurm job, not on a login node.

    python -m fighting_fire_together.studies.policy_comparison
"""

import argparse
import json
import time

from fighting_fire_together.curriculum import parse_curriculum
from fighting_fire_together.evaluation import evaluation_suite
from fighting_fire_together.paths import run_directory
from fighting_fire_together.policies import OraclePolicy, RandomPolicy
from fighting_fire_together.training import train

SETTINGS = {
    # Spread rates ramp up per stage; the oracle contains all of these scenarios.
    "curriculum": "1@0.03:25000,2@0.05:25000,3@0.06:25000,random@0.08:25000",
    "algorithms": ["ippo", "mappo"],
    "rollout_steps": 256,
    "replay": 0.3,
    "training_seeds": [7, 8, 9],
    "eval_episodes": 50,
    "eval_seed": 10000,
    "env_config": {
        "size": 17,
        "max_steps": 100,
        "scout_count": 2,
        "extinguisher_count": 3,
        "communication_enabled": True,
        "random_spawn": True,
        # Best settings of the jitter study (report notes 4.8), mask-only arm.
        "coverage_weight": 0.5,
        "explore_weight": 0.02,
        "spot_weight": 0.5,
        "scout_coverage_weight": 0.01,
    },
}


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()  # Only --help.
    curriculum = parse_curriculum(SETTINGS["curriculum"])
    steps = sum(stage.steps for stage in curriculum)
    study = time.strftime("policy-comparison_%Y%m%d_%H%M%S")
    root = run_directory(study, steps)  # Each run logs to outputs/logs/<budget>/<study>/.
    root.mkdir(parents=True)
    (root / "settings.json").write_text(json.dumps(SETTINGS, indent=2))
    scenarios = list(dict.fromkeys(stage.scenario for stage in curriculum))
    env_config = {**SETTINGS["env_config"], "fire_stage": curriculum[0].fire_stage}
    print(f"RESULTS_DIRECTORY={root.resolve()}", flush=True)

    def suite(policy):
        return evaluation_suite(
            policy, env_config, scenarios, SETTINGS["eval_episodes"], SETTINGS["eval_seed"]
        )

    summary = {"random": suite(RandomPolicy()), "oracle": suite(OraclePolicy())}
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    for seed in SETTINGS["training_seeds"]:
        for algorithm in SETTINGS["algorithms"]:
            name = f"{algorithm}_seed{seed}"
            print(f"START {name}", flush=True)
            _, training = train(
                algorithm,
                curriculum=curriculum,
                output=run_directory(f"{study}/{name}", steps),
                rollout_steps=SETTINGS["rollout_steps"],
                seed=seed,
                eval_episodes=SETTINGS["eval_episodes"],
                eval_seed=SETTINGS["eval_seed"],
                replay=SETTINGS["replay"],
                **SETTINGS["env_config"],
            )
            summary[name] = {
                "seconds": training["seconds"],
                "final": training["evaluations"][-1]["results"],
            }
            (root / "summary.json").write_text(json.dumps(summary, indent=2))
            print(f"DONE {name} {json.dumps(summary[name])}", flush=True)
    print("COMPARISON_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
