"""Run a matched IPPO/MAPPO comparison on a shared curriculum and evaluation suite.

Both algorithms get the same curriculum, step budget, training seeds, and fixed
evaluation seeds. Random movement and the privileged oracle are scored on the
same suite as lower and upper reference points.
"""

import contextlib
import json
import time
from pathlib import Path

from fighting_fire_together.curriculum import parse_curriculum
from fighting_fire_together.evaluation import evaluation_suite
from fighting_fire_together.policies import OraclePolicy, RandomPolicy
from fighting_fire_together.training import train

SETTINGS = {
    # Spread rates ramp up per stage; the oracle contains all of these scenarios.
    "curriculum": "1@0.03:25000,2@0.05:25000,3@0.06:25000,random@0.08:25000",
    "algorithms": ["ippo", "mappo"],
    "rollout_steps": 256,
    "training_seeds": [7, 8, 9],
    "eval_episodes": 50,
    "eval_seed": 10000,
    "env_config": {
        "size": 17,
        "max_steps": 100,
        "scout_count": 2,
        "extinguisher_count": 3,
        "communication_enabled": True,
        "coverage_weight": 0.1,
        "explore_weight": 0.02,
        "spot_weight": 0.5,
    },
}


def main():
    root = Path("outputs") / time.strftime("policy_comparison_%Y%m%d_%H%M%S")
    root.mkdir(parents=True)
    (root / "settings.json").write_text(json.dumps(SETTINGS, indent=2))
    curriculum = parse_curriculum(SETTINGS["curriculum"])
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
            output = root / name
            output.mkdir()
            print(f"START {name}", flush=True)
            with (output / "console.log").open("w") as log, contextlib.redirect_stdout(log):
                _, training = train(
                    algorithm,
                    curriculum=curriculum,
                    output=output,
                    rollout_steps=SETTINGS["rollout_steps"],
                    seed=seed,
                    eval_episodes=SETTINGS["eval_episodes"],
                    eval_seed=SETTINGS["eval_seed"],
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
