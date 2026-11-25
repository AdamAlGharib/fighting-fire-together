"""Run a matched local IPPO/MAPPO comparison, preserving logs and episode records."""

import contextlib
import json
import statistics
import time
from pathlib import Path

from fighting_fire_together import ippo, mappo


def main():
    root = Path("outputs") / time.strftime("policy_comparison_%Y%m%d_%H%M%S")
    root.mkdir(parents=True)
    settings = dict(steps=100000, rollout_steps=256, training_seeds=[7, 8, 9],
                    evaluation_seed=10000, evaluation_episodes=100,
                    env_config=dict(size=17, max_steps=100, communication_enabled=True))
    (root / "settings.json").write_text(json.dumps(settings, indent=2))
    summary = []
    print(f"RESULTS_DIRECTORY={root.resolve()}", flush=True)
    for seed in settings["training_seeds"]:
        for name, module in (("ippo", ippo), ("mappo", mappo)):
            output = root / f"{name}_seed{seed}"
            output.mkdir()
            started = time.monotonic()
            print(f"START {name} seed={seed}", flush=True)
            with (output / "console.log").open("w") as log, contextlib.redirect_stdout(log):
                module.train(total_steps=settings["steps"],
                             rollout_steps=settings["rollout_steps"], seed=seed,
                             output=str(output), **settings["env_config"])
                records = module.evaluate(output / "model.pt", episodes=100, seed=10000)
                random_records = module.evaluate(output / "model.pt", episodes=100,
                                                 seed=10000, random_policy=True)
            (output / "evaluation.json").write_text(json.dumps(records, indent=2))
            (output / "random_evaluation.json").write_text(json.dumps(random_records, indent=2))
            row = dict(algorithm=name, training_seed=seed,
                       seconds=round(time.monotonic() - started, 1))
            for metric in ("reward", "forest_saved", "buildings_saved", "steps"):
                row[metric] = statistics.mean(r[metric] for r in records)
                row[f"random_{metric}"] = statistics.mean(r[metric] for r in random_records)
            summary.append(row)
            (root / "summary.json").write_text(json.dumps(summary, indent=2))
            print(f"DONE {json.dumps(row)}", flush=True)
    print("COMPARISON_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
