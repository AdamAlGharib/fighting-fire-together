"""Fire-dynamics calibration (report notes 4.18): how realistic, and how hard, is the fire?

Upstream fire rules: a healthy tile ignites with probability 1 - (1 - alpha)^n per step (n burning
neighbours); a burning tile burns out (becomes burnt, no fuel left) with probability 1 - beta per step.
An extinguisher's 3x3 square turns burning tiles back to healthy, protected from re-ignition for
``reignition_cooldown`` steps. With beta = 0.99 a tile burns for about 100 steps on average, so fires
hardly burn out and grow outward; with a 3-step cooldown, extinguished tiles re-ignite behind the
extinguishers.

This study plays random movement, the oracle, and a trained model (no retraining) on a grid of
burn-out rates and cooldowns, on the meta-map setup with rectangular houses, and reports containment,
houses saved, forest saved, episode length, and re-ignitions (extinguished tiles that burn again,
with the median delay). Run one setting per job, then summarize:

    python -m fighting_fire_together.studies.fire_dynamics --beta 0.95 --cooldown 15 --model RUN
    python -m fighting_fire_together.studies.fire_dynamics --summarize

Outputs: ``outputs/runs/fire-dynamics/beta<b>_cooldown<c>.json`` and ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from fighting_fire_together.env import BURNING, base_env_config, make_env
from fighting_fire_together.evaluation import seed_everything
from fighting_fire_together.paths import RUNS
from fighting_fire_together.policies import OraclePolicy, RandomPolicy, trained_policy
from fighting_fire_together.studies.meta_map import HOUSES, SETTINGS
from fighting_fire_together.training import load_checkpoint

SCENARIOS = [("2", 0.05), ("3", 0.06), ("3", 0.08), ("random3", 0.06), ("random", 0.10)]
BETAS = [0.99, 0.95, 0.90]
COOLDOWNS = [3, 15, 1000]  # 1000 > any episode: extinguished ground never re-ignites.
EPISODES, SEED = 30, 30000
OUTPUT = RUNS / "fire-dynamics"


def play(policy, config: dict, scenario: tuple) -> dict[str, float]:
    """Episodes of one scenario: outcome means plus re-ignitions of extinguished tiles."""
    stage, alpha = scenario
    env = make_env(**{**config, "fire_stage": stage, "alpha": alpha})
    rows, delays = [], []
    try:
        for episode in range(EPISODES):
            seed_everything(SEED + episode)
            observations, _ = env.reset(seed=SEED + episode)
            extinguished: dict[tuple[int, int], int] = {}  # tile -> step it was put out
            reignited, done, info = 0, False, {}
            while not done:
                before = env.tree_states() == BURNING
                action = env.joint_action(policy.moves(env, observations))
                observations, _, terminated, truncated, infos = env.step(action)
                info, done = infos["0"], terminated or truncated
                now = env.tree_states() == BURNING
                step = env.upstream.step_count
                for y, x in np.argwhere(now):
                    if (x, y) in extinguished:
                        delays.append(step - extinguished.pop((x, y)))
                        reignited += 1
                for x, y in env.upstream.protected_through:  # Put out this step.
                    if before[y, x] and not now[y, x]:
                        extinguished[(x, y)] = step
            rows.append({"contained": info["time_to_contain"] is not None,
                         "buildings_saved": info["buildings_saved"],
                         "forest_saved": info["forest_saved"], "steps": info["steps"],
                         "reignited": reignited})
    finally:
        env.close()
    out = {k: statistics.mean(float(r[k]) for r in rows) for k in rows[0]}
    out["reignition_delay_median"] = float(np.median(delays)) if delays else None
    return out


def run(beta: float, cooldown: int, model: Path | None) -> None:
    config = {**SETTINGS["env_config"], **HOUSES, "beta": beta, "reignition_cooldown": cooldown}
    policies = {"random": (RandomPolicy(), base_env_config(config)),
                "oracle": (OraclePolicy(), base_env_config(config))}
    if model is not None:
        learner, saved = load_checkpoint(model / "model.pt")
        trained = {**saved["env_config"], "beta": beta, "reignition_cooldown": cooldown}
        policies[f"model:{model.name}"] = (trained_policy(learner, saved), trained)
    results = {name: {f"{s}@{a}": play(policy, cfg, (s, a)) for s, a in SCENARIOS}
               for name, (policy, cfg) in policies.items()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"beta{beta}_cooldown{cooldown}.json"
    path.write_text(json.dumps({"beta": beta, "cooldown": cooldown, "episodes": EPISODES,
                                "seed": SEED, "results": results}, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


def summarize() -> str:
    records = [json.loads(p.read_text()) for p in sorted(OUTPUT.glob("beta*_cooldown*.json"))]
    labels = [f"{s}@{a}" for s, a in SCENARIOS]
    lines = [f"# Fire-dynamics calibration: {EPISODES} episodes per scenario from seed {SEED}", "",
             "beta: chance per step that a burning tile keeps burning (mean burn time 1 / (1 - beta) "
             "steps). cooldown: steps an extinguished tile is protected (1000 = rest of the episode).", ""]
    for metric, title, fmt in [("contained", "Contained", "{:.0%}"),
                               ("buildings_saved", "Houses saved (of 3)", "{:.2f}"),
                               ("forest_saved", "Forest saved (tiles)", "{:.0f}"),
                               ("reignited", "Re-ignitions per episode", "{:.1f}")]:
        lines += [f"## {title}", "", "| beta | cooldown | policy | " + " | ".join(labels) + " |",
                  "|---|---|---|" + "---|" * len(labels)]
        for r in records:
            for name, by in r["results"].items():
                cells = [fmt.format(by[k][metric]) for k in labels]
                lines.append(f"| {r['beta']} | {r['cooldown']} | {name} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--beta", type=float)
    parser.add_argument("--cooldown", type=int)
    parser.add_argument("--model", type=Path, help="A trained run folder to play as well")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        text = summarize()
        (OUTPUT / "summary.md").write_text(text)
        print(text)
        return
    if args.beta is None or args.cooldown is None:
        parser.error("--beta and --cooldown are required unless --summarize")
    run(args.beta, args.cooldown, args.model)


if __name__ == "__main__":
    main()
