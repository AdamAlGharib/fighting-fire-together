"""Study registry (report notes 4.10-4.20): every arm trained on the same larger task.

All arms share one setup (``SETTINGS``): map size 21, 150-step limit, two scouts and three
extinguishers, and the training fixes of 4.8 (wait-step mask, coverage weight 0.5, position
sharing, per-extinguisher rewards). Studies follow the project's development, old fire first.
Every study up to qmix-longer ran with *cluster* reports (centre and size of grouped fire; commit
199bd7d); the meta-map now reports fire tiles, so re-running one of those arms trains the tile
version (no-clusters checks that this changes nothing).

Old fire (beta 0.99, 3-step cooldown, 1x1 houses unless stated):
- cluster-study (4.10): what scouts report and what the critic sees
    nearest (one fire tile per scout), view (clusters in view), memory (clusters of the shared
    memory: the meta-map), view_critic / memory_critic (plus a critic on the global state)
- ippo-cluster-study (4.11): ippo_nearest, ippo_memory (the same without centralized training)
- work-splitting (4.15): 300k steps; memory_critic (control) vs rebalanced (half the budget on
    three fires)
- scout-search (4.16): rectangular houses; scouts idling and hugging walls. scouts_move (no
    STILL), scouts_explore (exploration 0.1), scouts_explore_high (0.3), scouts_coverage, and no
    STILL plus exploration 0.1 / 0.2 / 0.3 (scouts_explore_move, _mid, _high = SCOUT_BASE)
- house-protection (4.17): threat_reports (reports say how close a fire is to a house); on
    SCOUT_BASE: scouts, scouts_threat, scouts_penalty (house loss 50), scouts_threat_penalty.
    Its memory_critic and scouts folders are links to scout-search's runs.

Realistic fire (4.18-4.20; beta 0.95, 15-step cooldown):
- realistic-fire (4.18): memory_critic, scouts, scouts_threat, scouts_penalty, scouts_threat_penalty
- house-clearance (4.19): FINAL_ENV (houses 3 tiles from fire starts and each other).
    memory_critic, threat_reports, scouts_threat
- core-realistic (4.20): the 4.10-4.11 comparison on FINAL_ENV: nearest, memory, ippo_nearest,
    ippo_memory, memory_critic (links to house-clearance's control), qmix (QMIX: recurrent agent
    networks, mixer on the global state), qmix_ff (feed-forward agent networks), qmix_clear (the first
    implementation: feed-forward, buffer cleared at scenario changes), and on it qmix_buffer,
    qmix_epsilon, qmix_target (one training setting each)
    memory_tiles (clustering ablation: memory_critic with single-tile reports and targets)
- qmix-longer (4.20): qmix and memory_critic on FINAL_SETUP at 450k steps
- no-clusters: memory_critic at 350k steps with clustering removed (tile reports and targets, no
    fire clusters in the critic's state), against the clustered runs at 300k and 450k
- qmix-scouts: QMIX at 350k on the no-clusters setup: qmix (control), qmix_scout_reward (the
    scouts' search rewards in the team reward), qmix_scouts_move (scouts cannot stay put)
- message-vocab: learned messages with 5 or 16 symbols per scout (MAPPO with the global critic,
    350k), to pick the vocabulary of the communication study
- message-held: learned_16_held, learned messages (16 symbols) where symbol 0 is silence and
    extinguishers keep each scout's last message with its age and the sender's position
    (reports.py ``held_messages``); MAPPO with the global critic, 350k; against message-vocab's
    learned_16 and no-clusters' memory_critic
- message-held-variants: one change each from learned_16_held: held_no_position (no sender
    position), held_two_symbols (speak or stay silent: does the vocabulary matter?), held_pointing
    (a symbol points at a block of the scout's view; Mordatch & Abbeel, 2018); MAPPO with the
    global critic, 350k
- communication: the final comparison, IPPO / MAPPO with the global critic / QMIX x no messages /
    hand-coded (memory tile reports) / learned symbols (LEARNED_SYMBOLS), 350k; only the message
    mode differs (shaping and critic state are the same in every mode, reports.py)

An arm may bring its own curriculum (and so its own budget, the folder under runs/); all arms
of a study share one budget.

    outputs/runs/<budget>/<study>/<arm>_seed<seed>/   model, training.json, analysis files
    outputs/runs/<budget>/<study>/summary.md
    outputs/logs/<budget>/<study>/<arm>_seed<seed>.log

    python -m fighting_fire_together.studies.meta_map --study core-realistic --seeds 7,8      # all arms, in parallel
    python -m fighting_fire_together.studies.meta_map --study core-realistic --arms nearest --seeds 7 --no-summary
    python -m fighting_fire_together.studies.meta_map --study core-realistic --seeds 7,8,9,10,11 --summarize
    python -m fighting_fire_together.studies.meta_map --study core-realistic --seeds 7,8 --list-runs   # run folders

On a cluster, run one arm and seed per job (``--no-summary``), then ``--summarize`` once
all jobs are done. Each run uses one CPU thread; a GPU does not help (small networks,
CPU-bound simulation). Outcomes on fresh episodes: ``studies.reevaluation``; how the agents
behave: ``studies.behaviour``.
"""

from __future__ import annotations

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from fighting_fire_together.curriculum import parse_curriculum
from fighting_fire_together.evaluation import evaluation_suite
from fighting_fire_together.paths import run_directory
from fighting_fire_together.policies import OraclePolicy, RandomPolicy
from fighting_fire_together.qmix import QMIXConfig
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
META_MAP = {"variant": "meta_map", "report_slots": 3}  # Reports from the team's memory (4.10).
GLOBAL_CRITIC = {"global_critic_state": True}
MEMORY_CRITIC = {**META_MAP, "report_source": "memory", **GLOBAL_CRITIC}  # Best setup of 4.10.
# Work-splitting study (4.15): 1.5x the budget. The control scales the default curriculum; the
# rebalanced one spends half the budget on three fires (fixed and random tiles) while every
# other scenario keeps at least 45k steps (the default gives each 50k at 200k).
CURRICULUM_300K = "1@0.03:75000,2@0.05:75000,3@0.06:75000,random@0.08:75000"
# QMIX's longer run (4.20): 1.5x the budget again, with the control retrained at the same budget.
CURRICULUM_450K = "1@0.03:112500,2@0.05:112500,3@0.06:112500,random@0.08:112500"
CURRICULUM_350K = "1@0.03:87500,2@0.05:87500,3@0.06:87500,random@0.08:87500"
REBALANCED_300K = "1@0.03:45000,2@0.05:60000,3@0.06:75000,random3@0.06:75000,random@0.08:45000"
# Scout-search (4.16) and house-protection (4.17): rectangular buildings in every arm.
HOUSES = {**MEMORY_CRITIC, "building_shapes": [[2, 2], [2, 3], [1, 2]]}
HOUSES_CONTROL = ("mappo_global", HOUSES, CURRICULUM_300K)
# The scout fix chosen from scout-search (scouts_explore_move_high): base of house-protection round 2.
SCOUT_BASE = {**HOUSES, "explore_weight": 0.3, "scouts_always_move": True}
# Calibrated fire (4.18): burn ~20 steps instead of ~100; extinguished ground safe for 15 steps.
REALISTIC_FIRE = {"beta": 0.95, "reignition_cooldown": 15}
# The final environment (4.19): realistic fire, rectangular houses kept 3 tiles from every fire
# start and from each other. FINAL_SETUP adds the best method (memory reports, global critic).
FINAL_ENV = {"building_shapes": HOUSES["building_shapes"], **REALISTIC_FIRE, "building_clearance": 3}
FINAL_SETUP = {**MEMORY_CRITIC, **FINAL_ENV}
# Message modes on FINAL_SETUP (reports.py). LEARNED_SYMBOLS: the vocabulary chosen by message-vocab.
LEARNED_SYMBOLS = 16
MESSAGES = {
    "none": {"message_mode": "none", "communication_enabled": False},
    "hand": {"message_mode": "hand-coded"},
    "learned": {"message_mode": "learned", "symbol_count": LEARNED_SYMBOLS},
}
# QMIX settings tested against the first implementation (feed-forward; buffer 2000, exploration decays
# over 10k steps, target sync every 50 updates). A 20k buffer needs about 6 GB at map size 21 (request 12 GB).
QMIX_FF = {"recurrent": False, "batch_size": 32, "buffer_capacity": 2000}
QMIX_CLEAR = {**QMIX_FF, "keep_buffer": False}
QMIX_BUFFER = {"buffer_capacity": 20_000}
QMIX_EPSILON = {"epsilon_decay_steps": 150_000}
QMIX_TARGET = {"target_update_interval": 200}
STUDIES = {  # study -> arm -> (algorithm, environment options on top of SETTINGS[, curriculum])
    "cluster-study": {
        "nearest": ("mappo", {}),
        "view": ("mappo", {**META_MAP, "report_source": "view"}),
        "memory": ("mappo", {**META_MAP, "report_source": "memory"}),
        "view_critic": ("mappo_global", {**META_MAP, "report_source": "view", **GLOBAL_CRITIC}),
        "memory_critic": ("mappo_global", MEMORY_CRITIC),
    },
    "ippo-cluster-study": {
        "ippo_nearest": ("ippo", {}),
        "ippo_memory": ("ippo", {**META_MAP, "report_source": "memory"}),
    },
    "work-splitting": {
        "memory_critic": ("mappo_global", MEMORY_CRITIC, CURRICULUM_300K),
        "rebalanced": ("mappo_global", MEMORY_CRITIC, REBALANCED_300K),
    },
    "scout-search": {
        "memory_critic": HOUSES_CONTROL,
        "scouts_move": ("mappo_global", {**HOUSES, "scouts_always_move": True}, CURRICULUM_300K),
        "scouts_explore": ("mappo_global", {**HOUSES, "explore_weight": 0.1}, CURRICULUM_300K),
        "scouts_explore_move": (
            "mappo_global", {**HOUSES, "explore_weight": 0.1, "scouts_always_move": True},
            CURRICULUM_300K),
        "scouts_explore_high": ("mappo_global", {**HOUSES, "explore_weight": 0.3}, CURRICULUM_300K),
        "scouts_coverage": ("mappo_global", {**HOUSES, "scout_coverage_weight": 0.05}, CURRICULUM_300K),
        "scouts_explore_move_mid": (
            "mappo_global", {**HOUSES, "explore_weight": 0.2, "scouts_always_move": True},
            CURRICULUM_300K),
        "scouts_explore_move_high": ("mappo_global", SCOUT_BASE, CURRICULUM_300K),
    },
    "house-protection": {
        "memory_critic": HOUSES_CONTROL,  # The same run as scout-search's control (linked folder).
        "threat_reports": ("mappo_global", {**HOUSES, "threat_reports": True}, CURRICULUM_300K),
        # Round 2, on the chosen scout fix. "scouts" is scout-search's scouts_explore_move_high
        # (linked folders, not retrained).
        "scouts": ("mappo_global", SCOUT_BASE, CURRICULUM_300K),
        "scouts_threat": ("mappo_global", {**SCOUT_BASE, "threat_reports": True}, CURRICULUM_300K),
        "scouts_penalty": (
            "mappo_global", {**SCOUT_BASE, "building_loss_penalty": 50.0}, CURRICULUM_300K),
        "scouts_threat_penalty": (
            "mappo_global", {**SCOUT_BASE, "threat_reports": True, "building_loss_penalty": 50.0},
            CURRICULUM_300K),
    },
    "realistic-fire": {
        "memory_critic": ("mappo_global", {**HOUSES, **REALISTIC_FIRE}, CURRICULUM_300K),
        "scouts": ("mappo_global", {**SCOUT_BASE, **REALISTIC_FIRE}, CURRICULUM_300K),
        "scouts_threat": (
            "mappo_global", {**SCOUT_BASE, **REALISTIC_FIRE, "threat_reports": True}, CURRICULUM_300K),
        "scouts_penalty": (
            "mappo_global", {**SCOUT_BASE, **REALISTIC_FIRE, "building_loss_penalty": 50.0},
            CURRICULUM_300K),
        "scouts_threat_penalty": (
            "mappo_global",
            {**SCOUT_BASE, **REALISTIC_FIRE, "threat_reports": True, "building_loss_penalty": 50.0},
            CURRICULUM_300K),
    },
    "house-clearance": {
        "memory_critic": ("mappo_global", FINAL_SETUP, CURRICULUM_300K),
        "threat_reports": ("mappo_global", {**FINAL_SETUP, "threat_reports": True}, CURRICULUM_300K),
        "scouts_threat": (
            "mappo_global",
            {**FINAL_SETUP, "explore_weight": 0.3, "scouts_always_move": True, "threat_reports": True},
            CURRICULUM_300K),
    },
    "core-realistic": {
        "nearest": ("mappo", FINAL_ENV, CURRICULUM_300K),
        "memory": ("mappo", {**META_MAP, "report_source": "memory", **FINAL_ENV}, CURRICULUM_300K),
        "ippo_nearest": ("ippo", FINAL_ENV, CURRICULUM_300K),
        "ippo_memory": ("ippo", {**META_MAP, "report_source": "memory", **FINAL_ENV}, CURRICULUM_300K),
        # Same as house-clearance's control: its run folders are linked here, not retrained.
        "memory_critic": ("mappo_global", FINAL_SETUP, CURRICULUM_300K),
        # Clustering ablation: memory_critic with tile reports and targets instead of clusters
        # (trained before clustering was removed; the same as FINAL_SETUP since).
        "memory_tiles": ("mappo_global", FINAL_SETUP, CURRICULUM_300K),
        # QMIX on the same setup: memory reports, the mixer conditioned on the global state, the task
        # reward only, recurrent agent networks trained on whole episodes (the defaults; ~1.3 h per run).
        "qmix": ("qmix", FINAL_SETUP, CURRICULUM_300K),
        # Feed-forward agent networks (QMIX_FF: the first implementation's networks and batches) with the
        # buffer kept; then with a new buffer at every scenario change (the first implementation), and
        # training settings scaled to 300k-step runs, one at a time on top of that: none helped (4.20).
        "qmix_ff": ("qmix", {**FINAL_SETUP, "qmix": QMIX_FF}, CURRICULUM_300K),
        "qmix_clear": ("qmix", {**FINAL_SETUP, "qmix": QMIX_CLEAR}, CURRICULUM_300K),
        "qmix_buffer": ("qmix", {**FINAL_SETUP, "qmix": {**QMIX_CLEAR, **QMIX_BUFFER}}, CURRICULUM_300K),
        "qmix_epsilon": ("qmix", {**FINAL_SETUP, "qmix": {**QMIX_CLEAR, **QMIX_EPSILON}}, CURRICULUM_300K),
        "qmix_target": ("qmix", {**FINAL_SETUP, "qmix": {**QMIX_CLEAR, **QMIX_TARGET}}, CURRICULUM_300K),
    },
    "qmix-longer": {
        # Recurrent QMIX was still improving at 300k steps: both at 450k (about 2 h per run).
        "qmix": ("qmix", FINAL_SETUP, CURRICULUM_450K),
        "memory_critic": ("mappo_global", FINAL_SETUP, CURRICULUM_450K),
    },
    "no-clusters": {
        # The final setup after clustering was removed (tile reports and targets, no fire clusters
        # in the critic's state); compared with the clustered memory_critic runs at 300k and 450k.
        "memory_critic": ("mappo_global", FINAL_SETUP, CURRICULUM_350K),
    },
    "qmix-scouts": {
        # QMIX scouts idle and hug walls on the task reward alone (report notes 4.20). On the
        # no-clusters setup, with a retrained control: the scouts' search rewards added to the team
        # reward, or scouts that cannot stay put (the 4.16 option).
        "qmix": ("qmix", FINAL_SETUP, CURRICULUM_350K),
        "qmix_scout_reward": ("qmix", {**FINAL_SETUP, "qmix": {"scout_reward": True}}, CURRICULUM_350K),
        "qmix_scouts_move": ("qmix", {**FINAL_SETUP, "scouts_always_move": True}, CURRICULUM_350K),
    },
    "message-vocab": {
        # Learned messages: Adam's 5 symbols per scout, or 16 (more room to say where a fire is).
        # The hand-coded reference is no-clusters' memory_critic (same setup and budget).
        **{f"learned_{n}": ("mappo_global", {**FINAL_SETUP, "message_mode": "learned",
                                             "symbol_count": n}, CURRICULUM_350K)
           for n in (5, 16)},
    },
    "message-held": {
        # Learned messages that can say "fire near me" and outlast one step (see the docstring).
        "learned_16_held": ("mappo_global", {**FINAL_SETUP, **MESSAGES["learned"],
                                             "held_messages": True}, CURRICULUM_350K),
    },
    "message-held-variants": {
        # One change each from message-held's learned_16_held (the control), trained together:
        # two ablations of what held messages add, and pointing (reports.py).
        **{f"held_{name}": ("mappo_global", {**FINAL_SETUP, **MESSAGES["learned"],
                                             "held_messages": True, **change}, CURRICULUM_350K)
           for name, change in (
               ("no_position", {"sender_positions": False}),
               ("two_symbols", {"symbol_count": 2}),
               ("pointing", {"symbol_count": 10, "pointing": True}),
           )},
    },
    "communication": {
        # The final comparison: 3 algorithms x 3 message modes on FINAL_SETUP. IPPO ignores the
        # global state (its critics are local); MAPPO's critics and QMIX's mixer read it.
        **{f"{name}_{mode}": (algorithm, {**FINAL_SETUP, **MESSAGES[mode]}, CURRICULUM_350K)
           for name, algorithm in (("ippo", "ippo"), ("mappo", "mappo_global"), ("qmix", "qmix"))
           for mode in MESSAGES},
    },
}
CURRICULUM_STAGES = parse_curriculum(CURRICULUM)
STEPS = sum(stage.steps for stage in CURRICULUM_STAGES)
SCENARIOS = list(dict.fromkeys(stage.scenario for stage in CURRICULUM_STAGES))


def arm_spec(study: str, arm: str) -> tuple[str, dict, list, int]:
    """(algorithm, environment options, curriculum stages, step budget) of one arm."""
    algorithm, options, *curriculum = STUDIES[study][arm]
    stages = parse_curriculum(curriculum[0]) if curriculum else CURRICULUM_STAGES
    options = {k: v for k, v in options.items() if k != "qmix"}
    return algorithm, options, stages, sum(stage.steps for stage in stages)


def qmix_config(study: str, arm: str) -> QMIXConfig | None:
    """QMIX settings of a qmix arm (the ``"qmix"`` entry of its options), else None."""
    algorithm, options, *_ = STUDIES[study][arm]
    return QMIXConfig(**options.get("qmix", {})) if algorithm == "qmix" else None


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
        qmix=qmix_config(study, arm),
        **{**SETTINGS["env_config"], **options},  # An arm may override a base setting.
    )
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
