"""Command line: ``python -m fighting_fire_together {train,evaluate,report} ...``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .curriculum import Stage, parse_curriculum, parse_scenario
from .env import FIRE_STAGES
from .evaluation import run_episodes, summarize
from .paths import run_directory
from .policies import LearnedPolicy, OraclePolicy, QMIXPolicy, RandomPolicy
from .qmix import QMIXConfig
from .reports import MESSAGE_MODES
from .training import ALGORITHMS, load_checkpoint, train


def add_environment_arguments(parser: argparse.ArgumentParser) -> None:
    env = parser.add_argument_group("environment")
    env.add_argument("--size", type=int, default=17)
    env.add_argument("--max-steps", type=int, default=100)
    env.add_argument("--alpha", type=float, help="Fire spread rate (default 0.06)")
    env.add_argument("--scouts", type=int, default=2)
    env.add_argument("--extinguishers", type=int, default=3)
    env.add_argument("--scout-view-radius", type=int, default=4)
    env.add_argument("--extinguisher-view-radius", type=int, default=2)
    env.add_argument("--reignition-cooldown", type=int, help="Steps a suppressed tile is protected")
    communication = env.add_mutually_exclusive_group()
    communication.add_argument("--no-communication", action="store_true")
    communication.add_argument(
        "--message-mode", choices=MESSAGE_MODES,
        help="Meta-map with memory reports and a global state: no messages, hand-coded fire "
        "tiles, or learned symbols",
    )
    communication.add_argument(
        "--learned-messages", dest="message_mode", action="store_const",
        const="learned", help="Same as --message-mode learned",
    )
    env.add_argument("--symbol-count", type=int, default=5, help="Symbols per scout (learned)")
    env.add_argument("--random-spawn", action="store_true", help="Random start tiles per episode")
    env.add_argument(
        "--share-positions",
        action="store_true",
        help="Extinguishers broadcast positions; each sees how many teammates are closer per report",
    )
    shaping = parser.add_argument_group("reward shaping (0 disables a term)")
    shaping.add_argument("--coverage-weight", type=float, default=0.0, help="Extinguishers")
    shaping.add_argument("--explore-weight", type=float, default=0.0, help="Scouts, per stale cell")
    shaping.add_argument("--spot-weight", type=float, default=0.0, help="Scouts, per new fire")
    shaping.add_argument("--stale-after", type=int, default=20, help="Steps until a cell is stale")
    shaping.add_argument(
        "--scout-coverage-weight", type=float, default=0.0, help="Scouts: coverage of stale cells"
    )
    shaping.add_argument(
        "--agent-coverage",
        action="store_true",
        help="Extinguishers: each gets its own difference coverage reward instead of the team's",
    )


def environment_config(args: argparse.Namespace) -> dict:
    config = {
        "size": args.size,
        "max_steps": args.max_steps,
        "scout_count": args.scouts,
        "extinguisher_count": args.extinguishers,
        "scout_view_radius": args.scout_view_radius,
        "extinguisher_view_radius": args.extinguisher_view_radius,
        "reignition_cooldown": args.reignition_cooldown,
        "communication_enabled": not args.no_communication,
        "coverage_weight": args.coverage_weight,
        "explore_weight": args.explore_weight,
        "spot_weight": args.spot_weight,
        "stale_after": args.stale_after,
        "scout_coverage_weight": args.scout_coverage_weight,
        "random_spawn": args.random_spawn,
        "agent_coverage": args.agent_coverage,
        "share_positions": args.share_positions,
    }
    if args.message_mode is not None:
        config.update(variant="meta_map", report_source="memory", message_mode=args.message_mode,
                      communication_enabled=args.message_mode != "none", global_critic_state=True)
        if args.message_mode == "learned":
            config["symbol_count"] = args.symbol_count
    if args.alpha is not None:
        config["alpha"] = args.alpha
    return config


def run_train(args: argparse.Namespace) -> None:
    curriculum = (
        parse_curriculum(args.curriculum)
        if args.curriculum
        else [Stage(args.fire_stage, None, args.steps)]
    )
    run_name = f"{args.algorithm}_seed{args.seed}"
    if args.message_mode is not None:
        run_name += f"_messages_{args.message_mode}"
    train(
        args.algorithm,
        curriculum=curriculum,
        output=args.output
        or run_directory(run_name, sum(s.steps for s in curriculum)),
        rollout_steps=args.rollout_steps,
        seed=args.seed,
        eval_episodes=args.eval_episodes,
        eval_seed=args.eval_seed,
        eval_every=args.eval_every,
        replay=args.replay,
        qmix=QMIXConfig() if args.algorithm == "qmix" else None,
        **environment_config(args),
    )


def run_evaluate(args: argparse.Namespace) -> None:
    if args.checkpoint:
        learner, saved = load_checkpoint(args.checkpoint)
        env_config = saved["env_config"]
        if "curriculum" in saved.keys():
            default_scenarios = [Stage(*stage).scenario for stage in saved["curriculum"]]
        else:
            default_scenarios = [(env_config.get("fire_stage"), env_config.get("alpha"))]
    elif args.policy == "learned":
        raise SystemExit("--policy learned needs --checkpoint")
    else:
        env_config = {**environment_config(args), "fire_stage": "1"}
        default_scenarios = [(stage, args.alpha) for stage in FIRE_STAGES]
    scenarios = (
        [parse_scenario(text) for text in args.scenarios.split(",")]
        if args.scenarios
        else list(dict.fromkeys(default_scenarios))
    )
    if args.policy == "random":
        policy = RandomPolicy()
    elif args.policy == "oracle":
        policy = OraclePolicy()
    elif saved["algorithm"] == "qmix":
        if args.sample_actions:
            raise SystemExit("--sample-actions is not supported for QMIX")

        policy = QMIXPolicy(learner)
    else:
        policy = LearnedPolicy(learner, deterministic=not args.sample_actions)

    recorder = None
    if args.video:
        from .video import GifRecorder

        name = saved["algorithm"] if args.policy == "learned" else args.policy
        recorder = GifRecorder(args.video, title=name.upper())
    report = {}
    for scenario in scenarios:
        records = run_episodes(
            policy, env_config, scenario, episodes=args.episodes, seed=args.eval_seed,
            human=args.human, recorder=recorder,
        )
        label = records[0]["scenario"]
        report[label] = {"summary": summarize(records)}
        if args.details:
            report[label]["episodes"] = records
    print(json.dumps(report, indent=2))
    if recorder:
        print(f"Saved {len(recorder.paths)} GIFs to {args.video}", file=sys.stderr)


def run_report(args: argparse.Namespace) -> None:
    from .report import evaluation_table, load_log, plot_training

    log = load_log(args.run)
    print(evaluation_table(log))
    if not args.no_plot:
        run = Path(args.run)
        figure = plot_training(log, (run if run.is_dir() else run.parent) / "training.png",
                               window=args.window)
        print(f"\nSaved {figure}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fighting_fire_together")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train IPPO or MAPPO")
    train_parser.add_argument("--algorithm", choices=sorted(set(ALGORITHMS) | {"qmix"}), required=True)
    budget = train_parser.add_mutually_exclusive_group()
    budget.add_argument(
        "--curriculum", help='Stages <stage>[@alpha]:<steps>, e.g. "1@0.03:20000,2@0.05:20000"'
    )
    budget.add_argument("--fire-stage", choices=FIRE_STAGES, help="Single scenario (with --steps)")
    train_parser.add_argument("--steps", type=int, default=10000, help="Budget without curriculum")
    train_parser.add_argument("--rollout-steps", type=int, default=256)
    train_parser.add_argument("--seed", type=int, default=7)
    train_parser.add_argument(
        "--output", help="Default: outputs/runs/<budget>/<algorithm>_seed<seed> (see paths.py)"
    )
    train_parser.add_argument("--eval-episodes", type=int, default=20, help="Per scenario")
    train_parser.add_argument("--eval-seed", type=int, default=10000)
    train_parser.add_argument("--eval-every", type=int, help="Also evaluate every N steps")
    train_parser.add_argument(
        "--replay", type=float, default=0.0,
        help="Fraction of later-stage episodes that replay an earlier stage, e.g. 0.3",
    )
    add_environment_arguments(train_parser)
    train_parser.set_defaults(handler=run_train)

    eval_parser = commands.add_parser(
        "evaluate",
        help="Score a checkpoint, random movement, or the oracle on fixed seeds",
        description="With --checkpoint, the checkpoint's environment is used and the "
        "environment options are ignored.",
    )
    eval_parser.add_argument("--checkpoint", help="model.pt from training")
    eval_parser.add_argument(
        "--policy",
        choices=("learned", "random", "oracle"),
        default="learned",
        help="oracle: privileged full-view extinguishers (a best-response reference)",
    )
    eval_parser.add_argument(
        "--scenarios",
        help='Comma-separated <stage>[@alpha]; default: the checkpoint curriculum, else all stages',
    )
    eval_parser.add_argument("--episodes", type=int, default=20, help="Per scenario")
    eval_parser.add_argument("--eval-seed", type=int, default=10000)
    eval_parser.add_argument("--details", action="store_true", help="Include every episode")
    eval_parser.add_argument(
        "--sample-actions", action="store_true",
        help="Learned policy samples actions as in training (default: most likely action)",
    )
    eval_parser.add_argument("--human", action="store_true", help="Show the grid while playing")
    eval_parser.add_argument("--video", metavar="DIR", help="Save every episode as a GIF in DIR")
    add_environment_arguments(eval_parser)
    eval_parser.set_defaults(handler=run_evaluate)

    report_parser = commands.add_parser(
        "report", help="Print a run's evaluations as a Markdown table and save training.png"
    )
    report_parser.add_argument("run", help="Run directory (or its training.json)")
    report_parser.add_argument("--window", type=int, default=20, help="Episodes per moving mean")
    report_parser.add_argument("--no-plot", action="store_true", help="Table only")
    report_parser.set_defaults(handler=run_report)

    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
