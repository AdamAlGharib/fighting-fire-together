"""Evaluate random, greedy, or trained IPPO baselines."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any
import time

import gymnasium as gym
import numpy as np

from .baseline import make_upstream_baseline
from .env import FightingFireTogetherEnv
from .policies import GreedyPolicy, RandomPolicy


def make_environment(args: argparse.Namespace) -> gym.Env:
    render_options = {"render_mode": "human"} if getattr(args, "render", False) else {}
    if args.environment == "upstream":
        positions = [(1, 1), (args.size - 2, args.size - 2)]
        positions.extend(
            (x, y)
            for y in range(1, args.size - 1)
            for x in range(1, args.size - 1)
            if (x, y) not in positions
        )
        return make_upstream_baseline(
            size=args.size,
            max_steps=args.max_steps,
            alpha=args.alpha,
            beta=args.beta,
            num_agents=args.agents,
            agent_start_positions=tuple(positions[: args.agents]),
            cooperative_reward=True,
            **render_options,
        )
    return FightingFireTogetherEnv(
        size=args.size,
        max_steps=args.max_steps,
        alpha=args.alpha,
        beta=args.beta,
        scout_count=args.scouts,
        extinguisher_count=args.extinguishers,
        communication_enabled=getattr(args, "communication", False),
        **render_options,
    )


def run_episode(env: gym.Env, policy: Any, seed: int, render: bool = False) -> dict[str, Any]:
    # The upstream environment uses process-global RNGs for movement and fire spread.
    np_state, random_state = np.random.get_state(), random.getstate()
    np.random.seed(seed)
    random.seed(seed)
    try:
        observations, _ = env.reset(seed=seed)
        if render: env.render()
        env.action_space.seed(seed)
        reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = policy.act(observations, env.action_space, env)
            observations, rewards, terminated, truncated, info = env.step(action)
            if render:
                env.render()
                time.sleep(0.05)
            reward += float(rewards["0"])

        trees = [
            obj for obj in env.unwrapped.helper_grid.grid
            if obj is not None and obj.type == "tree"
        ]
        info = info.get("0", info)
        if render:
            input("Episode finished. Press Enter in the terminal to close the grid: ")
        return {
            "seed": seed,
            "reward": reward,
            "forest_saved": info.get("forest_saved", sum(tree.state == 0 for tree in trees)),
            "burnt_trees": info.get("burnt_trees", sum(tree.state == 2 for tree in trees)),
            "buildings_saved": info.get("buildings_saved"),
            "containment_steps": env.unwrapped.step_count if terminated else None,
            "steps": env.unwrapped.step_count,
        }
    finally:
        np.random.set_state(np_state)
        random.setstate(random_state)
        # Upstream inherits Gymnasium's no-op close(), so close its figure explicitly.
        if render:
            window = getattr(env.unwrapped, "window", None)
            if window is not None:
                from matplotlib import pyplot as plt

                plt.close(window.fig)
                env.unwrapped.window = None


def evaluate(args: argparse.Namespace) -> Path:
    if args.episodes < 1:
        raise ValueError("episodes must be positive")
    seeds = args.seeds if args.seeds else list(range(args.episodes))
    if args.policy == "ippo":
        if not args.checkpoint:
            raise ValueError("an IPPO checkpoint is required")
        from .training import IPPOPolicy

        policy_factory = lambda seed: IPPOPolicy(args.checkpoint)
    elif args.policy == "random":
        policy_factory = lambda seed: RandomPolicy()
    elif args.policy == "greedy":
        policy_factory = lambda seed: GreedyPolicy(seed)
    else:
        raise ValueError(f"Unknown policy: {args.policy}")

    episodes = []
    for seed in seeds:
        env = make_environment(args)
        try:
            episodes.append(run_episode(env, policy_factory(seed), seed, render=getattr(args, "render", False)))
        finally:
            env.close()

    result = {
        "environment": args.environment,
        "policy": args.policy,
        "settings": {
            "size": args.size,
            "max_steps": args.max_steps,
            "alpha": args.alpha,
            "beta": args.beta,
            "agents": args.agents if args.environment == "upstream" else None,
            "scouts": args.scouts if args.environment == "modified" else None,
            "extinguishers": args.extinguishers if args.environment == "modified" else None,
            "communication": args.communication if args.environment == "modified" else None,
            "seeds": seeds,
        },
        "episodes": episodes,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", choices=("upstream", "modified"), default="upstream")
    parser.add_argument("--policy", choices=("random", "greedy", "ippo"), default="random")
    parser.add_argument("--checkpoint")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=17)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--beta", type=float, default=0.99)
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--scouts", type=int, default=1)
    parser.add_argument("--extinguishers", type=int, default=3)
    parser.add_argument("--communication", action="store_true")
    parser.add_argument("--output", default="outputs/evaluation.json")
    parser.add_argument("--render", action="store_true", help="Display the wildfire grid during evaluation")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
