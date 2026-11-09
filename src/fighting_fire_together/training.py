"""Train one independent PPO policy per agent."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .evaluation import make_environment
from .policies import flatten_observation


class ActorCritic(nn.Module):
    def __init__(self, observation_size: int, action_count: int, hidden_size: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_size, action_count)
        self.critic = nn.Linear(hidden_size, 1)

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.shared(observation)
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


class IPPOPolicy:
    def __init__(self, checkpoint: str | Path):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.metadata = saved["metadata"]
        self.agent_keys = self.metadata["agent_keys"]
        self.scout_count = self.metadata["scouts"]
        self.models = [
            ActorCritic(size, actions, self.metadata["hidden_size"])
            for size, actions in zip(
                self.metadata["observation_sizes"], self.metadata["action_counts"]
            )
        ]
        for model, state in zip(self.models, saved["agents"]):
            model.load_state_dict(state)
            model.eval()

    @torch.no_grad()
    def act(self, observations: dict[str, Any], action_space: Any, env: Any) -> dict[str, Any]:
        moves = {}
        for key, model in zip(self.agent_keys, self.models):
            logits, _ = model(
                torch.as_tensor(flatten_observation(observations[key]), dtype=torch.float32)
            )
            moves[key] = int(logits.argmax().item())
        if self.scout_count:
            return {
                "moves": moves,
                "messages": {str(i): 0 for i in range(self.scout_count)},
            }
        return moves


def _advantages(rollout: dict[str, list[Any]]) -> tuple[torch.Tensor, torch.Tensor]:
    gamma, gae_lambda = 0.99, 0.95
    advantage = 0.0
    results = [0.0] * len(rollout["rewards"])
    for i in reversed(range(len(results))):
        bootstrap = 0.0 if rollout["terminated"][i] else 1.0
        delta = (
            rollout["rewards"][i]
            + gamma * rollout["next_values"][i] * bootstrap
            - rollout["values"][i]
        )
        continuation = 0.0 if rollout["done"][i] else 1.0
        advantage = delta + gamma * gae_lambda * continuation * advantage
        results[i] = advantage
    values = torch.tensor(rollout["values"], dtype=torch.float32)
    advantages = torch.tensor(results, dtype=torch.float32)
    return advantages, advantages + values


def _update(model: ActorCritic, optimizer: torch.optim.Optimizer, rollout: dict[str, list[Any]]) -> None:
    observations = torch.as_tensor(np.stack(rollout["observations"]), dtype=torch.float32)
    actions = torch.tensor(rollout["actions"], dtype=torch.int64)
    old_log_probs = torch.tensor(rollout["log_probs"], dtype=torch.float32)
    advantages, returns = _advantages(rollout)
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

    for _ in range(4):
        logits, values = model(observations)
        distribution = Categorical(logits=logits)
        ratio = torch.exp(distribution.log_prob(actions) - old_log_probs)
        clipped = ratio.clamp(0.8, 1.2) * advantages
        policy_loss = -torch.minimum(ratio * advantages, clipped).mean()
        value_loss = nn.functional.mse_loss(values, returns)
        loss = policy_loss + 0.5 * value_loss - 0.01 * distribution.entropy().mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()


def train(args: argparse.Namespace) -> Path:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    env = make_environment(args)
    started = time.perf_counter()
    try:
        observations, _ = env.reset(seed=args.seed)
        agent_keys = list(observations)
        move_spaces = env.action_space["moves"] if args.environment == "modified" else env.action_space
        models, optimizers = [], []
        action_counts = []
        for key in agent_keys:
            model = ActorCritic(
                flatten_observation(observations[key]).size,
                move_spaces[key].n,
                args.hidden_size,
            )
            models.append(model)
            optimizers.append(torch.optim.Adam(model.parameters(), lr=3e-4))
            action_counts.append(int(move_spaces[key].n))

        episodes = []
        total_steps = 0
        episode_index = 0
        while total_steps < args.timesteps:
            seed = args.seed + episode_index
            observations, _ = env.reset(seed=seed)
            rollouts = [
                {key: [] for key in (
                    "observations", "actions", "log_probs", "values", "rewards",
                    "next_values", "terminated", "done",
                )}
                for _ in agent_keys
            ]
            episode_reward = 0.0
            terminated = truncated = False

            while not (terminated or truncated):
                moves, selected = {}, []
                for model, key in zip(models, agent_keys):
                    vector = torch.as_tensor(
                        flatten_observation(observations[key]), dtype=torch.float32
                    )
                    with torch.no_grad():
                        logits, value = model(vector)
                        distribution = Categorical(logits=logits)
                        action = distribution.sample()
                    moves[key] = int(action)
                    selected.append((vector.numpy(), int(action), float(distribution.log_prob(action)), float(value)))

                action = (
                    {"moves": moves, "messages": {str(i): 0 for i in range(args.scouts)}}
                    if args.environment == "modified"
                    else moves
                )
                next_observations, rewards, terminated, truncated, info = env.step(action)
                episode_reward += float(rewards["0"])
                done = terminated or truncated

                for i, key in enumerate(agent_keys):
                    next_vector = torch.as_tensor(
                        flatten_observation(next_observations[key]), dtype=torch.float32
                    )
                    with torch.no_grad():
                        _, next_value = models[i](next_vector)
                    state, chosen, log_prob, value = selected[i]
                    rollout = rollouts[i]
                    rollout["observations"].append(state)
                    rollout["actions"].append(chosen)
                    rollout["log_probs"].append(log_prob)
                    rollout["values"].append(value)
                    rollout["rewards"].append(float(rewards[key]))
                    rollout["next_values"].append(float(next_value))
                    rollout["terminated"].append(bool(terminated))
                    rollout["done"].append(bool(done))
                observations = next_observations
                total_steps += 1

            for model, optimizer, rollout in zip(models, optimizers, rollouts):
                _update(model, optimizer, rollout)
            episodes.append(
                {
                    "seed": seed,
                    "reward": episode_reward,
                    "steps": int(env.unwrapped.step_count),
                    "forest_saved": (
                        int(info["0"]["forest_saved"])
                        if info["0"].get("forest_saved") is not None
                        else None
                    ),
                    "buildings_saved": (
                        int(info["0"]["buildings_saved"])
                        if info["0"].get("buildings_saved") is not None
                        else None
                    ),
                }
            )
            episode_index += 1

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = output.with_suffix(".pt")
        metadata = {
            "environment": args.environment,
            "seed": args.seed,
            "settings": {
                "size": args.size,
                "max_steps": args.max_steps,
                "alpha": args.alpha,
                "beta": args.beta,
                "agents": args.agents if args.environment == "upstream" else args.scouts + args.extinguishers,
                "scouts": args.scouts if args.environment == "modified" else None,
                "extinguishers": args.extinguishers if args.environment == "modified" else None,
                "communication": False if args.environment == "modified" else None,
                "timesteps_requested": args.timesteps,
            },
            "hidden_size": args.hidden_size,
            "scouts": args.scouts if args.environment == "modified" else 0,
            "agent_keys": agent_keys,
            "observation_sizes": [len(rollout["observations"][0]) for rollout in rollouts],
            "action_counts": action_counts,
        }
        torch.save(
            {"metadata": metadata, "agents": [model.state_dict() for model in models]},
            checkpoint,
        )
        output.write_text(
            json.dumps(
                {
                    **metadata,
                    "timesteps": total_steps,
                    "elapsed_seconds": time.perf_counter() - started,
                    "episodes": episodes,
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        print(f"Saved checkpoint to {checkpoint} and log to {output}")
        return checkpoint
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", choices=("upstream", "modified"), default="upstream")
    parser.add_argument("--timesteps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=17)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--alpha", type=float, default=0.15)
    parser.add_argument("--beta", type=float, default=0.99)
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--scouts", type=int, default=1)
    parser.add_argument("--extinguishers", type=int, default=3)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--output", default="outputs/ippo.json")
    args = parser.parse_args()
    if args.timesteps < 1:
        parser.error("--timesteps must be positive")
    train(args)


if __name__ == "__main__":
    main()
