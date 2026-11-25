"""MAPPO agent file: Individual actors as agents with one centralized critic to monitor the team as a whole."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .env import FIRE_STAGES, FightingFireTogetherEnv


class Actor(nn.Module):
    """One agent's features."""

    def __init__(self, observation_size: int, action_count: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_size, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, action_count),
        )

    def forward(self, observation):
        logits = self.network(observation)
        return Categorical(logits=logits)

class CentralizedCritic(nn.Module):
    """Centralized critic's features."""

    def __init__(self, state_size: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_size, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, state):
        return self.network(state).squeeze(-1)

def seed_everything(seed):
    # Upstream wildfire currently uses global RNGs as well as Gym's RNG.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def inputs(env, observations):    
    scale = env.upstream.grid_size - 1
    result = {}
    for key, obs in observations.items():
        messages = obs["messages"].astype(np.float32).copy()
        messages[:, 1:] /= scale
        position = np.asarray(env.upstream.agents[int(key)].pos, dtype=np.float32) / scale
        result[key] = torch.from_numpy(
            np.concatenate(
                [
                    obs["map"],
                    obs["buildings"].astype(np.float32),
                    messages.ravel(),
                    position,
                ]
            ).astype(np.float32)
        )
    return result


def build_critic_input(states):
    ordered_observations = [states[key] for key in sorted(states, key=int)]
    combined = torch.cat(ordered_observations)
    return combined


def advantages(rewards, values, next_values, terminated, episode_ends, gamma=0.99, lam=0.95):
    """GAE: bootstrap timeouts, but never carry advantages across episode resets."""
    advantage = torch.zeros_like(rewards)
    carry = torch.zeros((), dtype=rewards.dtype)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (1 - terminated[t]) * next_values[t] - values[t]
        carry = delta + gamma * lam * (1 - episode_ends[t]) * carry
        advantage[t] = carry
    return advantage, advantage + values


def update(actors, critic, actor_optimizers, critic_optimizer, rollout, epochs=4, minibatch_size=64):
    critic_states = torch.stack([t["critic_state"] for t in rollout])
    old_values = torch.stack([t["old_value"] for t in rollout])
    rewards = torch.stack([t["reward"] for t in rollout])
    next_values = torch.stack([t["next_value"] for t in rollout])
    terms = torch.stack([t["terminated"] for t in rollout])
    ends = torch.stack([t["episode_end"] for t in rollout])

    agent_keys = rollout[0]["states"].keys()
    states = {
        key: torch.stack([t["states"][key] for t in rollout])
        for key in agent_keys
    }
    actions = {
        key: torch.stack([t["actions"][key] for t in rollout])
        for key in agent_keys
    }
    old_log_probs = {
        key: torch.stack([t["old_log_probs"][key] for t in rollout])
        for key in agent_keys
    }

    advantage, returns = advantages(rewards, old_values, next_values, terms, ends)
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    actor_stats = {key: [] for key in actors}
    critic_stats = []
    for _ in range(epochs):
        for indices in torch.randperm(len(rollout)).split(minibatch_size):
            for key, actor in actors.items():
                distribution = actor(states[key][indices])

                new_log_probs = distribution.log_prob(actions[key][indices])
                ratio = (new_log_probs - old_log_probs[key][indices]).exp()

                surrogate = ratio * advantage[indices]
                clipped = ratio.clamp(0.8, 1.2) * advantage[indices]
                actor_loss = -torch.minimum(surrogate, clipped).mean()

                entropy = distribution.entropy().mean()
                loss = actor_loss - 0.01 * entropy

                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite MAPPO actor loss for agent {key}")

                optimizer = actor_optimizers[key]
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                optimizer.step()

                actor_stats[key].append([actor_loss.item(), entropy.item()])

            values = critic(critic_states[indices])
            critic_loss = (values - returns[indices]).square().mean()
            loss = 0.5 * critic_loss

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite MAPPO critic loss")

            critic_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            critic_optimizer.step()
            
            
            critic_stats.append(critic_loss.item())
    return {
                "actors": {
                    key: dict(
                        zip(
                            ("actor_loss", "entropy"),
                            np.mean(records, axis = 0).tolist(),
                        )
                    )
                    for key, records in actor_stats.items()

                },
                "critic_loss": float(np.mean(critic_stats)),
    }


def make_actors_and_critic(env, states):
    return {
        key: Actor(len(state), env.action_space["moves"][key].n)
        for key, state in states.items()
    }, CentralizedCritic(len(build_critic_input(states)))


def train(total_steps=10000, rollout_steps=256, seed=7, output="outputs/mappo", **env_config):
    if total_steps < 1 or rollout_steps < 2:
        raise ValueError("total_steps must be positive and rollout_steps at least two")
    seed_everything(seed)
    torch.set_num_threads(1)
    env = FightingFireTogetherEnv(**env_config)
    try:
        observations, _ = env.reset(seed=seed)
        states = inputs(env, observations)
        actors, critic = make_actors_and_critic(env, states)
        actor_optimizers = {
            key: torch.optim.Adam(actor.parameters(), lr=3e-4) for key, actor in actors.items()
        }
        critic_optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
        episodes, updates = [], []
        episode_reward, episode_steps, episode_index, step = 0.0, 0, 0, 0
        while step < total_steps:
            rollout = []
            for _ in range(min(rollout_steps, total_steps - step)):
                with torch.no_grad():
                    predictions = {key: actor(states[key]) for key, actor in actors.items()}
                    actions = {key: dist.sample() for key, dist in predictions.items()}
                    log_probs = {
                        key: predictions[key].log_prob(action) for key, action in actions.items()
                    }
                    built_critic_input = build_critic_input(states)
                    critic_value_tuple = (built_critic_input, critic(built_critic_input))
                joint_action = {"moves": {key: action.item() for key, action in actions.items()}}
                if env.communication_enabled:
                    joint_action["messages"] = env.hand_coded_messages()
                observations, rewards, terminated, truncated, infos = env.step(joint_action)
                next_states = inputs(env, observations)
                ended = bool(terminated or truncated)
                with torch.no_grad():
                    critic_next_states_value = critic(build_critic_input(next_states))
                    rollout.append(
                        {
                            "states": states,
                            "critic_state": critic_value_tuple[0],
                            "actions": actions,
                            "old_log_probs": log_probs,
                            "old_value": critic_value_tuple[1],
                            "reward": torch.tensor(rewards["0"]),
                            "next_value": critic_next_states_value,
                            "terminated": torch.tensor(float(terminated)),
                            "episode_end": torch.tensor(float(ended))
                        }
                    )
                episode_reward += rewards["0"]  # Shared team reward counted once.
                episode_steps += 1
                step += 1
                states = next_states
                if ended:
                    metrics = infos["0"]
                    episodes.append(
                        {
                            "seed": seed + episode_index,
                            "reward": episode_reward,
                            "steps": episode_steps,
                            "forest_saved": metrics["forest_saved"],
                            "buildings_saved": metrics["buildings_saved"],
                        }
                    )
                    episode_index += 1
                    observations, _ = env.reset(seed=seed + episode_index)
                    states = inputs(env, observations)
                    episode_reward, episode_steps = 0.0, 0
            stats = update(actors, critic, actor_optimizers, critic_optimizer, rollout)
            updates.append({"step": step, **stats})
            print(
                f"MAPPO: {step}/{total_steps} environment steps, {len(episodes)} episodes",
                flush=True,
            )
        path = Path(output)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "actors": {key: actor.state_dict() for key, actor in actors.items()},
                "critic": critic.state_dict(),
                "critic_state_size": len(build_critic_input(states)),
                "env_config": env_config,
                "observation_sizes": {k: len(v) for k, v in states.items()},
                "steps": step,
                "seed": seed,
                "protocol": "global_fire_coordinates_v1",
                "algorithm": "MAPPO"
            },
            path / "model.pt",
        )
        (path / "training.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "steps": step,
                    "env_config": env_config,
                    "episodes": episodes,
                    "updates": updates,
                    "hyperparameters": {
                        "gamma": 0.99,
                        "gae_lambda": 0.95,
                        "learning_rate": 3e-4,
                        "clip": 0.2,
                        "epochs": 4,
                        "minibatch_size": 64,
                        "rollout_steps": rollout_steps,
                    },
                },
                indent=2,
            )
        )
        return actors, episodes
    finally:
        env.close()


def evaluate(checkpoint, episodes=10, seed=10000, random_policy=False, human=False):
    """Evaluate a saved policy or random movement in the same environment/seed list."""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)

    env_config = dict(saved["env_config"])
    if human:
        env_config["render_mode"] = "human"

    env = FightingFireTogetherEnv(**env_config)

    records = []
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            seed_everything(episode_seed)
            obs, _ = env.reset(seed=episode_seed)
            if human:
                env.render()
            env.action_space.seed(episode_seed)
            states = inputs(env, obs)
            if episode == 0:
                actors = {
                    key: Actor(len(state), env.action_space["moves"][key].n)
                    for key, state in states.items()
                }
                for key, actor in actors.items():
                    actor.load_state_dict(saved["actors"][key])
                    actor.eval()
            reward_sum = 0.0
            while True:
                with torch.no_grad():
                    moves = (
                        env.action_space["moves"].sample()
                        if random_policy
                        else {
                            key: actor(states[key]).logits.argmax().item()
                            for key, actor in actors.items()
                        }
                    )
                action = {"moves": moves}
                if env.communication_enabled:
                    action["messages"] = env.hand_coded_messages()
                obs, rewards, terminated, truncated, infos = env.step(action)
                if human:
                    env.render()
                reward_sum += rewards["0"]
                states = inputs(env, obs)
                if terminated or truncated:
                    info = infos["0"]
                    records.append(
                        {
                            "seed": episode_seed,
                            "reward": reward_sum,
                            "forest_saved": info["forest_saved"],
                            "buildings_saved": info["buildings_saved"],
                            "steps": info["steps"],
                        }
                    )
                    break
        return records
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=17)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument(
        "--fire-stage", choices=FIRE_STAGES, help="Set the initial fire layout for training"
    )
    parser.add_argument(
        "--reignition-cooldown", type=int, help="Number of steps suppressed tiles cannot reignite"
    )
    parser.add_argument("--no-communication", action="store_true")
    parser.add_argument("--output", default="outputs/mappo")
    parser.add_argument("--evaluate", help="Path to a saved model.pt")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--random-policy", action="store_true")
    parser.add_argument("--human", action="store_true", help="Show the human readable grid-based environment while evaluating")
    args = parser.parse_args()
    if args.evaluate:
        records = evaluate(args.evaluate, args.episodes, args.seed, args.random_policy, human=args.human)
        print(json.dumps(records, indent=2))
    else:
        train(
            args.steps,
            args.rollout_steps,
            args.seed,
            args.output,
            fire_stage=args.fire_stage,
            reignition_cooldown=args.reignition_cooldown,
            size=args.size,
            max_steps=args.max_steps,
            communication_enabled=not args.no_communication,
        )


if __name__ == "__main__":
    main()