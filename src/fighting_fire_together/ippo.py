"""Independent PPO with shared actor/critic features within each agent's model."""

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


class ActorCritic(nn.Module):
    """One agent's shared features, movement actor, and local value critic."""

    def __init__(self, observation_size: int, action_count: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(observation_size, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
        )
        self.actor = nn.Linear(64, action_count)
        self.critic = nn.Linear(64, 1)

    def forward(self, observation):
        features = self.shared(observation)
        return Categorical(logits=self.actor(features)), self.critic(features).squeeze(-1)


def seed_everything(seed):
    # Upstream wildfire currently uses global RNGs as well as Gym's RNG.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def inputs(env, observations):
    """Flatten local observations plus own position; never expose scout positions.

    Own position is a temporary adapter until the environment supplies it as an
    observation field. Received messages are [has_target, global_x, global_y].
    """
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


def advantages(rewards, values, next_values, terminated, episode_ends, gamma=0.99, lam=0.95):
    """GAE: bootstrap timeouts, but never carry advantages across episode resets."""
    advantage = torch.zeros_like(rewards)
    carry = torch.zeros((), dtype=rewards.dtype)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (1 - terminated[t]) * next_values[t] - values[t]
        carry = delta + gamma * lam * (1 - episode_ends[t]) * carry
        advantage[t] = carry
    return advantage, advantage + values


def update(model, optimizer, batch, epochs=4, minibatch_size=64):
    states, actions, old_log_probs, old_values, rewards, next_values, terms, ends = (
        torch.stack(items) for items in zip(*batch, strict=True)
    )
    advantage, returns = advantages(rewards, old_values, next_values, terms, ends)
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    stats = []
    for _ in range(epochs):
        for indices in torch.randperm(len(batch)).split(minibatch_size):
            distribution, values = model(states[indices])
            ratio = (distribution.log_prob(actions[indices]) - old_log_probs[indices]).exp()
            surrogate = ratio * advantage[indices]
            clipped = ratio.clamp(0.8, 1.2) * advantage[indices]
            actor_loss = -torch.minimum(surrogate, clipped).mean()
            critic_loss = (values - returns[indices]).square().mean()
            entropy = distribution.entropy().mean()
            loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite IPPO loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            stats.append([actor_loss.item(), critic_loss.item(), entropy.item()])
    return dict(zip(("actor_loss", "critic_loss", "entropy"), np.mean(stats, axis=0).tolist()))


def make_models(env, states):
    return {
        key: ActorCritic(len(state), env.action_space["moves"][key].n)
        for key, state in states.items()
    }


def train(total_steps=10000, rollout_steps=256, seed=7, output="outputs/ippo", **env_config):
    if total_steps < 1 or rollout_steps < 2:
        raise ValueError("total_steps must be positive and rollout_steps at least two")
    seed_everything(seed)
    torch.set_num_threads(1)
    env = FightingFireTogetherEnv(**env_config)
    try:
        observations, _ = env.reset(seed=seed)
        states = inputs(env, observations)
        models = make_models(env, states)
        optimizers = {
            key: torch.optim.Adam(model.parameters(), lr=3e-4) for key, model in models.items()
        }
        episodes, updates = [], []
        episode_reward, episode_steps, episode_index, step = 0.0, 0, 0, 0
        while step < total_steps:
            batches = {key: [] for key in models}
            for _ in range(min(rollout_steps, total_steps - step)):
                with torch.no_grad():
                    predictions = {key: model(states[key]) for key, model in models.items()}
                    actions = {key: dist.sample() for key, (dist, _) in predictions.items()}
                    log_probs = {
                        key: predictions[key][0].log_prob(action) for key, action in actions.items()
                    }
                joint_action = {"moves": {key: action.item() for key, action in actions.items()}}
                if env.communication_enabled:
                    joint_action["messages"] = env.hand_coded_messages()
                observations, rewards, terminated, truncated, infos = env.step(joint_action)
                next_states = inputs(env, observations)
                ended = bool(terminated or truncated)
                with torch.no_grad():
                    for key, model in models.items():
                        batches[key].append(
                            (
                                states[key],
                                actions[key],
                                log_probs[key],
                                predictions[key][1],
                                torch.tensor(rewards[key]),
                                model(next_states[key])[1],
                                torch.tensor(float(terminated)),
                                torch.tensor(float(ended)),
                            )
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
            stats = {
                key: update(model, optimizers[key], batches[key]) for key, model in models.items()
            }
            updates.append({"step": step, "agents": stats})
            print(
                f"IPPO: {step}/{total_steps} environment steps, {len(episodes)} episodes",
                flush=True,
            )
        path = Path(output)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "models": {key: model.state_dict() for key, model in models.items()},
                "env_config": env_config,
                "observation_sizes": {k: len(v) for k, v in states.items()},
                "steps": step,
                "seed": seed,
                "protocol": "global_fire_coordinates_v1",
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
        return models, episodes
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
                models = make_models(env, states)
                for key, model in models.items():
                    model.load_state_dict(saved["models"][key])
                    model.eval()
            reward_sum = 0.0
            while True:
                with torch.no_grad():
                    moves = (
                        env.action_space["moves"].sample()
                        if random_policy
                        else {
                            key: model(states[key])[0].logits.argmax().item()
                            for key, model in models.items()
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
    parser.add_argument("--output", default="outputs/ippo")
    parser.add_argument("--evaluate", help="Path to a saved model.pt")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--random-policy", action="store_true")
    parser.add_argument("--human", action="store_true", help="Show the human readable grid-based environment while evaluating")
    args = parser.parse_args()
    if args.evaluate:
        records = evaluate(args.evaluate, args.episodes, args.seed, args.random_policy, args.human)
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
