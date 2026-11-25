"""PPO core shared by IPPO and MAPPO.

The two algorithms differ in exactly one place: what each critic sees. IPPO
gives every agent its own critic on its own local observation; MAPPO gives each
role one centralized critic on all agents' observations. Networks, GAE, the
clipped actor objective, and value normalization live here, so an IPPO/MAPPO
comparison isolates that one change. Subclasses implement ``critic_groups`` and
``critic_input``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .env import FightingFireTogetherEnv


@dataclass(frozen=True)
class PPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    learning_rate: float = 3e-4
    epochs: int = 4
    minibatch_size: int = 64
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5
    hidden_size: int = 64
    # Recurrent actors (GRU) are trained on consecutive chunks of this many steps.
    recurrent: bool = False
    chunk_length: int = 16


def encode_observations(env: FightingFireTogetherEnv, observations: dict) -> dict:
    """Flatten each agent's observation into one float vector (coordinates scaled to [0, 1]).

    Each received report becomes [has_target, dx, dy]: the fire's offset from the
    receiving agent. That is the same information as the global coordinates plus
    the agent's position, but "move toward the sign of dx" no longer has to be
    learned as a subtraction. The action mask goes last: ``Actor`` reads it from
    there to rule out invalid moves.
    """
    scale = env.size - 1
    result = {}
    for key, obs in observations.items():
        position = obs["position"].astype(np.float32)
        messages = obs["messages"].astype(np.float32)
        has_target = messages[:, :1]
        offsets = has_target * (messages[:, 1:] - position) / scale  # Zero without a report.
        result[key] = torch.from_numpy(
            np.concatenate(
                [
                    obs["map"],
                    obs["buildings"].astype(np.float32),
                    np.concatenate([has_target, offsets], axis=1).ravel(),
                    obs["memory"],
                    position / scale,
                    # Optional one-hot of the last move (env option observe_previous_move).
                    obs.get("previous_move", np.zeros(0)).astype(np.float32),
                    obs["action_mask"].astype(np.float32),
                ]
            ).astype(np.float32)
        )
    return result


def mlp(input_size: int, output_size: int, hidden_size: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, output_size),
    )


class Actor(nn.Module):
    """Decentralized movement policy: (local observation, memory) -> action distribution.

    Feed-forward actors ignore and return the memory unchanged; recurrent actors
    pass the observation through a GRU cell, so earlier steps (e.g. a report the
    scout stopped sending) can still shape the current action.

    The last ``action_count`` inputs are the action mask (see encode_observations);
    masked actions get zero probability, so they are never sampled or chosen.
    """

    def __init__(
        self, observation_size: int, action_count: int, hidden_size: int, recurrent: bool = False
    ):
        super().__init__()
        self.action_count = action_count
        self.hidden_size = hidden_size
        self.recurrent = recurrent
        if recurrent:
            self.encoder = nn.Sequential(nn.Linear(observation_size, hidden_size), nn.Tanh())
            self.memory = nn.GRUCell(hidden_size, hidden_size)
            self.head = nn.Linear(hidden_size, action_count)
        else:
            self.network = mlp(observation_size, action_count, hidden_size)

    def initial_memory(self) -> torch.Tensor:
        return torch.zeros(self.hidden_size)

    def forward(
        self, observation: torch.Tensor, memory: torch.Tensor | None = None
    ) -> tuple[Categorical, torch.Tensor]:
        if memory is None:
            memory = torch.zeros(*observation.shape[:-1], self.hidden_size)
        if self.recurrent:
            memory = self.memory(self.encoder(observation), memory)
            logits = self.head(memory)
        else:
            logits = self.network(observation)
        valid = observation[..., -self.action_count :] > 0.5
        return Categorical(logits=logits.masked_fill(~valid, -1e9)), memory


class Critic(nn.Module):
    """State-value network; it predicts normalized values (see ValueNorm)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.network = mlp(input_size, 1, hidden_size)

    def forward(self, critic_input: torch.Tensor) -> torch.Tensor:
        return self.network(critic_input).squeeze(-1)


class ValueNorm(nn.Module):
    """Running mean/std of value targets, as in MAPPO (Yu et al., 2022).

    Returns here are on the order of -200; regressing them raw makes the critic
    loss dwarf everything else. The critic learns normalized targets instead and
    values are denormalized before GAE.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("var", torch.ones(()))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, values: torch.Tensor) -> None:
        batch_mean = values.mean()
        batch_var = values.var(unbiased=False)
        batch_count = values.numel()
        delta = batch_mean - self.mean
        total = self.count + batch_count
        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + delta.square() * self.count * batch_count / total
        )
        self.mean.copy_(self.mean + delta * batch_count / total)
        self.var.copy_(m2 / total)
        self.count.copy_(total)

    def normalize(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / (self.var + 1e-8).sqrt()

    def denormalize(self, values: torch.Tensor) -> torch.Tensor:
        return values * (self.var + 1e-8).sqrt() + self.mean


def gae(rewards, values, next_values, terminated, episode_ends, gamma, lam):
    """GAE: no bootstrap past a terminal state, never carry across episode resets."""
    advantage = torch.zeros_like(rewards)
    carry = torch.zeros((), dtype=rewards.dtype)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (1 - terminated[t]) * next_values[t] - values[t]
        carry = delta + gamma * lam * (1 - episode_ends[t]) * carry
        advantage[t] = carry
    return advantage, advantage + values


class PPOLearner:
    """Per-agent actors plus critics laid out by the subclass."""

    algorithm: ClassVar[str]
    registry: ClassVar[dict[str, type[PPOLearner]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        PPOLearner.registry[cls.algorithm] = cls

    def __init__(self, env: FightingFireTogetherEnv, states: dict, config: PPOConfig):
        self.config = config
        self.agent_keys = sorted(states, key=int)
        self.scout_keys = [k for k in self.agent_keys if int(k) < env.scout_count]
        self.extinguisher_keys = [k for k in self.agent_keys if int(k) >= env.scout_count]
        hidden = config.hidden_size
        self.actors = {
            key: Actor(len(states[key]), env.action_space["moves"][key].n, hidden, config.recurrent)
            for key in self.agent_keys
        }
        self.reset_memory()
        self.groups = self.critic_groups()
        # Each agent's advantage comes from the critic that scores it.
        self.critic_of = {key: name for name, keys in self.groups.items() for key in keys}
        if sorted(self.critic_of, key=int) != self.agent_keys:
            raise ValueError("critic_groups must assign every agent to exactly one critic")
        self.critics = {
            name: Critic(self.critic_input(states, name).numel(), hidden) for name in self.groups
        }
        self.value_norms = {name: ValueNorm() for name in self.groups}
        lr = config.learning_rate
        self.actor_optimizers = {
            key: torch.optim.Adam(actor.parameters(), lr=lr) for key, actor in self.actors.items()
        }
        self.critic_optimizers = {
            name: torch.optim.Adam(critic.parameters(), lr=lr)
            for name, critic in self.critics.items()
        }

    # --- The only algorithm-specific part -------------------------------------
    def critic_groups(self) -> dict[str, list[str]]:
        """Map critic name -> the agents it scores. Agents in a group share a reward."""
        raise NotImplementedError

    def critic_input(self, states: dict, name: str) -> torch.Tensor:
        """What critic ``name`` sees for one time step."""
        raise NotImplementedError

    # --- Shared PPO --------------------------------------------------------------
    def critic_rewards(self, rewards: dict[str, float]) -> dict[str, torch.Tensor]:
        """The reward each critic predicts: that of the agents it scores."""
        result = {}
        for name, keys in self.groups.items():
            if len({rewards[key] for key in keys}) != 1:
                raise ValueError(f"agents scored by critic {name!r} received different rewards")
            result[name] = torch.tensor(rewards[keys[0]], dtype=torch.float32)
        return result

    def reset_memory(self) -> None:
        """Clear every actor's recurrent memory (call at the start of each episode)."""
        self.memory = {key: actor.initial_memory() for key, actor in self.actors.items()}

    @torch.no_grad()
    def act(self, states: dict, deterministic: bool = False):
        """Pick one action per agent and advance each actor's memory.

        ``self.memory`` holds the memory *before* this call until it returns; the
        training loop stores that value so updates can replay the same sequence.
        """
        actions, log_probs, memory = {}, {}, {}
        for key, actor in self.actors.items():
            distribution, memory[key] = actor(states[key], self.memory[key])
            action = distribution.probs.argmax() if deterministic else distribution.sample()
            actions[key] = action
            log_probs[key] = distribution.log_prob(action)
        self.memory = memory
        return actions, log_probs

    @torch.no_grad()
    def values(self, states: dict) -> dict[str, torch.Tensor]:
        """Denormalized value estimate of every critic."""
        return {
            name: self.value_norms[name].denormalize(critic(self.critic_input(states, name)))
            for name, critic in self.critics.items()
        }

    def update(self, rollout: list[dict]) -> dict[str, Any]:
        c = self.config

        def stack(get):
            return torch.stack([get(t) for t in rollout])

        terminated = stack(lambda t: t["terminated"])
        episode_ends = stack(lambda t: t["episode_end"])
        states = {k: stack(lambda t, k=k: t["states"][k]) for k in self.agent_keys}
        actions = {k: stack(lambda t, k=k: t["actions"][k]) for k in self.agent_keys}
        old_log_probs = {k: stack(lambda t, k=k: t["log_probs"][k]) for k in self.agent_keys}
        memories = {k: stack(lambda t, k=k: t["memory"][k]) for k in self.agent_keys}

        critic_inputs, targets, advantages = {}, {}, {}
        for name in self.critics:
            critic_inputs[name] = stack(lambda t, n=name: self.critic_input(t["states"], n))
            advantage, returns = gae(
                stack(lambda t, n=name: t["rewards"][n]),
                stack(lambda t, n=name: t["values"][n]),
                stack(lambda t, n=name: t["next_values"][n]),
                terminated,
                episode_ends,
                c.gamma,
                c.gae_lambda,
            )
            self.value_norms[name].update(returns)
            targets[name] = self.value_norms[name].normalize(returns)
            advantages[name] = (advantage - advantage.mean()) / advantage.std(
                unbiased=False
            ).clamp_min(1e-8)

        # Minibatches are made of consecutive chunks of steps. Feed-forward actors
        # use one-step chunks (plain shuffled steps); recurrent actors replay each
        # chunk from the memory stored at its first step, resetting it wherever an
        # episode ended inside the chunk.
        length = c.chunk_length if c.recurrent else 1
        if len(rollout) % length:
            raise ValueError(f"rollout length {len(rollout)} is not a multiple of {length}")
        chunks = torch.arange(len(rollout)).reshape(-1, length)
        chunks_per_batch = max(1, c.minibatch_size // length)

        actor_stats = {key: [] for key in self.actors}
        critic_stats = {name: [] for name in self.critics}
        for _ in range(c.epochs):
            for batch in torch.randperm(len(chunks)).split(chunks_per_batch):
                steps = chunks[batch]  # [chunks, length]
                indices = steps.reshape(-1)
                for key, actor in self.actors.items():
                    advantage = advantages[self.critic_of[key]][indices]
                    memory = memories[key][steps[:, 0]]
                    log_probs, entropies = [], []
                    for j in range(length):
                        if j:
                            memory = memory * (1 - episode_ends[steps[:, j - 1]]).unsqueeze(-1)
                        distribution, memory = actor(states[key][steps[:, j]], memory)
                        log_probs.append(distribution.log_prob(actions[key][steps[:, j]]))
                        entropies.append(distribution.entropy())
                    log_prob = torch.stack(log_probs, dim=1).reshape(-1)
                    ratio = (log_prob - old_log_probs[key][indices]).exp()
                    actor_loss = -torch.minimum(
                        ratio * advantage, ratio.clamp(1 - c.clip, 1 + c.clip) * advantage
                    ).mean()
                    entropy = torch.stack(entropies).mean()
                    self._step(
                        self.actor_optimizers[key], actor, actor_loss - c.entropy_coef * entropy
                    )
                    actor_stats[key].append([actor_loss.item(), entropy.item()])
                for name, critic in self.critics.items():
                    values = critic(critic_inputs[name][indices])
                    critic_loss = (values - targets[name][indices]).square().mean()
                    self._step(self.critic_optimizers[name], critic, critic_loss)
                    critic_stats[name].append(critic_loss.item())
        return {
            "actors": {
                key: dict(zip(("actor_loss", "entropy"), np.mean(rows, axis=0).tolist()))
                for key, rows in actor_stats.items()
            },
            "critic_loss": {name: float(np.mean(rows)) for name, rows in critic_stats.items()},
        }

    def _step(self, optimizer, module, loss) -> None:
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite {self.algorithm.upper()} loss")
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(module.parameters(), self.config.max_grad_norm)
        optimizer.step()

    def state_dict(self) -> dict[str, Any]:
        return {
            "actors": {k: m.state_dict() for k, m in self.actors.items()},
            "critics": {k: m.state_dict() for k, m in self.critics.items()},
            "value_norms": {k: m.state_dict() for k, m in self.value_norms.items()},
        }

    def load_state_dict(self, saved: dict[str, Any]) -> None:
        for group in ("actors", "critics", "value_norms"):
            for key, module in getattr(self, group).items():
                module.load_state_dict(saved[group][key])
