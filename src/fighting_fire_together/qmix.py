import random
from collections import deque
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from .env import GLOBAL_STATE


@dataclass(frozen = True)
class QMIXConfig:
    gamma: float = 0.99
    learning_rate: float = 0.0003
    hidden_size: int = 64
    mixing_size: int = 32
    batch_size: int = 32
    buffer_capacity: int = 2000
    learning_starts: int = 256
    train_every: int = 4
    target_update_interval: int = 50
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10000
    max_grad_norm: float = 0.5
    # Keep the replay buffer when the curriculum scenario changes. False starts a new buffer at every
    # change (the first implementation): with curriculum replay that skipped about half of all updates
    # and contained 13 points fewer three-fire episodes (report notes 4.20).
    keep_buffer: bool = True

    def __post_init__(self):
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")

        if not 0.0 < self.learning_rate < float("inf"):
            raise ValueError("learning_rate must be positive and finite")

        if not 0.0 < self.max_grad_norm < float("inf"):
            raise ValueError("max_grad_norm must be positive and finite")

        positive_integer_fields = (
            "hidden_size",
            "mixing_size",
            "batch_size",
            "buffer_capacity",
            "learning_starts",
            "train_every",
            "target_update_interval",
            "epsilon_decay_steps",
        )

        for name in positive_integer_fields:
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        if self.batch_size > self.buffer_capacity:
            raise ValueError("batch_size cannot exceed buffer_capacity")

        if self.learning_starts < self.batch_size:
            raise ValueError("learning_starts must be at least batch_size")

        if not 0.0 <= self.epsilon_end <= self.epsilon_start <= 1.0:
            raise ValueError(
                "Require 0 <= epsilon_end <= epsilon_start <= 1"
            )

class AgentQNetwork(nn.Module):
    def __init__(self, observation_size: int, action_count: int, hidden_size = 64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, action_count),
        )

    def forward(self, observation):
        return self.network(observation)

class QMIXLearner(nn.Module):
    def __init__(
        self, observation_sizes: dict[str, int], action_counts: dict[str, int],
        hidden_size=64, config: QMIXConfig | None = None, *,
        symbol_counts: dict[str, int] | None = None,
    ):
        super().__init__()

        self.config = config if config is not None else QMIXConfig(hidden_size=hidden_size)
        # Encoded states may also hold the environment's privileged global state (``GLOBAL_STATE``,
        # environment option global_critic_state): it is not an agent. The mixer conditions on it
        # when present, as in QMIX; otherwise on the agents' observations concatenated.
        self.agent_keys = sorted((key for key in observation_sizes if key != GLOBAL_STATE), key=int)
        self.global_state = GLOBAL_STATE in observation_sizes
        self.action_counts = action_counts
        self.symbol_counts = dict(symbol_counts or {})
        self.agent_networks = nn.ModuleDict({
            key: AgentQNetwork(
                observation_sizes[key],
                action_counts[key],
                self.config.hidden_size,
            )
            for key in self.agent_keys
        })

        state_size = (observation_sizes[GLOBAL_STATE] if self.global_state
                      else sum(observation_sizes[key] for key in self.agent_keys))

        self.mixer = QMixer(
            agent_count = len(self.agent_keys),
            state_size = state_size,
            mixing_size = self.config.mixing_size,
        )

        self.target_agent_networks = deepcopy(self.agent_networks)
        self.target_mixer = deepcopy(self.mixer)
        
        self.target_agent_networks.requires_grad_(False)
        self.target_mixer.requires_grad_(False)

        self.target_agent_networks.eval()
        self.target_mixer.eval()

        self.online_parameters = (
            list(self.agent_networks.parameters())
            + list(self.mixer.parameters())
        )
        self.optimizer = torch.optim.Adam(self.online_parameters, lr = self.config.learning_rate)

    def valid_actions(self, key: str, observations: torch.Tensor) -> torch.Tensor:
        """Project the movement mask onto every move–symbol pair for a scout."""
        symbols = self.symbol_counts.get(key, 1)
        move_count = self.action_counts[key] // symbols
        valid = observations[..., -move_count:] > 0.5
        return valid.repeat_interleave(symbols, dim=-1) if symbols > 1 else valid

    @torch.no_grad()
    def select_actions(self, states: dict[str, torch.Tensor], epsilon: float):
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")

        actions = {}

        for key in self.agent_keys:
            observation = states[key]
            valid = self.valid_actions(key, observation)
            valid_indices = torch.where(valid)[0]

            if valid_indices.numel() == 0:
                raise ValueError(f"No valid actions for agent {key}")

            if random.random() < epsilon:
                choices = valid_indices.tolist()
                action = random.choice(choices)
            else:
                q_values = self.agent_networks[key](observation)
                masked_q_values = q_values.masked_fill(~valid, float("-inf"))
                action = masked_q_values.argmax().item()

            actions[key] = action

        return actions

    @torch.no_grad()
    def sync_targets(self):
        self.target_agent_networks.load_state_dict(self.agent_networks.state_dict())

        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def prepare_batch(self, transitions):
        if not transitions:
            raise ValueError("cannot prepare an empty batch")
        
        states = {
            key: torch.stack([
                transition["states"][key]
                for transition in transitions
            ])
            for key in self.agent_keys  
        }

        actions = {
            key: torch.tensor(
                [transition["actions"][key] for transition in transitions],
                dtype = torch.long,
            )
            for key in self.agent_keys
        }

        rewards = torch.tensor(
            [transition["reward"] for transition in transitions],
            dtype = torch.float32,
        )

        next_states = {
            key: torch.stack([
                transition["next_states"][key]
                for transition in transitions
            ])
            for key in self.agent_keys
        }

        dones = torch.tensor(
            [transition["done"] for transition in transitions],
            dtype = torch.float32,
        )

        if self.global_state:
            central_states, next_central_states = (
                torch.stack([transition[part][GLOBAL_STATE] for transition in transitions])
                for part in ("states", "next_states")
            )
        else:
            central_states = torch.cat([states[key] for key in self.agent_keys], dim = 1)
            next_central_states = torch.cat([next_states[key] for key in self.agent_keys], dim = 1)

        return {
            "states": states,
            "actions": actions,
            "rewards": rewards,
            "next_states": next_states,
            "dones": dones,
            "central_states": central_states,
            "next_central_states": next_central_states,
        }

    def current_team_q(self, batch):
        selected_qs = []

        for key in self.agent_keys:
            q_values = self.agent_networks[key](batch["states"][key])

            selected_q = q_values.gather(
                dim = 1,
                index = batch["actions"][key].unsqueeze(1),
            ).squeeze(1)

            selected_qs.append(selected_q)

        agent_qs = torch.stack(selected_qs, dim = 1)

        return self.mixer(agent_qs, batch["central_states"])

    @torch.no_grad()
    def calculate_targets(self, batch, gamma = 0.99):
        next_selected_qs = []

        for key in self.agent_keys:
            next_observations = batch["next_states"][key]
            next_q_values = self.target_agent_networks[key](next_observations)

            valid = self.valid_actions(key, next_observations)

            if not valid.any(dim = 1).all():
                raise ValueError(f"No valid next actions for agent {key}")

            masked_q_values = next_q_values.masked_fill(~valid, float("-inf"))
            best_next_q = masked_q_values.max(dim = 1).values

            next_selected_qs.append(best_next_q)

        next_agent_qs = torch.stack(next_selected_qs, dim = 1)
        next_team_q = self.target_mixer(
            next_agent_qs,
            batch["next_central_states"],
        )

        targets = (
            batch["rewards"]
            + gamma * (1 - batch["dones"]) * next_team_q
        )
        return targets

    def update(self, transitions, gamma = None):
        gamma = self.config.gamma if gamma is None else gamma
        
        batch = self.prepare_batch(transitions)

        predicted_q = self.current_team_q(batch)

        targets = self.calculate_targets(batch, gamma = gamma)

        td_error = predicted_q - targets
        loss = td_error.square().mean()

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite QMIX loss")

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_parameters, self.config.max_grad_norm)
        self.optimizer.step()

        return {
            "loss": loss.item(),
            "mean_q": predicted_q.detach().mean().item(),
            "mean_target": targets.mean().item(),
            "mean_abs_td_error": td_error.detach().abs().mean().item(),
        }


class QMixer(nn.Module):
    def __init__(self, agent_count: int, state_size: int, mixing_size = 32):
        super().__init__()

        self.agent_count = agent_count
        self.mixing_size = mixing_size

        self.hyper_w1 = nn.Linear(state_size, agent_count * mixing_size)
        self.hyper_b1 = nn.Linear(state_size, mixing_size)

        self.hyper_w2 = nn.Linear(state_size, mixing_size)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_size, mixing_size),
            nn.ReLU(),
            nn.Linear(mixing_size, 1)
        )

    def forward(self, agent_qs: torch.Tensor, states: torch.Tensor):
        batch_size = agent_qs.shape[0]
        
        agent_qs = agent_qs.reshape(batch_size, 1, self.agent_count)

        w1 = self.hyper_w1(states).abs()
        w1 = w1.reshape(batch_size, self.agent_count, self.mixing_size)

        b1 = self.hyper_b1(states)
        b1 = b1.reshape(batch_size, 1, self.mixing_size)

        hidden = nn.functional.elu(torch.bmm(agent_qs, w1) + b1)

        w2 = self.hyper_w2(states).abs()
        w2 = w2.reshape(batch_size, self.mixing_size, 1)

        b2 = self.hyper_b2(states)
        b2 = b2.reshape(batch_size, 1, 1)

        team_q = torch.bmm(hidden, w2) + b2
        return team_q.reshape(batch_size)
    

class ReplayBuffer:
    def __init__(self, capacity = 10000):
        if capacity < 1:
            raise ValueError("capacity must be positive")

        self.transitions = deque(maxlen = capacity)

    def __len__(self):
        return len(self.transitions)

    def add(self, states, actions, reward, next_states, done):
        transition = {
            "states": {
                key: value.detach().cpu().clone()
                for key, value in states.items()
            },
            "actions": dict(actions),
            "reward": float(reward),
            "next_states": {
                key: value.detach().cpu().clone()
                for key, value in next_states.items()
            },
            "done": bool(done),
        }
        self.transitions.append(transition)

    def sample(self, batch_size):
        if not 1 <= batch_size <= len(self):
            raise ValueError("batch_size must be between 1 and the buffer size")

        return random.sample(list(self.transitions), batch_size)
