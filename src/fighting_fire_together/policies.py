"""Policies that pick movement for every agent: ``moves(env, observations) -> {key: action}``.

Message actions are not chosen here; ``env.joint_action`` adds the hand-coded
scout reports. Every policy respects each agent's ``action_mask``.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from .env import EAST, NORTH, SOUTH, STILL, WEST, FightingFireTogetherEnv
from .ppo import PPOLearner, encode_observations


class Policy(Protocol):
    def reset(self) -> None:
        """Called at the start of every episode."""

    def moves(self, env: FightingFireTogetherEnv, observations: dict[str, Any]) -> dict: ...


class MemorylessPolicy:
    def reset(self) -> None:
        pass


class LearnedPolicy:
    """Trained actors on their local observations.

    ``deterministic`` takes each actor's most likely action (the usual evaluation);
    otherwise actions are sampled as in training. Recurrent memory is cleared at
    every episode start.
    """

    def __init__(self, learner: PPOLearner, deterministic: bool = True) -> None:
        self.learner = learner
        self.deterministic = deterministic

    def reset(self) -> None:
        self.learner.reset_memory()

    def moves(self, env, observations):
        states = encode_observations(env, observations)
        actions, _ = self.learner.act(states, deterministic=self.deterministic)
        return {key: int(action) for key, action in actions.items()}


class RandomPolicy(MemorylessPolicy):
    """Uniform over each agent's valid moves (seeded through ``env.action_space.seed``)."""

    def moves(self, env, observations):
        spaces = env.action_space["moves"]
        return {
            key: int(spaces[key].sample(mask=obs["action_mask"].astype(np.int8)))
            for key, obs in observations.items()
        }


class OraclePolicy(MemorylessPolicy):
    """Privileged best-response reference, not a baseline: it reads the true state.

    Every extinguisher sees the whole fire and heads for its own nearest burning
    tile (no two chase the same tile while others are free); scouts stay put.
    Its scores bound what extinguishers can achieve in a scenario, which tells
    whether a spread rate and team size are solvable at all.
    """

    def moves(self, env, observations):
        fires = env.burning_cells()
        moves = {str(i): STILL for i in range(env.agent_count)}
        claimed: set[tuple[int, int]] = set()
        for i in range(env.scout_count, env.agent_count):
            free = [fire for fire in fires if fire not in claimed] or fires
            if not free:
                break
            x, y = env.agent_position(i)
            target = min(free, key=lambda f: abs(f[0] - x) + abs(f[1] - y))
            claimed.add(target)
            moves[str(i)] = step_toward((x, y), target)
        return moves


def step_toward(position: tuple[int, int], target: tuple[int, int]) -> int:
    """Move along the longer axis until the target is inside the 3x3 suppression square."""
    dx, dy = target[0] - position[0], target[1] - position[1]
    if max(abs(dx), abs(dy)) <= 1:
        return STILL
    if abs(dx) >= abs(dy):
        return EAST if dx > 0 else WEST
    return SOUTH if dy > 0 else NORTH
