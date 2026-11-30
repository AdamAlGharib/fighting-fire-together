"""Policies that pick movement for every agent: ``moves(env, observations) -> {key: action}``.

Trained policies also expose the joint action so evaluation can use the scout's
sampled symbol. Trained and random policies obey the movement mask; the oracle
never walks into a wall, and the environment forces STILL on wait steps.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from .env import EAST, NORTH, SOUTH, STILL, WEST, FightingFireTogetherEnv
from .ppo import PPOLearner, encode_observations


class Policy(Protocol):
    def moves(self, env: FightingFireTogetherEnv, observations: dict[str, Any]) -> dict: ...


class LearnedPolicy:
    """Trained actors on their local observations.

    ``deterministic`` takes each actor's most likely action (the usual evaluation);
    otherwise actions are sampled as in training.
    """

    def __init__(self, learner: PPOLearner, deterministic: bool = True) -> None:
        self.learner = learner
        self.deterministic = deterministic

    def moves(self, env, observations):
        return self.joint_action(env, observations)["moves"]

    def joint_action(self, env, observations):
        states = encode_observations(env, observations)
        actions, _ = self.learner.act(states, deterministic=self.deterministic)
        return self.learner.joint_action(env, actions)


class RandomPolicy:
    """Uniform over each agent's valid moves (seeded through ``env.action_space.seed``)."""

    def moves(self, env, observations):
        spaces = env.action_space["moves"]
        return {
            key: int(spaces[key].sample(mask=obs["action_mask"].astype(np.int8)))
            for key, obs in observations.items()
        }


class OraclePolicy:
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
