"""Baseline policies for evaluating wildfire environments."""

from __future__ import annotations

from typing import Any

import numpy as np
from gym_multigrid.core.agent import WildfireActions


class RandomPolicy:
    def act(self, observations: dict[str, Any], action_space: Any, env: Any) -> dict[str, Any]:
        return action_space.sample()


def flatten_observation(observation: Any) -> np.ndarray:
    if not isinstance(observation, dict):
        return np.asarray(observation, dtype=np.float32).reshape(-1)
    return np.concatenate(
        [
            np.asarray(observation[key], dtype=np.float32).reshape(-1)
            for key in ("map", "buildings", "messages")
        ]
    )


class GreedyPolicy:
    """Move toward the nearest locally visible fire; scouts broadcast its bearing."""

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def act(self, observations: dict[str, Any], action_space: Any, env: Any) -> dict[str, Any]:
        upstream = env.unwrapped
        try:
            scout_count = env.get_wrapper_attr("scout_count")
        except AttributeError:
            scout_count = 0
        moves: dict[str, int] = {}
        messages: dict[str, int] = {}

        for key, observation in observations.items():
            agent_index = int(key)
            map_observation = (
                observation["map"] if isinstance(observation, dict) else observation
            )
            depth = upstream.obs_depth
            side = upstream.grid_size_without_walls + 1
            layers = np.asarray(map_observation[:-1]).reshape(depth, side, side)
            burning_cells = np.argwhere(layers[1] > 0.5)
            direction = self._direction_to_nearest_fire(burning_cells, side, layers[3])

            if scout_count and agent_index < scout_count:
                moves[key] = direction or int(self.rng.integers(1, 5))
                messages[key] = direction
            elif direction:
                moves[key] = direction
            elif isinstance(observation, dict):
                guidance = next(
                    (int(message) for message in observation["messages"] if message),
                    int(WildfireActions.STILL),
                )
                moves[key] = guidance
            else:
                moves[key] = int(WildfireActions.STILL)

        if scout_count:
            return {"moves": moves, "messages": messages}
        return moves

    def _direction_to_nearest_fire(
        self, burning_cells: np.ndarray, side: int, walls: np.ndarray
    ) -> int:
        targets = [
            (
                self._wall_aware_delta(int(row), side, walls[:, 0]),
                self._wall_aware_delta(int(col), side, walls[0, :]),
            )
            for row, col in burning_cells
        ]
        targets = [(dy, dx) for dy, dx in targets if dx or dy]
        if not targets:
            return int(WildfireActions.STILL)

        dy, dx = min(targets, key=lambda offset: abs(offset[0]) + abs(offset[1]))
        if abs(dx) >= abs(dy) and dx:
            return int(WildfireActions.EAST if dx > 0 else WildfireActions.WEST)
        return int(WildfireActions.SOUTH if dy > 0 else WildfireActions.NORTH)

    @staticmethod
    def _wall_aware_delta(coordinate: int, side: int, walls: np.ndarray) -> int:
        """Decode wrapped coordinates without taking a shortcut through a visible wall."""
        if coordinate == 0:
            return 0
        candidates = (coordinate, coordinate - side)
        for delta in sorted(candidates, key=abs):
            step = 1 if delta > 0 else -1
            path = np.arange(step, delta + step, step) % side
            if not np.any(walls[path] > 0.5):
                return delta
        return min(candidates, key=abs)
