"""Project-specific roles and communication layered over gym-multigrid Wildfire."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gym_multigrid  # noqa: F401 - registers the upstream environment id
import gymnasium as gym
import numpy as np
from gym_multigrid.core.constants import STATE_IDX_TO_COLOR_WILDFIRE
from gym_multigrid.envs.wildfire import WildfireEnv
from gymnasium import spaces


@dataclass(frozen=True)
class AgentRole:
    view_radius: int
    movement_period: int
    can_extinguish: bool
    sends_messages: bool
    receives_messages: bool


class FightingFireTogetherEnv(gym.Wrapper):
    """Extend upstream Wildfire with asymmetric roles, messages, and building stakes.

    Fire spread, tree state, movement, rendering, episode management, and the grid
    all come from ``WildfireEnv``. This wrapper augments its joint action/observation
    interface and applies the project's new role and asset rules.
    """

    def __init__(
        self,
        *,
        size: int = 17,
        scout_count: int = 1,
        extinguisher_count: int = 3,
        alpha: float = 0.15,
        beta: float = 0.99,
        max_steps: int = 100,
        scout_view_radius: int = 7,
        extinguisher_view_radius: int = 2,
        communication_enabled: bool = True,
        message_count: int = 5,
        building_count: int = 3,
        building_loss_penalty: float = 20.0,
        **upstream_options: Any,
    ) -> None:
        if scout_count < 1 or extinguisher_count < 1:
            raise ValueError("at least one scout and one extinguisher are required")
        if message_count < 2:
            raise ValueError("message_count must be at least two")
        if size < 7:
            raise ValueError("size must be at least 7")

        self.scout_count = scout_count
        self.extinguisher_count = extinguisher_count
        self.agent_count = scout_count + extinguisher_count
        scout_role = AgentRole(
            view_radius=scout_view_radius,
            movement_period=1,
            can_extinguish=False,
            sends_messages=True,
            receives_messages=False,
        )
        extinguisher_role = AgentRole(
            view_radius=extinguisher_view_radius,
            movement_period=2,
            can_extinguish=True,
            sends_messages=False,
            receives_messages=True,
        )
        self.agent_roles = (
            (scout_role,) * scout_count + (extinguisher_role,) * extinguisher_count
        )
        self.message_count = message_count
        self.communication_enabled = communication_enabled
        self.building_count = max(0, building_count)
        self.building_loss_penalty = building_loss_penalty
        self.messages = np.zeros(scout_count, dtype=np.int64)
        self.building_positions: set[tuple[int, int]] = set()
        self._lost_buildings = 0

        upstream_options.setdefault(
            "agent_start_positions",
            tuple(
                (x, y)
                for y in range(1, size - 1)
                for x in range(1, size - 1)
            )[: self.agent_count],
        )
        base = WildfireEnv(
            size=size,
            num_agents=self.agent_count,
            alpha=alpha,
            beta=beta,
            max_steps=max_steps,
            cooperative_reward=True,
            **upstream_options,
        )
        super().__init__(base)
        self._map_side = base.grid_size_without_walls + 1
        self._map_cells = self._map_side**2
        self.action_space = spaces.Dict(
            {
                "moves": base.action_space,
                "messages": spaces.Dict(
                    {
                        str(i): spaces.Discrete(message_count)
                        for i in range(scout_count)
                    }
                ),
            }
        )
        self.observation_space = spaces.Dict(
            {
                str(i): spaces.Dict(
                    {
                        "map": spaces.Box(
                            0.0,
                            1.0,
                            shape=(base.obs_depth * self._map_cells + 1,),
                            dtype=np.float32,
                        ),
                        "buildings": spaces.MultiBinary(self._map_cells),
                        "messages": spaces.MultiDiscrete(
                            np.full(scout_count, message_count)
                        ),
                    }
                )
                for i in range(self.agent_count)
            }
        )

    @property
    def upstream(self) -> WildfireEnv:
        return self.env

    def _role_for(self, agent_index: int) -> AgentRole:
        return self.agent_roles[agent_index]

    def render(self):
        """Colour building tiles without changing simulation or observation state."""
        building_colors = {0: "purple", 1: "red", 2: "grey"}
        original_colors = []
        seen = set()
        try:
            for grid in (self.upstream.grid, self.upstream.helper_grid):
                for x, y in self.building_positions:
                    tile = grid.get(x, y)
                    if tile is not None and tile.type == "tree" and id(tile) not in seen:
                        seen.add(id(tile))
                        original_colors.append((tile, tile.color))
                        tile.color = building_colors[tile.state]
            return self.upstream.render()
        finally:
            for tile, color in original_colors:
                tile.color = color

    def _place_buildings(self) -> None:
        trees = [
            obj
            for obj in self.upstream.helper_grid.grid
            if obj is not None and obj.type == "tree" and obj.state == 0
        ]
        self.upstream.np_random.shuffle(trees)
        self.building_positions = {
            tuple(map(int, tree.pos)) for tree in trees[: self.building_count]
        }
        self._lost_buildings = 0

    def _agent_map(self, observation: np.ndarray, agent_index: int) -> np.ndarray:
        base = self.upstream
        layers = observation[:-1].reshape(base.obs_depth, self._map_side, self._map_side).copy()
        radius = self._role_for(agent_index).view_radius
        # Upstream observations are ego-centered toroidal maps with the agent at (0,0).
        coords = np.arange(self._map_side)
        wrapped_dist = np.minimum(coords, self._map_side - coords)
        visible = (wrapped_dist[:, None] <= radius) & (wrapped_dist[None, :] <= radius)
        layers[:, ~visible] = 0
        return np.concatenate((layers.reshape(-1), observation[-1:])).astype(np.float32)

    def _observations(self, observations: dict[str, np.ndarray]) -> dict[str, Any]:
        result = {}
        building_map = np.zeros((self._map_side, self._map_side), dtype=np.int8)
        for x, y in self.building_positions:
            # Convert world coordinates to each agent's ego-centered toroidal view below.
            building_map[y % self._map_side, x % self._map_side] = 1
        for i in range(self.agent_count):
            key = str(i)
            role = self._role_for(i)
            radius = role.view_radius
            pos = self.upstream.agents[i].pos
            # Shift world coordinates into the agent-centered, wrapped observation grid.
            rows = (np.arange(self._map_side) + int(pos[1])) % self._map_side
            cols = (np.arange(self._map_side) + int(pos[0])) % self._map_side
            ego_buildings = building_map[np.ix_(rows, cols)].copy()
            coords = np.arange(self._map_side)
            dist = np.minimum(coords, self._map_side - coords)
            visible = (dist[:, None] <= radius) & (dist[None, :] <= radius)
            ego_buildings[~visible] = 0
            heard = (
                self.messages.copy()
                if role.receives_messages and self.communication_enabled
                else np.zeros(self.scout_count, dtype=np.int64)
            )
            result[key] = {
                "map": self._agent_map(observations[key], i),
                "buildings": ego_buildings.reshape(-1),
                "messages": heard,
            }
        return result

    def reset(self, **kwargs: Any):
        observations, info = self.upstream.reset(**kwargs)
        self.messages.fill(0)
        self._place_buildings()
        info = dict(info)
        info.update(self._metrics())
        return self._observations(observations), info

    def _metrics(self) -> dict[str, Any]:
        trees = [obj for obj in self.upstream.helper_grid.grid if obj is not None and obj.type == "tree"]
        return {
            "healthy_trees": sum(tree.state == 0 for tree in trees),
            "burnt_trees": self.upstream.burnt_trees,
            "burning_trees": self.upstream.trees_on_fire,
            "buildings_saved": len(self.building_positions) - self._lost_buildings,
            "steps": self.upstream.step_count,
        }

    def step(self, action: dict[str, Any]):
        moves = dict(action["moves"])
        new_messages = np.asarray(
            [
                action["messages"][str(i)]
                for i, role in enumerate(self.agent_roles)
                if role.sends_messages
            ],
            dtype=np.int64,
        )

        for i, role in enumerate(self.agent_roles):
            # step_count is checked before stepping, so period 2 moves at counts 0, 2, 4, ...
            if self.upstream.step_count % role.movement_period != 0:
                moves[str(i)] = self.upstream.actions.STILL

        old_healthy = self._metrics()["healthy_trees"]
        old_lost = self._lost_buildings
        observations, rewards, terminated, truncated, infos = self.upstream.step(moves)

        for i, role in enumerate(self.agent_roles):
            if not role.can_extinguish:
                continue
            x, y = map(int, self.upstream.agents[i].pos)
            tree = self.upstream.helper_grid.get(x, y)
            if tree is not None and tree.type == "tree" and tree.state == 1:
                # Keep the simulation state and rendered grid synchronized after suppression.
                tree.state = 0
                tree.color = STATE_IDX_TO_COLOR_WILDFIRE[0]
                self.upstream.trees_on_fire -= 1
                grid_tree = self.upstream.grid.get(x, y)
                if grid_tree is not None and grid_tree.type == "tree":
                    grid_tree.state = 0
                    grid_tree.color = STATE_IDX_TO_COLOR_WILDFIRE[0]

        self._lost_buildings = sum(
            (tree := self.upstream.helper_grid.get(x, y)) is None or tree.state == 2
            for x, y in self.building_positions
        )
        building_cost = (self._lost_buildings - old_lost) * self.building_loss_penalty
        metrics = self._metrics()
        # Reward changes in healthy trees, penalize newly lost buildings, and share it across agents.
        team_reward = metrics["healthy_trees"] - old_healthy - building_cost
        rewards = {key: float(team_reward) for key in rewards}

        # Returned observations expose these messages to extinguishers for the next action.
        self.messages = (
            new_messages
            if self.communication_enabled
            else np.zeros(self.scout_count, dtype=np.int64)
        )
        terminated = terminated or self.upstream.trees_on_fire == 0
        # Upstream observations precede suppression; refresh even on continuing episodes.
        raw_observations = self.upstream._get_obs()
        observations = {
            str(i): raw_observations[i] for i in range(self.agent_count)
        }
        metrics.update(
            forest_saved=metrics["healthy_trees"],
            time_to_contain=self.upstream.step_count if terminated else None,
            timeout=bool(truncated),
        )
        infos = {key: {**value, **metrics} for key, value in infos.items()}
        return self._observations(observations), rewards, terminated, truncated, infos
