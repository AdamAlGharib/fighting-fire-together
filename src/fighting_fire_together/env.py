"""Project-specific roles and communication layered over gym-multigrid Wildfire."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import gym_multigrid  # noqa: F401 - registers the upstream environment id
import gymnasium as gym
import numpy as np
from gym_multigrid.core.constants import STATE_IDX_TO_COLOR_WILDFIRE
from gym_multigrid.envs.wildfire import WildfireEnv
from gymnasium import spaces


def encode_hand_coded_message(
    burning_positions: Iterable[tuple[int, int]],
    scout_position: tuple[int, int],
) -> np.ndarray:
    """Return [has_target, global_x, global_y] for the nearest visible fire.

    Callers supply only fires visible to this scout. Positions use the shared
    grid frame (x east, y south). Manhattan distance selects the target; input
    order breaks ties. [0, 0, 0] means no target, not a fire at the origin.
    """
    fires = list(burning_positions)
    if not fires:
        return np.zeros(3, dtype=np.int64)
    x, y = min(
        fires,
        key=lambda pos: abs(pos[0] - scout_position[0]) + abs(pos[1] - scout_position[1]),
    )
    return np.asarray([1, x, y], dtype=np.int64)


FIRE_STAGES = ("1", "2", "3", "random")


class CurriculumWildfire(WildfireEnv):
    """Keep recently suppressed cells out of the upstream spread calculation."""

    def __init__(self, **kwargs: Any) -> None:
        self.protected_through: dict[tuple[int, int], int] = {}
        super().__init__(**kwargs)

    def neighbors_on_fire(self, tree_pos):
        if self.protected_through.get(tuple(tree_pos), -1) >= self.step_count:
            return 0
        return super().neighbors_on_fire(tree_pos)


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
        building_count: int = 3,
        fire_stage: str | None = None,
        reignition_cooldown: int | None = None,
        building_loss_penalty: float = 20.0,
        **upstream_options: Any,
    ) -> None:
        if scout_count < 1 or extinguisher_count < 1:
            raise ValueError("at least one scout and one extinguisher are required")
        if size < 7:
            raise ValueError("size must be at least 7")

        if fire_stage is not None and fire_stage not in FIRE_STAGES:
            raise ValueError(f"fire_stage must be one of {FIRE_STAGES}")
        if reignition_cooldown is None:
            reignition_cooldown = 3 if fire_stage is not None else 0
        if reignition_cooldown < 0:
            raise ValueError("reignition_cooldown must be nonnegative")

        self.fire_stage = fire_stage
        self.reignition_cooldown = reignition_cooldown
        interior = size - 2
        self._fixed_ignitions = (
            (interior // 2, max(3, interior // 3)),
            (3 * interior // 4, max(3, interior // 2)),
            (interior // 2, max(4, 3 * interior // 4)),
        )
        self.scout_count = scout_count
        self.extinguisher_count = extinguisher_count
        self.agent_count = scout_count + extinguisher_count
        self.scout_view_radius = scout_view_radius
        self.extinguisher_view_radius = extinguisher_view_radius
        self.communication_enabled = communication_enabled
        self.building_count = max(0, building_count)
        self.building_loss_penalty = building_loss_penalty
        self.messages = np.zeros((scout_count, 3), dtype=np.int64)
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
        base = CurriculumWildfire(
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
        action_spaces = {"moves": base.action_space}
        if communication_enabled:
            action_spaces["messages"] = spaces.Dict(
                {
                    str(i): spaces.MultiDiscrete([2, size, size])
                    for i in range(scout_count)
                }
            )
        self.action_space = spaces.Dict(action_spaces)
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
                        # Keep observations structurally stable across comparison
                        # modes. Disabled communication has only the neutral value.
                        "messages": spaces.MultiDiscrete(
                            np.tile(
                                [2, size, size] if communication_enabled else [1, 1, 1],
                                (scout_count, 1),
                            )
                        ),
                    }
                )
                for i in range(self.agent_count)
            }
        )

    @property
    def upstream(self) -> CurriculumWildfire:
        return self.env

    def hand_coded_messages(self) -> dict[str, np.ndarray]:
        """Report one visible fire's global coordinates per scout before stepping.

        Matches the wrapper's toroidal visibility mask, without broadcasting the
        scout's location or exposing fires outside its view. No state is changed.
        """
        if not self.communication_enabled:
            return {}
        messages = {}
        for i in range(self.scout_count):
            sx, sy = map(int, self.upstream.agents[i].pos)
            visible_fires = []
            for tree in self.upstream.helper_grid.grid:
                if tree is None or tree.type != "tree" or tree.state != 1:
                    continue
                x, y = map(int, tree.pos)
                dx = (x - sx) % self._map_side
                dy = (y - sy) % self._map_side
                if (
                    min(dx, self._map_side - dx) <= self.scout_view_radius
                    and min(dy, self._map_side - dy) <= self.scout_view_radius
                ):
                    visible_fires.append((x, y))
            messages[str(i)] = encode_hand_coded_message(visible_fires, (sx, sy))
        return messages

    def _set_tree_state(self, x: int, y: int, state: int) -> None:
        for grid in (self.upstream.helper_grid, self.upstream.grid):
            tree = grid.get(x, y)
            if tree is not None and tree.type == "tree":
                tree.state = state
                tree.color = STATE_IDX_TO_COLOR_WILDFIRE[state]

    def _set_curriculum_ignitions(self) -> None:
        trees = self.upstream.unburnt_trees
        if self.fire_stage == "random":
            # One ignition, as in stage 1. Use Gym's seeded RNG to pick its tile.
            tiles = [
                tuple(tree.pos)
                for tree in trees
                if not tree.agent_above
                and tuple(tree.pos) not in self.building_positions
            ]
            if not tiles:
                raise ValueError("Random fire stage needs a tile without an agent or building")
            burning = {tiles[int(self.upstream.np_random.integers(len(tiles)))]}
        else:
            burning = set(self._fixed_ignitions[: int(self.fire_stage)])
        for tree in trees:
            x, y = map(int, tree.pos)
            self._set_tree_state(x, y, int((x, y) in burning))
        self.upstream.trees_on_fire = len(burning)

    def _place_buildings(self) -> None:
        if self.fire_stage is not None:
            tiles = sorted(
                tuple(map(int, tree.pos))
                for tree in self.upstream.unburnt_trees
                if tuple(tree.pos) not in self._fixed_ignitions
            )
            np.random.default_rng(0).shuffle(tiles)
            self.building_positions = set(tiles[: self.building_count])
            self._lost_buildings = 0
            return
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
        radius = (
            self.scout_view_radius
            if agent_index < self.scout_count
            else self.extinguisher_view_radius
        )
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
            radius = self.scout_view_radius if i < self.scout_count else self.extinguisher_view_radius
            pos = self.upstream.agents[i].pos
            rows = (np.arange(self._map_side) + int(pos[1])) % self._map_side
            cols = (np.arange(self._map_side) + int(pos[0])) % self._map_side
            ego_buildings = building_map[np.ix_(rows, cols)].copy()
            coords = np.arange(self._map_side)
            dist = np.minimum(coords, self._map_side - coords)
            visible = (dist[:, None] <= radius) & (dist[None, :] <= radius)
            ego_buildings[~visible] = 0
            heard = (
                self.messages.copy()
                if self.communication_enabled and i >= self.scout_count
                else np.zeros((self.scout_count, 3), dtype=np.int64)
            )
            result[key] = {
                "map": self._agent_map(observations[key], i),
                "buildings": ego_buildings.reshape(-1),
                "messages": heard,
            }
        return result

    def reset(self, **kwargs: Any):
        self.upstream.protected_through.clear()
        observations, info = self.upstream.reset(**kwargs)
        for i in range(self.scout_count):
            self.upstream.agents[i].color = "white"
        self.messages.fill(0)
        self._place_buildings()
        if self.fire_stage is not None:
            self._set_curriculum_ignitions()
            observations = {str(i): obs for i, obs in enumerate(self.upstream._get_obs())}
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
        if self.communication_enabled:
            if not self.action_space["messages"].contains(action.get("messages")):
                raise ValueError("messages must contain [has_target, global_x, global_y] per scout")
            new_messages = np.asarray(
                [action["messages"][str(i)] for i in range(self.scout_count)],
                dtype=np.int64,
            )
            # Coordinates have no meaning when has_target is false.
            new_messages[new_messages[:, 0] == 0] = 0
        else:
            # No message action is required in this mode.
            new_messages = np.zeros((self.scout_count, 3), dtype=np.int64)

        # Extinguishers move every other step; scouts can move at every step.
        if self.upstream.step_count % 2 == 1:
            for i in range(self.scout_count, self.agent_count):
                moves[str(i)] = self.upstream.actions.STILL

        old_healthy = self._metrics()["healthy_trees"]
        old_lost = self._lost_buildings
        observations, rewards, terminated, truncated, infos = self.upstream.step(moves)

        protected = self.upstream.protected_through
        step = self.upstream.step_count
        for pos, expiry in tuple(protected.items()):
            if expiry <= step:
                del protected[pos]

        # Extinguishers clear burning tiles in their existing 3×3 area.
        for i in range(self.scout_count, self.agent_count):
            x, y = map(int, self.upstream.agents[i].pos)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    target_x = x + dx
                    target_y = y + dy
                    if not (
                        0 <= target_x < self.upstream.grid_size
                        and 0 <= target_y < self.upstream.grid_size
                    ):
                        continue

                    tree = self.upstream.helper_grid.get(target_x, target_y)
                    if tree is not None and tree.type == "tree" and tree.state == 1:
                        self._set_tree_state(target_x, target_y, 0)
                        self.upstream.trees_on_fire -= 1
                        if self.reignition_cooldown:
                            protected[target_x, target_y] = step + self.reignition_cooldown

        self._lost_buildings = sum(
            (tree := self.upstream.helper_grid.get(x, y)) is None or tree.state == 2
            for x, y in self.building_positions
        )
        building_cost = (self._lost_buildings - old_lost) * self.building_loss_penalty
        metrics = self._metrics()
        # Shared outcome reward: tree survival, saved buildings, and no spotting bonus.
        team_reward = metrics["healthy_trees"] - old_healthy - building_cost
        rewards = {key: float(team_reward) for key in rewards}

        self.messages = new_messages
        terminated = terminated or self.upstream.trees_on_fire == 0
        # Suppression above changes the grid after the upstream observation was
        # created. Always refresh so learning sees the actual post-action state.
        raw_observations = self.upstream._get_obs()
        observations = {str(i): raw_observations[i] for i in range(self.agent_count)}
        metrics.update(
            forest_saved=metrics["healthy_trees"],
            time_to_contain=self.upstream.step_count if terminated else None,
            timeout=bool(truncated),
        )
        infos = {key: {**value, **metrics} for key, value in infos.items()}
        return self._observations(observations), rewards, terminated, truncated, infos
