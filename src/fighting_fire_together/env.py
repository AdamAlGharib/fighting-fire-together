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

FIRE_STAGES = ("1", "2", "3", "random")
HEALTHY, BURNING, BURNT, NO_TREE = 0, 1, 2, -1
# Movement actions (gym_multigrid WildfireActions); y grows southward.
STILL, NORTH, EAST, SOUTH, WEST = range(5)
MOVE_OFFSETS = {NORTH: (0, -1), EAST: (1, 0), SOUTH: (0, 1), WEST: (-1, 0)}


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

    Agents ``0 .. scout_count-1`` are scouts; the rest are extinguishers. Rewards
    are per agent: every agent gets the shared task reward, scouts add the
    scouting shaping terms, and extinguishers add the coverage shaping term.
    ``info["task_reward"]`` is the unshaped outcome to compare runs on.
    """

    def __init__(
        self,
        *,
        size: int = 17,
        scout_count: int = 2,
        extinguisher_count: int = 3,
        alpha: float = 0.06,
        beta: float = 0.99,
        max_steps: int = 100,
        scout_view_radius: int = 4,
        extinguisher_view_radius: int = 2,
        communication_enabled: bool = True,
        building_count: int = 3,
        fire_stage: str | None = None,
        reignition_cooldown: int | None = None,
        building_loss_penalty: float = 20.0,
        coverage_weight: float = 0.0,
        shaping_gamma: float = 0.99,
        explore_weight: float = 0.0,
        spot_weight: float = 0.0,
        stale_after: int = 20,
        scout_coverage_weight: float = 0.0,
        random_spawn: bool = False,
        observe_previous_move: bool = False,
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
        if min(coverage_weight, explore_weight, spot_weight, scout_coverage_weight) < 0:
            raise ValueError("shaping weights must be nonnegative")
        if not 0.0 <= shaping_gamma <= 1.0:
            raise ValueError("shaping_gamma must be in [0, 1]")
        if stale_after < 1:
            raise ValueError("stale_after must be positive")

        self.size = size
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
        self.coverage_weight = coverage_weight
        self.shaping_gamma = shaping_gamma
        self.explore_weight = explore_weight
        self.spot_weight = spot_weight
        self.stale_after = stale_after
        self.scout_coverage_weight = scout_coverage_weight
        self.random_spawn = random_spawn
        self.observe_previous_move = observe_previous_move
        # Move made on each agent's most recent movement turn (STILL before the first).
        self._previous_moves = np.full(self.agent_count, STILL, dtype=np.int64)
        self.messages = np.zeros((scout_count, 3), dtype=np.int64)
        self.building_positions: set[tuple[int, int]] = set()
        self._lost_buildings = 0
        self._coverage_loss = 0.0
        self._scout_coverage_loss = 0.0
        # Scouts' shared memory in world coordinates [y, x]: when each cell was
        # last observed (-1 = never) and whether it was burning then.
        self._last_seen = np.full((size, size), -1, dtype=np.int64)
        self._known_fire = np.zeros((size, size), dtype=bool)

        upstream_options.setdefault(
            "agent_start_positions",
            tuple((x, y) for y in range(1, size - 1) for x in range(1, size - 1))[
                : self.agent_count
            ],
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
                {str(i): spaces.MultiDiscrete([2, size, size]) for i in range(scout_count)}
            )
        self.action_space = spaces.Dict(action_spaces)
        agent_observation = spaces.Dict(
            {
                "map": spaces.Box(
                    0.0, 1.0, shape=(base.obs_depth * self._map_cells + 1,), dtype=np.float32
                ),
                "buildings": spaces.MultiBinary(self._map_cells),
                # Keep observations structurally stable across comparison modes.
                # Disabled communication has only the neutral value.
                "messages": spaces.MultiDiscrete(
                    np.tile(
                        [2, size, size] if communication_enabled else [1, 1, 1],
                        (scout_count, 1),
                    )
                ),
                # Scouts' shared memory (zeros for extinguishers): channel 0 known
                # fires, channel 1 staleness in [0, 1] (1 = stale or never seen),
                # over the interior in world coordinates.
                "memory": spaces.Box(0.0, 1.0, shape=(2 * interior * interior,), dtype=np.float32),
                # The agent's own global (x, y), so it can act on coordinate messages.
                "position": spaces.MultiDiscrete([size, size]),
                # 1 for each move that stays inside the walls (see action_mask).
                "action_mask": spaces.MultiBinary(len(MOVE_OFFSETS) + 1),
            }
        )
        if observe_previous_move:
            # One-hot of the move made on the agent's last movement turn: the
            # cheapest memory, enough to learn not to undo the previous step.
            agent_observation["previous_move"] = spaces.MultiBinary(len(MOVE_OFFSETS) + 1)
        self.observation_space = spaces.Dict(
            {str(i): agent_observation for i in range(self.agent_count)}
        )

    # --- Public helpers -------------------------------------------------------------
    @property
    def upstream(self) -> CurriculumWildfire:
        return self.env

    @property
    def alpha(self) -> float:
        return self.upstream.alpha

    def agent_position(self, agent_index: int) -> tuple[int, int]:
        x, y = self.upstream.agents[agent_index].pos
        return int(x), int(y)

    def action_mask(self, agent_index: int) -> np.ndarray:
        """Valid movement actions: STILL, plus every move that does not hit a wall.

        Upstream turns a move into a wall into a silent no-op; a deterministic
        policy can then repeat it forever, so policies never choose one.
        """
        x, y = self.agent_position(agent_index)
        mask = np.ones(len(MOVE_OFFSETS) + 1, dtype=np.int8)
        for action, (dx, dy) in MOVE_OFFSETS.items():
            mask[action] = 1 <= x + dx <= self.size - 2 and 1 <= y + dy <= self.size - 2
        return mask

    def set_fire_stage(self, stage: str, alpha: float | None = None) -> None:
        """Switch the ignition layout (and optionally spread rate) from the next reset.

        Map size, buildings, spawn tiles, and reignition cooldown stay fixed, so
        only the fire scenario changes between curriculum stages.
        """
        if stage not in FIRE_STAGES:
            raise ValueError(f"fire_stage must be one of {FIRE_STAGES}")
        if self.fire_stage is None:
            raise ValueError("construct the environment with a fire_stage to switch stages")
        if alpha is not None:
            if not 0.0 <= alpha <= 1.0:
                raise ValueError("alpha must be in [0, 1]")
            self.upstream.alpha = alpha
        self.fire_stage = stage

    def moving_agents(self) -> list[int]:
        """Agents whose move takes effect this step: scouts always, extinguishers every other step."""
        if self.upstream.step_count % 2 == 0:
            return list(range(self.agent_count))
        return list(range(self.scout_count))

    def joint_action(self, moves: dict[str, int]) -> dict[str, Any]:
        """Wrap movement choices with this step's hand-coded scout reports."""
        action: dict[str, Any] = {"moves": moves}
        if self.communication_enabled:
            action["messages"] = self.hand_coded_messages()
        return action

    def hand_coded_messages(self) -> dict[str, np.ndarray]:
        """Report one visible fire's global coordinates per scout before stepping.

        Uses the scout's real view, without broadcasting the scout's location or
        exposing fires outside its view. No state is changed.
        """
        if not self.communication_enabled:
            return {}
        burning = self.tree_states() == BURNING
        messages = {}
        for i in range(self.scout_count):
            ys, xs = np.nonzero(burning & self._world_view(i))
            messages[str(i)] = encode_hand_coded_message(
                zip(xs.tolist(), ys.tolist(), strict=True), self.agent_position(i)
            )
        return messages

    def burning_cells(self) -> list[tuple[int, int]]:
        """Global (x, y) of every burning tile: the true state, for references only."""
        ys, xs = np.nonzero(self.tree_states() == BURNING)
        return list(zip(xs.tolist(), ys.tolist(), strict=True))

    def coverage_targets(self) -> list[tuple[int, int]]:
        """Fires the extinguishers know about, as global (x, y).

        The scouts' latest reports plus burning tiles inside an extinguisher's own
        view. Shaping toward these rewards following what they were told, never
        fires they have no way of knowing about. This is the hook the meta-map
        work replaces with fire-cluster centres.
        """
        visible = np.zeros((self.size, self.size), dtype=bool)
        for i in range(self.scout_count, self.agent_count):
            visible |= self._world_view(i)
        ys, xs = np.nonzero((self.tree_states() == BURNING) & visible)
        known = set(zip(xs.tolist(), ys.tolist(), strict=True))
        if self.communication_enabled:
            known |= {(int(x), int(y)) for has_target, x, y in self.messages if has_target}
        return sorted(known)

    def coverage_loss(self) -> float:
        """Extinguishers: burning tiles against each 3x3 suppression square."""
        extinguishers = range(self.scout_count, self.agent_count)
        return self._coverage(extinguishers, self.coverage_targets(), reach=1)

    def scout_coverage_loss(self) -> float:
        """Scouts: stale cells (see stale_after) against each scout's view."""
        ys, xs = np.nonzero(self._stale_cells())
        targets = list(zip(xs.tolist(), ys.tolist(), strict=True))
        return self._coverage(range(self.scout_count), targets, reach=self.scout_view_radius)

    def _coverage(self, agent_indices: Iterable[int], targets: list, reach: int) -> float:
        """Coverage loss: L = sum over targets of the distance from the closest agent.

        Distance is the number of moves the agent needs before the target is within
        ``reach`` on both axes (its suppression square or view), so covered targets
        cost 0. Only the closest agent counts per target, so a second agent heading
        for a covered target never lowers L: agents gain by spreading over targets.
        """
        if not targets:
            return 0.0
        agents = np.asarray([self.agent_position(i) for i in agent_indices])
        offsets = np.abs(np.asarray(targets)[:, None, :] - agents[None, :, :])
        moves = np.clip(offsets - reach, 0, None).sum(axis=-1)
        return float(moves.min(axis=1).sum())

    # --- Grid state and visibility ---------------------------------------------------
    def tree_states(self) -> np.ndarray:
        """Tree state of every world cell [y, x]; NO_TREE for walls."""
        states = np.full((self.size, self.size), NO_TREE, dtype=np.int8)
        for obj in self.upstream.helper_grid.grid:
            if obj is not None and obj.type == "tree":
                x, y = obj.pos
                states[y, x] = obj.state
        return states

    def _set_tree_state(self, x: int, y: int, state: int) -> None:
        for grid in (self.upstream.helper_grid, self.upstream.grid):
            tree = grid.get(x, y)
            if tree is not None and tree.type == "tree":
                tree.state = state
                tree.color = STATE_IDX_TO_COLOR_WILDFIRE[state]

    def view_radius(self, agent_index: int) -> int:
        if agent_index < self.scout_count:
            return self.scout_view_radius
        return self.extinguisher_view_radius

    def _world_view(self, agent_index: int) -> np.ndarray:
        """Boolean [y, x] mask of interior cells inside the agent's square view."""
        x, y = self.agent_position(agent_index)
        r = self.view_radius(agent_index)
        last = self.size - 2
        mask = np.zeros((self.size, self.size), dtype=bool)
        mask[max(1, y - r) : min(last, y + r) + 1, max(1, x - r) : min(last, x + r) + 1] = True
        return mask

    def _ego_offsets(self, agent_index: int) -> tuple[np.ndarray, np.ndarray]:
        """True (dy, dx) offset of each slot in upstream's ego-centred wrapped layout.

        Upstream stores the cell at offset d in slot d mod side; decoding the slot
        keeps cells across a wall from counting as nearby.
        """
        x, y = self.agent_position(agent_index)
        slots = np.arange(self._map_side)

        def decode(origin: int) -> np.ndarray:
            return np.where(origin + slots <= self.size - 1, slots, slots - self._map_side)

        return decode(y), decode(x)

    def _ego_view(self, agent_index: int) -> np.ndarray:
        """Visibility mask in upstream's ego-centred [row, col] layout."""
        dy, dx = self._ego_offsets(agent_index)
        r = self.view_radius(agent_index)
        return (np.abs(dy)[:, None] <= r) & (np.abs(dx)[None, :] <= r)

    # --- Scouts' shared memory -------------------------------------------------------
    def _update_memory(self, states: np.ndarray) -> tuple[int, int]:
        """Refresh scouts' shared memory; return (stale cells scanned, new fires spotted).

        Only scout views earn scouting credit. Extinguisher views also refresh the
        memory when communication is on: that is how a cleared fire gets reported.
        """
        step = self.upstream.step_count
        burning = states == BURNING
        scout_view = np.zeros_like(burning)
        for i in range(self.scout_count):
            scout_view |= self._world_view(i)
        stale = self._stale_cells()
        explored = int((scout_view & stale).sum())
        # Only discoveries count: fire in a cell nobody has observed recently. Fire
        # that spreads or reignites under watch earns nothing, so a scout is not
        # paid to stay and watch one fire.
        spotted = int((scout_view & burning & stale).sum())

        observed = scout_view.copy()
        if self.communication_enabled:
            for i in range(self.scout_count, self.agent_count):
                observed |= self._world_view(i)
        self._last_seen[observed] = step
        self._known_fire[observed] = burning[observed]
        return explored, spotted

    def _stale_cells(self) -> np.ndarray:
        """Interior cells [y, x] never observed or not observed for stale_after steps."""
        age = self.upstream.step_count - self._last_seen
        stale = (self._last_seen < 0) | (age >= self.stale_after)
        stale[[0, -1], :] = False  # Walls are never targets.
        stale[:, [0, -1]] = False
        return stale

    def _memory_observation(self) -> np.ndarray:
        age = np.where(
            self._last_seen < 0, self.stale_after, self.upstream.step_count - self._last_seen
        )
        staleness = np.minimum(age / self.stale_after, 1.0)
        inner = slice(1, self.size - 1)
        return np.concatenate(
            (self._known_fire[inner, inner].ravel(), staleness[inner, inner].ravel())
        ).astype(np.float32)

    # --- Scenario setup --------------------------------------------------------------
    def _set_curriculum_ignitions(self) -> None:
        trees = self.upstream.unburnt_trees
        if self.fire_stage == "random":
            # One ignition, as in stage 1. Use Gym's seeded RNG to pick its tile.
            tiles = [
                tuple(tree.pos)
                for tree in trees
                if not tree.agent_above and tuple(tree.pos) not in self.building_positions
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

    def _spawn_agents(self) -> None:
        """Put agents on distinct random tiles: no building, fire, or fixed ignition tile."""
        base = self.upstream
        states = self.tree_states()
        # In stage mode the upstream fire is replaced afterwards, so any tree will do.
        open_tiles = states == HEALTHY if self.fire_stage is None else states != NO_TREE
        blocked = self.building_positions | set(self._fixed_ignitions)
        ys, xs = np.nonzero(open_tiles)
        tiles = [tile for tile in zip(xs.tolist(), ys.tolist(), strict=True) if tile not in blocked]
        chosen = base.np_random.choice(len(tiles), size=self.agent_count, replace=False)
        for agent in base.agents:  # Lift everyone first so new tiles never collide.
            tree = base.helper_grid.get(*agent.pos)
            tree.agent_above = False
            base.grid.set(*agent.pos, tree)
        for agent, index in zip(base.agents, chosen, strict=True):
            x, y = tiles[int(index)]
            base.helper_grid.get(x, y).agent_above = True
            base.grid.set(x, y, agent)
            agent.pos = np.asarray((x, y))

    def _place_buildings(self) -> None:
        if self.fire_stage is not None:
            # Fixed across stages: the same tiles for every curriculum scenario.
            tiles = sorted(
                tuple(map(int, tree.pos))
                for tree in self.upstream.unburnt_trees
                if tuple(tree.pos) not in self._fixed_ignitions
            )
            np.random.default_rng(0).shuffle(tiles)
        else:
            ys, xs = np.nonzero(self.tree_states() == HEALTHY)
            tiles = list(zip(xs.tolist(), ys.tolist(), strict=True))
            self.upstream.np_random.shuffle(tiles)
        self.building_positions = set(tiles[: self.building_count])
        self._lost_buildings = 0

    # --- Observations ----------------------------------------------------------------
    def _observations(self) -> dict[str, Any]:
        # Upstream builds ego-centred maps; suppression may have changed the grid
        # since its step, so always rebuild from the current state.
        raw = self.upstream._get_obs()
        buildings = np.zeros((self.size, self.size), dtype=bool)
        for x, y in self.building_positions:
            buildings[y, x] = True
        memory = self._memory_observation()
        heard = self.messages.copy() if self.communication_enabled else np.zeros_like(self.messages)
        result = {}
        for i in range(self.agent_count):
            x, y = self.agent_position(i)
            dy, dx = self._ego_offsets(i)
            view = self._ego_view(i)
            layers = raw[i][:-1].reshape(-1, self._map_side, self._map_side).copy()
            layers[:, ~view] = 0
            is_scout = i < self.scout_count
            result[str(i)] = {
                "map": np.concatenate((layers.ravel(), raw[i][-1:])).astype(np.float32),
                "buildings": (buildings[np.ix_(y + dy, x + dx)] & view).astype(np.int8).ravel(),
                "messages": np.zeros_like(heard) if is_scout else heard,
                "memory": memory if is_scout else np.zeros_like(memory),
                "position": np.asarray((x, y), dtype=np.int64),
                "action_mask": self.action_mask(i),
            }
            if self.observe_previous_move:
                result[str(i)]["previous_move"] = np.eye(len(MOVE_OFFSETS) + 1, dtype=np.int8)[
                    self._previous_moves[i]
                ]
        return result

    def _metrics(self, states: np.ndarray) -> dict[str, Any]:
        return {
            "healthy_trees": int((states == HEALTHY).sum()),
            "burnt_trees": self.upstream.burnt_trees,
            "burning_trees": self.upstream.trees_on_fire,
            "buildings_saved": len(self.building_positions) - self._lost_buildings,
            "steps": self.upstream.step_count,
            "coverage_loss": self._coverage_loss,
            "scout_coverage_loss": self._scout_coverage_loss,
        }

    # --- Episode loop ----------------------------------------------------------------
    def reset(self, **kwargs: Any):
        self.upstream.protected_through.clear()
        _, info = self.upstream.reset(**kwargs)
        for i in range(self.scout_count):
            self.upstream.agents[i].color = "white"
        self.messages.fill(0)
        self._previous_moves.fill(STILL)
        self._place_buildings()
        if self.random_spawn:
            self._spawn_agents()
        if self.fire_stage is not None:
            self._set_curriculum_ignitions()
        states = self.tree_states()
        self._healthy = int((states == HEALTHY).sum())
        self._coverage_loss = self.coverage_loss()
        self._last_seen.fill(-1)
        self._known_fire.fill(False)
        self._update_memory(states)  # The initial sighting is free: no reward at reset.
        self._scout_coverage_loss = self.scout_coverage_loss()
        return self._observations(), {**info, **self._metrics(states)}

    def step(self, action: dict[str, Any]):
        moves = dict(action["moves"])
        if self.communication_enabled:
            if not self.action_space["messages"].contains(action.get("messages")):
                raise ValueError("messages must contain [has_target, global_x, global_y] per scout")
            new_messages = np.asarray(
                [action["messages"][str(i)] for i in range(self.scout_count)], dtype=np.int64
            )
            # Coordinates have no meaning when has_target is false.
            new_messages[new_messages[:, 0] == 0] = 0
        else:
            new_messages = np.zeros_like(self.messages)

        # Extinguishers move every other step; scouts can move at every step.
        movers = self.moving_agents()
        for i in range(self.agent_count):
            if i in movers:
                self._previous_moves[i] = int(moves[str(i)])
            else:
                moves[str(i)] = STILL

        old_lost = self._lost_buildings
        _, _, terminated, truncated, infos = self.upstream.step(moves)

        protected = self.upstream.protected_through
        step = self.upstream.step_count
        for pos, expiry in tuple(protected.items()):
            if expiry <= step:
                del protected[pos]

        # Extinguishers clear every burning tile in their 3x3 square. Agents never
        # stand on walls, so the square is always inside the grid.
        states = self.tree_states()
        for i in range(self.scout_count, self.agent_count):
            x, y = self.agent_position(i)
            for row, col in np.argwhere(states[y - 1 : y + 2, x - 1 : x + 2] == BURNING):
                tx, ty = x - 1 + int(col), y - 1 + int(row)
                self._set_tree_state(tx, ty, HEALTHY)
                states[ty, tx] = HEALTHY
                self.upstream.trees_on_fire -= 1
                if self.reignition_cooldown:
                    protected[tx, ty] = step + self.reignition_cooldown

        terminated = terminated or self.upstream.trees_on_fire == 0
        truncated = bool(truncated) and not terminated
        # A building is lost once burnt. At the step limit, one still burning
        # counts as lost too: the episode ends before it could be saved.
        self._lost_buildings = sum(
            bool(states[y, x] == BURNT or (truncated and states[y, x] == BURNING))
            for x, y in self.building_positions
        )
        building_cost = (self._lost_buildings - old_lost) * self.building_loss_penalty
        healthy = int((states == HEALTHY).sum())
        task_reward = healthy - self._healthy - building_cost
        self._healthy = healthy

        # Potential-based shaping with phi(s) = -coverage loss: adds
        # w * (gamma * phi(s') - phi(s)), which leaves the optimal policy unchanged
        # (Ng et al., 1999). Episode ends (incl. the step limit) have zero potential.
        ended = terminated or truncated
        self.messages = new_messages  # Delivered with this step's observations.
        old_coverage = self._coverage_loss
        self._coverage_loss = 0.0 if ended else self.coverage_loss()
        coverage_shaping = self.coverage_weight * (
            old_coverage - self.shaping_gamma * self._coverage_loss
        )
        explored, spotted = self._update_memory(states)
        old_scout_coverage = self._scout_coverage_loss
        self._scout_coverage_loss = 0.0 if ended else self.scout_coverage_loss()
        scout_shaping = (
            self.explore_weight * explored
            + self.spot_weight * spotted
            + self.scout_coverage_weight
            * (old_scout_coverage - self.shaping_gamma * self._scout_coverage_loss)
        )
        rewards = {
            str(i): float(
                task_reward + (scout_shaping if i < self.scout_count else coverage_shaping)
            )
            for i in range(self.agent_count)
        }

        metrics = {
            **self._metrics(states),
            "forest_saved": healthy,
            "time_to_contain": step if terminated else None,
            "timeout": truncated,
            "task_reward": float(task_reward),
            "coverage_shaping": float(coverage_shaping),
            "scout_shaping": float(scout_shaping),
            "explored_cells": explored,
            "spotted_fires": spotted,
        }
        infos = {key: {**value, **metrics} for key, value in infos.items()}
        return self._observations(), rewards, terminated, truncated, infos
