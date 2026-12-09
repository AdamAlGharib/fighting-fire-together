"""Project-specific roles and communication layered over gym-multigrid Wildfire."""

from __future__ import annotations

import inspect
from collections.abc import Iterable
from typing import Any, ClassVar

import gym_multigrid  # noqa: F401 - registers the upstream environment id
import gymnasium as gym
import numpy as np
from gym_multigrid.core.constants import STATE_IDX_TO_COLOR_WILDFIRE
from gym_multigrid.envs.wildfire import WildfireEnv
from gymnasium import spaces

FIRE_STAGES = ("1", "2", "3", "random", "random2", "random3")  # randomN: N fires at random tiles
HEALTHY, BURNING, BURNT, NO_TREE = 0, 1, 2, -1
# Movement actions (gym_multigrid WildfireActions); y grows southward.
STILL, NORTH, EAST, SOUTH, WEST = range(5)
MOVE_OFFSETS = {NORTH: (0, -1), EAST: (1, 0), SOUTH: (0, 1), WEST: (-1, 0)}
# Key of the privileged global state in encoded observations (see global_state).
GLOBAL_STATE = "global"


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
    scouting shaping terms, and extinguishers add the coverage shaping term:
    the team's by default, or with ``agent_coverage`` each extinguisher's own
    difference reward (its marginal effect on the coverage loss).
    ``info["task_reward"]`` is the unshaped outcome to compare runs on.

    With ``share_positions`` (and communication on), extinguishers also
    broadcast their positions; each one then observes, per scout report, how
    many teammates are closer to the reported fire than itself.

    Buildings are 1x1 by default; ``building_shapes`` (e.g. ``[(2, 2), (2, 3), (1, 2)]``)
    places one rectangular building per (width, height) instead. A building is lost
    once any of its tiles burns, or is still burning at the step limit.
    ``building_clearance`` c keeps every building tile at least c tiles (Chebyshev) from
    where fires start (fixed ignition tiles; random-stage fires are drawn away from
    buildings) and leaves a gap of at least c tiles between buildings. The default 1
    only keeps fires off building tiles and buildings from touching.

    With ``scouts_always_move``, scouts cannot choose STILL (a drone patrols; a move
    into a wall is masked, so it turns instead of stopping).

    Variants (subclasses with their own ``variant`` name, e.g. reports.py)
    change the scout reports; ``make_env`` builds one from a config.
    """

    variant: ClassVar[str] = "default"
    variants: ClassVar[dict[str, type[FightingFireTogetherEnv]]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        FightingFireTogetherEnv.variants[cls.variant] = cls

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
        agent_coverage: bool = False,
        share_positions: bool = False,
        building_shapes: list | tuple | None = None,
        scouts_always_move: bool = False,
        building_clearance: int = 1,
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
        self.extinguishers_update_scout_memory = communication_enabled
        self.building_shapes = (
            None if building_shapes is None else [tuple(map(int, shape)) for shape in building_shapes]
        )
        if self.building_shapes and any(w < 1 or h < 1 for w, h in self.building_shapes):
            raise ValueError("building_shapes must be (width, height) pairs of at least 1")
        self.building_count = len(self.building_shapes) if self.building_shapes else max(0, building_count)
        if building_clearance < 1:
            raise ValueError("building_clearance must be at least 1")
        self.building_clearance = int(building_clearance)
        self.scouts_always_move = scouts_always_move
        self.buildings: list[frozenset[tuple[int, int]]] = []
        self.building_loss_penalty = building_loss_penalty
        self.coverage_weight = coverage_weight
        self.shaping_gamma = shaping_gamma
        self.explore_weight = explore_weight
        self.spot_weight = spot_weight
        self.stale_after = stale_after
        self.scout_coverage_weight = scout_coverage_weight
        self.random_spawn = random_spawn
        self.agent_coverage = agent_coverage
        self.share_positions = share_positions
        self.messages = np.zeros((scout_count, 3), dtype=np.int64)
        self.building_positions: set[tuple[int, int]] = set()
        self._lost_buildings = 0
        self._coverage_loss = 0.0
        self._coverage_without = np.zeros(extinguisher_count)  # Loss without each one.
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
                # 1 for each valid move: STILL, moves that stay inside the walls, and
                # only STILL on steps where the agent cannot move (see action_mask).
                "action_mask": spaces.MultiBinary(len(MOVE_OFFSETS) + 1),
            }
        )
        if share_positions:
            # Per scout report: how many other extinguishers are closer to it
            # (0 = this agent is the closest; ties go to the lower agent id).
            agent_observation["closer_teammates"] = spaces.MultiDiscrete(
                np.full(scout_count, extinguisher_count)
            )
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
        policy can then repeat it forever, so policies never choose one. On steps
        where the agent cannot move (extinguishers on odd steps) only STILL is
        valid: the choice has no effect, so a learner must not be credited for it,
        and the mask tells the agent which steps count.
        """
        mask = np.zeros(len(MOVE_OFFSETS) + 1, dtype=np.int8)
        mask[STILL] = 1
        if agent_index not in self.moving_agents():
            return mask
        x, y = self.agent_position(agent_index)
        for action, (dx, dy) in MOVE_OFFSETS.items():
            mask[action] = 1 <= x + dx <= self.size - 2 and 1 <= y + dy <= self.size - 2
        if self.scouts_always_move and agent_index < self.scout_count and mask[1:].any():
            mask[STILL] = 0
        return mask

    def set_fire_stage(self, stage: str, alpha: float | None = None) -> None:
        """Switch the ignition layout (and optionally spread rate) from the next reset.

        Map size, buildings, the spawn rule, and reignition cooldown stay fixed, so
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

    def symbol_count(self, agent: str) -> int:
        """Number of symbols the actor may choose; zero for movement-only actors."""
        return 0

    def policy_action(self, actions: dict[str, Any]) -> dict[str, Any]:
        """Translate the learner's action IDs into an environment action."""
        return self.joint_action({key: int(action) for key, action in actions.items()})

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
        fires they have no way of knowing about. The meta-map variant (reports.py)
        adds the fires in the team's shared memory.
        """
        visible = np.zeros((self.size, self.size), dtype=bool)
        for i in range(self.scout_count, self.agent_count):
            visible |= self._world_view(i)
        ys, xs = np.nonzero((self.tree_states() == BURNING) & visible)
        known = set(zip(xs.tolist(), ys.tolist(), strict=True))
        known.update(self.reported_fire_positions())
        return sorted(known)

    def reported_fire_positions(self) -> set[tuple[int, int]]:
        """Fire coordinates explicitly carried by the current reports."""
        if not self.communication_enabled:
            return set()
        return {(int(x), int(y)) for has_target, x, y in self.messages[:, :3] if has_target}

    def reward_groups(self) -> dict[str, list[int]]:
        """Agents that always receive the same reward (one critic each in MAPPO)."""
        scouts = list(range(self.scout_count))
        extinguishers = list(range(self.scout_count, self.agent_count))
        if self.agent_coverage:
            return {"scouts": scouts, **{f"extinguisher_{i}": [i] for i in extinguishers}}
        return {"scouts": scouts, "extinguishers": extinguishers}

    def coverage_loss(self) -> float:
        """Extinguishers: known fires (``coverage_targets``) against each 3x3 suppression square."""
        extinguishers = range(self.scout_count, self.agent_count)
        return self._coverage(extinguishers, self.coverage_targets(), reach=1)

    def coverage_loss_without(self) -> np.ndarray:
        """Coverage loss with each extinguisher removed (0 if it is the only one).

        ``coverage_loss_without()[k] - coverage_loss()`` is the coverage that
        extinguisher k alone provides: only targets it is closest to depend on its
        position, so crediting it with that amount rewards exactly its own part.
        With a single extinguisher its difference reward equals the team's.
        """
        extinguishers = list(range(self.scout_count, self.agent_count))
        if len(extinguishers) == 1:
            return np.zeros(1)
        targets = self.coverage_targets()
        return np.asarray(
            [
                self._coverage([j for j in extinguishers if j != i], targets, reach=1)
                for i in extinguishers
            ]
        )

    @staticmethod
    def _moves_to_cover(agent: tuple[int, int], target: tuple[int, int], reach: int) -> int:
        dx, dy = abs(target[0] - agent[0]), abs(target[1] - agent[1])
        return max(0, dx - reach) + max(0, dy - reach)

    def closer_teammates(self, agent_index: int) -> np.ndarray:
        """Per scout report: extinguishers closer to the reported fire than this one.

        Computed from the broadcast positions. Distance is moves until the fire is
        inside the suppression square; ties go to the lower agent id, so every
        report has exactly one extinguisher with 0. Zero where there is no report.
        """
        result = np.zeros(len(self.messages), dtype=np.int64)
        others = [j for j in range(self.scout_count, self.agent_count) if j != agent_index]
        for r, (has_target, x, y) in enumerate(self.messages[:, :3]):
            if not has_target:
                continue
            target = (int(x), int(y))
            mine = (self._moves_to_cover(self.agent_position(agent_index), target, 1), agent_index)
            result[r] = sum(
                (self._moves_to_cover(self.agent_position(j), target, 1), j) < mine
                for j in others
            )
        return result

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

    def report_features(self, messages: np.ndarray) -> np.ndarray:
        """Extra per-report inputs for the actors, beyond [has_target, dx, dy] (none here)."""
        return np.zeros((len(messages), 0), dtype=np.float32)

    def encode_reports(self, messages: np.ndarray, position: np.ndarray) -> np.ndarray:
        """Encode coordinate reports relative to the receiver for the actor."""
        messages = messages.astype(np.float32)
        has_target = messages[:, :1]
        offsets = has_target * (messages[:, 1:3] - position) / (self.size - 1)
        return np.concatenate([has_target, offsets, self.report_features(messages)], axis=1)

    def global_state(self) -> np.ndarray | None:
        """Privileged state for centralized critics; None when the variant has none."""
        return None

    def _read_messages(self, action: dict[str, Any]) -> np.ndarray:
        """This step's reports from the joint action, one row per report."""
        if not self.communication_enabled:
            return np.zeros_like(self.messages)
        if not self.action_space["messages"].contains(action.get("messages")):
            raise ValueError("messages must contain [has_target, global_x, global_y] per scout")
        messages = np.asarray(
            [action["messages"][str(i)] for i in range(self.scout_count)], dtype=np.int64
        )
        messages[messages[:, 0] == 0] = 0  # Coordinates mean nothing without a target.
        return messages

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
        if self.extinguishers_update_scout_memory:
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

    def _memory_observation(
        self, last_seen: np.ndarray | None = None, known_fire: np.ndarray | None = None
    ) -> np.ndarray:
        """A memory as scouts observe it: known fire and staleness of every interior cell
        (default: the shared memory)."""
        last_seen = self._last_seen if last_seen is None else last_seen
        known_fire = self._known_fire if known_fire is None else known_fire
        age = np.where(last_seen < 0, self.stale_after, self.upstream.step_count - last_seen)
        staleness = np.minimum(age / self.stale_after, 1.0)
        inner = slice(1, self.size - 1)
        return np.concatenate(
            (known_fire[inner, inner].ravel(), staleness[inner, inner].ravel())
        ).astype(np.float32)

    def _scout_memory(self, scout: int, shared: np.ndarray) -> np.ndarray:
        """What scout ``scout`` observes: the shared memory (variants may keep a private one)."""
        return shared

    # --- Scenario setup --------------------------------------------------------------
    def _set_curriculum_ignitions(self) -> None:
        trees = self.upstream.unburnt_trees
        if self.fire_stage.startswith("random"):
            # "random": one ignition, as in stage 1; "randomN": N ignitions. Use Gym's seeded
            # RNG to pick the tiles (one draw for "random", so its episodes are unchanged).
            count = int(self.fire_stage[len("random"):] or 1)
            near = self._near_buildings()
            tiles = [
                tuple(tree.pos)
                for tree in trees
                if not tree.agent_above and tuple(tree.pos) not in near
            ]
            if len(tiles) < count:
                raise ValueError("Random fire stage needs tiles without an agent or building")
            if count == 1:
                burning = {tiles[int(self.upstream.np_random.integers(len(tiles)))]}
            else:
                picks = self.upstream.np_random.choice(len(tiles), size=count, replace=False)
                burning = {tiles[int(k)] for k in picks}
        else:
            burning = set(self._fixed_ignitions[: int(self.fire_stage)])
        for tree in trees:
            x, y = map(int, tree.pos)
            self._set_tree_state(x, y, int((x, y) in burning))
        self.upstream.trees_on_fire = len(burning)

    def _near_buildings(self) -> set[tuple[int, int]]:
        """Tiles closer than ``building_clearance`` to a building: no fire may start there."""
        reach = range(-self.building_clearance + 1, self.building_clearance)
        return {(x + dx, y + dy) for x, y in self.building_positions for dx in reach for dy in reach}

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
        c = self.building_clearance
        if c > 1:
            if self.fire_stage is not None:
                starts = list(self._fixed_ignitions)
            else:
                ys, xs = np.nonzero(self.tree_states() == BURNING)
                starts = list(zip(xs.tolist(), ys.tolist(), strict=True))
            tiles = [(x, y) for x, y in tiles
                     if all(max(abs(x - sx), abs(y - sy)) >= c for sx, sy in starts)]
        if self.building_shapes is None and c == 1:
            self.buildings = [frozenset({tile}) for tile in sorted(tiles[: self.building_count])]
        else:
            self.buildings = self._place_rectangles(tiles)
        self.building_positions = set().union(*self.buildings) if self.buildings else set()
        self._lost_buildings = 0

    def _place_rectangles(self, tiles: list[tuple[int, int]]) -> list[frozenset[tuple[int, int]]]:
        """One rectangle per shape, anchored at the first allowed tile in the given order.

        A footprint must lie inside the walls, use only allowed tiles (no fixed ignition,
        no initial fire), and keep a gap of ``building_clearance`` tiles to the other buildings.
        """
        allowed, buildings, taken = set(tiles), [], set()
        shapes = self.building_shapes or [(1, 1)] * self.building_count
        reach = range(-self.building_clearance, self.building_clearance + 1)
        for width, height in shapes:
            for x, y in tiles:
                footprint = {(x + i, y + j) for i in range(width) for j in range(height)}
                halo = {(fx + dx, fy + dy) for fx, fy in footprint for dx in reach for dy in reach}
                if footprint <= allowed and not halo & taken:
                    buildings.append(frozenset(footprint))
                    taken |= footprint
                    break
            else:
                raise ValueError(f"no room for a {width}x{height} building")
        return buildings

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
                "memory": self._scout_memory(i, memory) if is_scout else np.zeros_like(memory),
                "position": np.asarray((x, y), dtype=np.int64),
                "action_mask": self.action_mask(i),
            }
            if self.share_positions:
                result[str(i)]["closer_teammates"] = (
                    self.closer_teammates(i)
                    if self.communication_enabled and not is_scout
                    else np.zeros(self.observation_space["0"]["closer_teammates"].shape, dtype=np.int64)
                )
        return result

    def _metrics(self, states: np.ndarray) -> dict[str, Any]:
        return {
            "healthy_trees": int((states == HEALTHY).sum()),
            "burnt_trees": self.upstream.burnt_trees,
            "burning_trees": self.upstream.trees_on_fire,
            "buildings_saved": len(self.buildings) - self._lost_buildings,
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
        self._place_buildings()
        if self.random_spawn:
            self._spawn_agents()
        if self.fire_stage is not None:
            self._set_curriculum_ignitions()
        states = self.tree_states()
        self._healthy = int((states == HEALTHY).sum())
        self._coverage_loss = self.coverage_loss()
        if self.agent_coverage:
            self._coverage_without = self.coverage_loss_without()
        self._last_seen.fill(-1)
        self._known_fire.fill(False)
        self._update_memory(states)  # The initial sighting is free: no reward at reset.
        self._scout_coverage_loss = self.scout_coverage_loss()
        return self._observations(), {**info, **self._metrics(states)}

    def step(self, action: dict[str, Any]):
        moves = dict(action["moves"])
        new_messages = self._read_messages(action)

        # Extinguishers move every other step; scouts can move at every step.
        movers = self.moving_agents()
        for i in range(self.agent_count):
            if i not in movers:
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
            any(states[y, x] == BURNT or (truncated and states[y, x] == BURNING) for x, y in building)
            for building in self.buildings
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
        # Difference rewards: the team term minus what it would have been without
        # extinguisher k. Still potential-based, with phi_k = L_without_k - L.
        extinguisher_shaping = np.full(self.extinguisher_count, coverage_shaping)
        if self.agent_coverage:
            old_without = self._coverage_without
            self._coverage_without = (
                np.zeros(self.extinguisher_count) if ended else self.coverage_loss_without()
            )
            extinguisher_shaping -= self.coverage_weight * (
                old_without - self.shaping_gamma * self._coverage_without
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
                task_reward
                + (
                    scout_shaping
                    if i < self.scout_count
                    else extinguisher_shaping[i - self.scout_count]
                )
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


FightingFireTogetherEnv.variants["default"] = FightingFireTogetherEnv


def base_env_config(config: dict[str, Any]) -> dict[str, Any]:
    """The part of a (variant's) environment config the base environment accepts.

    For references such as random movement and the oracle, which play the same episodes in
    the base environment: variant-only options (``variant``, report options) are
    dropped. Derived from the base constructor, so new variant options need no list update.
    """
    accepted = inspect.signature(FightingFireTogetherEnv.__init__).parameters
    return {key: value for key, value in config.items() if key in accepted}


def make_env(**config: Any) -> FightingFireTogetherEnv:
    """Build the environment variant named by ``config["variant"]`` (default: the base one)."""
    name = config.pop("variant", "default")
    if name == "clusters":
        raise ValueError(
            "variant 'clusters' (fire-cluster reports) was removed; the meta-map now reports fire "
            "tiles (variant 'meta_map'). Runs trained with cluster reports load from commit 199bd7d."
        )
    if name not in FightingFireTogetherEnv.variants:
        raise ValueError(f"unknown environment variant {name!r}")
    return FightingFireTogetherEnv.variants[name](**config)
