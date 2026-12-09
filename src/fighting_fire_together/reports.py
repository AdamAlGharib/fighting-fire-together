"""The meta-map: scouts report remembered fire tiles (report notes 4.10, 4.20).

Scouts broadcast up to ``report_slots`` fire tiles, each ``[has_target, x, y]`` (the format of
the base environment's one-tile reports), nearest a scout first (Manhattan distance, ties by
(y, x)), taken from:

- ``report_source="memory"``: the scouts' shared memory of known fires (the team meta-map). A
  fire stays reported after the scout moves on, so the scout is free to search elsewhere.
- ``report_source="view"``: the fires the scouts see right now.

Message modes (``message_mode``, the communication study):

- ``"hand-coded"`` (default with communication on): the tile reports above.
- ``"learned"``: each scout sends one of ``symbol_count`` symbols per step, chosen by its policy
  together with its move; extinguishers receive one one-hot row per scout on the next step. The
  symbols have no built-in meaning. Position sharing (``closer_teammates``) needs coordinates, so
  it stays zero. With ``held_messages``, symbol 0 is silence and each extinguisher keeps every
  scout's last other symbol, with its age (steps / ``max_steps``, at most 1) and the offset from
  the extinguisher to where the scout was when it sent it, as a radio call carries the caller's
  location. A symbol can then mean "fire near me", and it is not lost after one step (the actors
  have no memory). The symbols still have no built-in meaning. ``sender_positions=False`` leaves
  out the sender's position (held messages then carry symbol and age only). With ``pointing``
  (held messages, 10 symbols) a symbol points instead of naming: symbol k = 1..9 points at the
  centre of block k of the scout's view split into 3 x 3 blocks of 3 x 3 tiles (row by row from
  the top left), and the message carries that tile instead of the scout's position. When and
  where to point is learned; the geometry is built in, as for a gesture (Mordatch & Abbeel, 2018:
  agents point when they have no language).
- ``"none"`` (``communication_enabled=False``): no messages, and no shared map either: each scout
  observes a private memory of what it has seen itself.

The shared memory (the meta-map) holds the team's knowledge: every agent's view, in every mode.
With messages (hand-coded or learned) the scouts observe it; without, they observe their private
memories instead. The training signals come from the shared memory in every mode: the scouts'
search rewards, the coverage targets, the critic's global state (and the behaviour measures), so
shaping and critic are the same across modes and only what the agents observe differs. With
hand-coded messages everything is exactly as before the modes existed.

Extinguisher coverage targets are every fire tile the team knows about. With
``global_critic_state`` the environment also exposes a privileged global state for centralized
critics (algorithm ``mappo_global``) and QMIX's mixer; actors never see it.

Until commit 199bd7d reports, coverage targets and the global state grouped fire into clusters
(variant ``"clusters"``); plain tiles performed the same (report notes 4.20), so clustering was
removed. Checkpoints trained with clusters load only from that commit.

Houses (report notes 4.17): with ``threat_reports`` each report also carries how close the tile
is to the nearest building, ``1 / (1 + d)`` with ``d`` the Chebyshev distance in tiles (building
locations are map knowledge).

Select with ``variant="meta_map"`` in the environment config (``env.make_env``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from .env import BURNING, BURNT, FightingFireTogetherEnv

REPORT_SOURCES = ("view", "memory")
MESSAGE_MODES = ("none", "hand-coded", "learned")
POINTS = 9  # Pointing: 3 x 3 blocks of the scout's view.


def cells_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """(x, y) of every True cell in a [y, x] mask."""
    ys, xs = np.nonzero(mask)
    return list(zip(xs.tolist(), ys.tolist(), strict=True))


class MetaMapEnv(FightingFireTogetherEnv):
    variant = "meta_map"

    def __init__(
        self,
        *,
        report_source: str = "memory",
        report_slots: int = 3,
        global_critic_state: bool = False,
        threat_reports: bool = False,
        message_mode: str | None = None,
        symbol_count: int = 5,
        held_messages: bool = False,
        sender_positions: bool = True,
        pointing: bool = False,
        **kwargs: Any,
    ) -> None:
        if report_source not in REPORT_SOURCES:
            raise ValueError(f"report_source must be one of {REPORT_SOURCES}")
        if report_slots < 1:
            raise ValueError("report_slots must be >= 1")
        if message_mode is None:  # Runs from before the modes existed.
            message_mode = "hand-coded" if kwargs.get("communication_enabled", True) else "none"
        if message_mode not in MESSAGE_MODES:
            raise ValueError(f"message_mode must be one of {MESSAGE_MODES}")
        communication = kwargs.setdefault("communication_enabled", message_mode != "none")
        if (message_mode != "none") != communication:
            raise ValueError("message_mode 'none' means communication_enabled=False, and only it")
        if message_mode == "learned" and symbol_count < 2:
            raise ValueError("learned messages need symbol_count >= 2")
        if threat_reports and message_mode == "learned":
            raise ValueError("threat_reports needs coordinate reports, not learned symbols")
        if held_messages and message_mode != "learned":
            raise ValueError("held_messages applies to learned messages")
        if not sender_positions and not held_messages:
            raise ValueError("sender_positions applies to held messages")
        if pointing and not (held_messages and sender_positions and symbol_count == POINTS + 1):
            raise ValueError(f"pointing needs held messages with positions and {POINTS + 1} symbols")
        self.report_source = report_source
        self.report_slots = report_slots
        self.global_critic_state = global_critic_state
        self.threat_reports = threat_reports
        self.message_mode = message_mode
        self.symbols = symbol_count if message_mode == "learned" else 0
        self.held_messages = held_messages
        self.sender_positions = sender_positions
        self.pointing = pointing
        super().__init__(**kwargs)

        # The shared memory is the team's knowledge in every mode (every agent's view; with
        # messages that was already so). Without messages each scout observes a private memory.
        self.extinguishers_update_scout_memory = True
        self.private_memory = message_mode == "none"
        if self.private_memory:
            self._own_last_seen = np.full((self.scout_count, self.size, self.size), -1, np.int64)
            self._own_known_fire = np.zeros((self.scout_count, self.size, self.size), dtype=bool)
        self._critic_reports = np.zeros((report_slots, 3), dtype=np.int64)

        learned = message_mode == "learned"
        if held_messages:  # Per scout: one-hot symbol, age[, sender (x, y) when sent].
            width = self.symbols + (3 if sender_positions else 1)
            self.messages = np.zeros((self.scout_count, width), dtype=np.float32)
        else:
            self.messages = np.zeros(
                (self.scout_count, self.symbols) if learned else (report_slots, 3), dtype=np.int64
            )
        report = [2, self.size, self.size]
        if learned:
            sent = spaces.Dict({str(i): spaces.Discrete(self.symbols)
                                for i in range(self.scout_count)})
            self.action_space = spaces.Dict({**self.action_space.spaces, "messages": sent})
        elif self.communication_enabled:
            self.action_space = spaces.Dict(
                {
                    **self.action_space.spaces,
                    "messages": spaces.MultiDiscrete(np.tile(report, (report_slots, 1))),
                }
            )
        observation = dict(self.observation_space["0"].spaces)
        observation["messages"] = (
            spaces.Box(0.0, float(self.size - 1), self.messages.shape, np.float32) if held_messages
            else spaces.MultiBinary(self.messages.shape) if learned
            else spaces.MultiDiscrete(
                np.tile(report if self.communication_enabled else [1, 1, 1], (report_slots, 1))
            )
        )
        if self.share_positions:
            observation["closer_teammates"] = spaces.MultiDiscrete(
                np.full(report_slots, self.extinguisher_count)
            )
        self.observation_space = spaces.Dict(
            {str(i): spaces.Dict(observation) for i in range(self.agent_count)}
        )

    # --- Reports ---------------------------------------------------------------------
    def _nearest_tiles(self, known: np.ndarray) -> np.ndarray:
        """``report_slots`` rows ``[1, x, y]`` of known fire tiles nearest a scout (zero rows pad)."""
        reports = np.zeros((self.report_slots, 3), dtype=np.int64)
        scouts = [self.agent_position(i) for i in range(self.scout_count)]

        def distance(tile: tuple[int, int]) -> int:
            return min(abs(tile[0] - x) + abs(tile[1] - y) for x, y in scouts)

        fires = sorted(cells_of(known), key=lambda c: (distance(c), c[1], c[0]))
        for row, (x, y) in zip(reports, fires[: self.report_slots]):
            row[:] = (1, x, y)
        return reports

    def hand_coded_messages(self) -> np.ndarray:
        """The scouts' broadcast: known fire tiles nearest a scout, ``report_slots`` rows."""
        return self._nearest_tiles(self._scout_known_fires())

    def joint_action(self, moves: dict[str, int]) -> dict[str, Any]:
        if self.message_mode != "learned":
            return super().joint_action(moves)
        # Policies without a sender (oracle, random): symbol 0 from every scout.
        return {"moves": moves, "messages": {str(i): 0 for i in range(self.scout_count)}}

    def symbol_count(self, agent: str) -> int:
        return self.symbols if int(agent) < self.scout_count else 0

    def policy_action(self, actions: dict[str, Any]) -> dict[str, Any]:
        """Learned messages: a scout's action ID packs ``move * symbol_count + symbol``."""
        if self.message_mode != "learned":
            return super().policy_action(actions)
        moves = {key: int(action) for key, action in actions.items()}
        symbols = {}
        for i in range(self.scout_count):
            moves[str(i)], symbols[str(i)] = divmod(moves[str(i)], self.symbols)
        return {"moves": moves, "messages": symbols}

    def _read_messages(self, action: dict[str, Any]) -> np.ndarray:
        # The critic's reports: what hand-coded scouts would send now, from the team's knowledge
        # (with hand-coded messages: exactly the messages sent).
        self._critic_reports = self._nearest_tiles(self._scout_known_fires())
        if not self.communication_enabled:
            return np.zeros_like(self.messages)
        if self.message_mode == "learned":
            symbols = action.get("messages")
            if not self.action_space["messages"].contains(symbols):
                raise ValueError(f"messages must hold one symbol from 0 to {self.symbols - 1} "
                                 "per scout")
            if self.held_messages:
                return self._hold(symbols)
            onehot = np.zeros_like(self.messages)
            for key, symbol in symbols.items():
                onehot[int(key), int(symbol)] = 1
            return onehot
        reports = action.get("messages")
        if reports is None or not self.action_space["messages"].contains(
            np.asarray(reports, dtype=np.int64)
        ):
            raise ValueError("messages must be report_slots rows of [has, x, y]")
        reports = np.asarray(reports, dtype=np.int64).copy()
        reports[reports[:, 0] == 0] = 0
        return reports

    def _hold(self, symbols: dict[str, int]) -> np.ndarray:
        """Held messages: age the last ones; a scout's non-zero symbol replaces its row."""
        held = self.messages.copy()
        heard = held[:, : self.symbols].any(axis=1)
        held[heard, self.symbols] = np.minimum(
            1.0, held[heard, self.symbols] + 1.0 / self.upstream.max_steps
        )
        for key, symbol in symbols.items():
            if symbol:  # Symbol 0 is silence: the scout's last message stays.
                row = held[int(key)]
                row[:] = 0
                row[int(symbol)] = 1
                if self.sender_positions:
                    row[self.symbols + 1 :] = self.message_tile(int(key), int(symbol))
        return held

    def message_tile(self, scout: int, symbol: int) -> tuple[int, int]:
        """Where a message is about: the scout's tile, or with ``pointing`` the tile it points at."""
        x, y = self.agent_position(scout)
        if not self.pointing:
            return x, y
        step = (2 * self.scout_view_radius + 1) // 3  # Block size: 3 for the 9 x 9 view.
        row, col = divmod(symbol - 1, 3)
        last = self.size - 2
        return (min(last, max(1, x + (col - 1) * step)), min(last, max(1, y + (row - 1) * step)))

    def reported_fire_positions(self) -> set[tuple[int, int]]:
        return set() if self.message_mode == "learned" else super().reported_fire_positions()

    def encode_reports(self, messages: np.ndarray, position: np.ndarray) -> np.ndarray:
        if self.held_messages:  # Symbol, age, and the sender's offset from this agent.
            encoded = messages.astype(np.float32)  # A copy.
            if not self.sender_positions:
                return encoded
            heard = encoded[:, : self.symbols].any(axis=1, keepdims=True)
            offset = (encoded[:, self.symbols + 1 :] - position) / (self.size - 1)
            encoded[:, self.symbols + 1 :] = np.where(heard, offset, 0.0)
            return encoded
        if self.message_mode == "learned":
            return messages.astype(np.float32)  # One-hot symbol per scout; all zero: none yet.
        return super().encode_reports(messages, position)

    def closer_teammates(self, agent_index: int) -> np.ndarray:
        if self.message_mode == "learned":  # Symbols carry no coordinates to compare.
            return np.zeros(self.report_slots, dtype=np.int64)
        return super().closer_teammates(agent_index)

    def report_features(self, messages: np.ndarray) -> np.ndarray:
        """Per report, with ``threat_reports``: its closeness to the nearest building (0 without
        a report); otherwise no extra features."""
        if not self.threat_reports:
            return np.zeros((len(messages), 0), dtype=np.float32)
        return np.asarray([[self.threat(int(x), int(y)) if h else 0.0]
                           for h, x, y in messages[:, :3]], dtype=np.float32)

    def threat(self, x: int, y: int) -> float:
        """Closeness of (x, y) to the nearest building tile: 1 / (1 + Chebyshev distance); 0 without buildings."""
        if not self.building_positions:
            return 0.0
        d = min(max(abs(x - bx), abs(y - by)) for bx, by in self.building_positions)
        return 1.0 / (1.0 + d)

    # --- What each side knows --------------------------------------------------------
    def _view_union(self, agents: range) -> np.ndarray:
        view = np.zeros((self.size, self.size), dtype=bool)
        for i in agents:
            view |= self._world_view(i)
        return view

    def _scout_known_fires(self) -> np.ndarray:
        """Fires the scouts report on: in their views now, or in the shared memory."""
        if self.report_source == "memory":
            return self._known_fire.copy()
        return (self.tree_states() == BURNING) & self._view_union(range(self.scout_count))

    def _update_memory(self, states: np.ndarray) -> tuple[int, int]:
        result = super()._update_memory(states)
        if self.private_memory:
            step = self.upstream.step_count
            if step == 0:  # Reset.
                self._own_last_seen.fill(-1)
                self._own_known_fire.fill(False)
            burning = states == BURNING
            for i in range(self.scout_count):
                view = self._world_view(i)
                self._own_last_seen[i][view] = step
                self._own_known_fire[i][view] = burning[view]
        return result

    def _scout_memory(self, scout: int, shared: np.ndarray) -> np.ndarray:
        if not self.private_memory:
            return shared
        return self._memory_observation(self._own_last_seen[scout], self._own_known_fire[scout])

    def coverage_targets(self) -> list[tuple[int, int]]:
        """Every fire tile the team knows about.

        Known fires: those in an extinguisher's view, plus the shared memory as refreshed this
        step (``report_source="memory"``, every message mode) or, with communication, the
        scouts' current views (``"view"``).
        """
        burning = self.tree_states() == BURNING
        extinguishers = self._view_union(range(self.scout_count, self.agent_count))
        known = burning & extinguishers
        scouts = self._view_union(range(self.scout_count))
        if self.report_source == "memory":
            memory = self._known_fire.copy()
            observed = scouts | extinguishers
            memory[observed] = burning[observed]  # Same as after this step's update.
            known |= memory
        elif self.communication_enabled:
            known |= burning & scouts
        return cells_of(known)

    def reset(self, **kwargs: Any):
        self._critic_reports.fill(0)
        observations, info = super().reset(**kwargs)
        # The base reset computes coverage before refreshing the scouts' memory;
        # memory-based targets need it refreshed, so recompute.
        self._coverage_loss = self.coverage_loss()
        if self.agent_coverage:
            self._coverage_without = self.coverage_loss_without()
        info["coverage_loss"] = self._coverage_loss
        return observations, info

    # --- Centralized critic ----------------------------------------------------------
    def global_state(self) -> np.ndarray | None:
        """Every agent's position, building states, the team's reports, share burning, time.

        The reports are what hand-coded scouts would have sent this step (the messages
        themselves with hand-coded messages), so the state is the same in every message mode.
        Privileged (the whole map), so only centralized critics may use it.
        """
        if not self.global_critic_state:
            return None
        scale = self.size - 1
        states = self.tree_states()
        positions = np.asarray(
            [self.agent_position(i) for i in range(self.agent_count)], dtype=np.float32
        )
        buildings = np.asarray(  # Per building (for 1x1 buildings: per tile, as before).
            [(any(states[y, x] == BURNING for x, y in b), any(states[y, x] == BURNT for x, y in b))
             for b in self.buildings],
            dtype=np.float32,
        )
        reports = self._critic_reports.astype(np.float32)
        reports[:, 1:3] /= scale
        interior = (self.size - 2) ** 2
        summary = np.asarray(
            [(states == BURNING).sum() / interior, self.upstream.step_count / self.upstream.max_steps],
            dtype=np.float32,
        )
        return np.concatenate(
            [
                positions.ravel() / scale,
                buildings.ravel(),
                reports.ravel(),
                summary,
            ]
        ).astype(np.float32)
