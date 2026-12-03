"""The meta-map: scouts report remembered fire tiles (report notes 4.10, 4.20).

Scouts broadcast up to ``report_slots`` fire tiles, each ``[has_target, x, y]`` (the format of
the base environment's one-tile reports), nearest a scout first (Manhattan distance, ties by
(y, x)), taken from:

- ``report_source="memory"``: the scouts' shared memory of known fires (the team meta-map). A
  fire stays reported after the scout moves on, so the scout is free to search elsewhere.
- ``report_source="view"``: the fires the scouts see right now.

Extinguisher coverage targets are every fire tile the extinguishers know about (from the same
source as the reports). With ``global_critic_state`` the environment also exposes a privileged
global state for centralized critics (algorithm ``mappo_global``); actors never see it.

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
        **kwargs: Any,
    ) -> None:
        if report_source not in REPORT_SOURCES:
            raise ValueError(f"report_source must be one of {REPORT_SOURCES}")
        if report_slots < 1:
            raise ValueError("report_slots must be >= 1")
        self.report_source = report_source
        self.report_slots = report_slots
        self.global_critic_state = global_critic_state
        self.threat_reports = threat_reports
        super().__init__(**kwargs)

        self.messages = np.zeros((report_slots, 3), dtype=np.int64)
        report = [2, self.size, self.size]
        if self.communication_enabled:
            self.action_space = spaces.Dict(
                {
                    **self.action_space.spaces,
                    "messages": spaces.MultiDiscrete(np.tile(report, (report_slots, 1))),
                }
            )
        observation = dict(self.observation_space["0"].spaces)
        observation["messages"] = spaces.MultiDiscrete(
            np.tile(report if self.communication_enabled else [1, 1, 1], (report_slots, 1))
        )
        if self.share_positions:
            observation["closer_teammates"] = spaces.MultiDiscrete(
                np.full(report_slots, self.extinguisher_count)
            )
        self.observation_space = spaces.Dict(
            {str(i): spaces.Dict(observation) for i in range(self.agent_count)}
        )

    # --- Reports ---------------------------------------------------------------------
    def hand_coded_messages(self) -> np.ndarray:
        """The scouts' broadcast: known fire tiles nearest a scout, ``report_slots`` rows."""
        reports = np.zeros_like(self.messages)
        scouts = [self.agent_position(i) for i in range(self.scout_count)]

        def distance(tile: tuple[int, int]) -> int:
            return min(abs(tile[0] - x) + abs(tile[1] - y) for x, y in scouts)

        fires = sorted(cells_of(self._scout_known_fires()), key=lambda c: (distance(c), c[1], c[0]))
        for row, (x, y) in zip(reports, fires[: self.report_slots]):
            row[:] = (1, x, y)
        return reports

    def _read_messages(self, action: dict[str, Any]) -> np.ndarray:
        if not self.communication_enabled:
            return np.zeros_like(self.messages)
        reports = action.get("messages")
        if reports is None or not self.action_space["messages"].contains(
            np.asarray(reports, dtype=np.int64)
        ):
            raise ValueError("messages must be report_slots rows of [has, x, y]")
        reports = np.asarray(reports, dtype=np.int64).copy()
        reports[reports[:, 0] == 0] = 0
        return reports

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
        """Fires the scouts report on: in their views now, or in their shared memory."""
        if self.report_source == "memory":
            return self._known_fire.copy()
        return (self.tree_states() == BURNING) & self._view_union(range(self.scout_count))

    def coverage_targets(self) -> list[tuple[int, int]]:
        """Every fire tile the extinguishers know about.

        Known fires: those in an extinguisher's view, plus, with communication, the
        scouts' current views (``report_source="view"``) or the shared memory as
        refreshed this step (``"memory"``).
        """
        burning = self.tree_states() == BURNING
        extinguishers = self._view_union(range(self.scout_count, self.agent_count))
        known = burning & extinguishers
        if self.communication_enabled:
            scouts = self._view_union(range(self.scout_count))
            if self.report_source == "memory":
                memory = self._known_fire.copy()
                observed = scouts | extinguishers
                memory[observed] = burning[observed]  # Same as after this step's update.
                known |= memory
            else:
                known |= burning & scouts
        return cells_of(known)

    def reset(self, **kwargs: Any):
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
        """Every agent's position, building states, reports, share of the map burning, time.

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
        reports = self.messages.astype(np.float32)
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
