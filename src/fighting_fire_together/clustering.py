"""Fire clusters as scout reports: the "meta-map" study (report notes 4.10).

Instead of one fire tile per scout, scouts broadcast up to ``cluster_slots``
clusters, each ``[has_target, centre_x, centre_y, size]``, largest first:

- ``report_source="view"``: clusters of the fires the scouts see right now.
- ``report_source="memory"``: clusters of the scouts' shared memory of known
  fires (the team meta-map). A fire stays reported after the scout moves on, so
  the scout is free to search elsewhere.

Extinguisher coverage targets become the clusters of every fire the
extinguishers know about, each weighted by its size. ``target_source`` (default:
the same as ``report_source``) chooses separately which fires the targets
include, so messages and reward shaping can be varied independently (the
messages-vs-targets study, report notes 4.12). With
``global_critic_state`` the environment also exposes a privileged global state
for centralized critics (algorithm ``mappo_global``); actors never see it.
``global_state_drop`` zeroes named parts of it (critic ablation, report notes 4.13).

Houses (report notes 4.16): with ``threat_reports`` each report also carries how close the
cluster is to the nearest building, ``1 / (1 + d)`` with ``d`` the Chebyshev distance in tiles
from its centre (building locations are map knowledge); with ``threat_weight`` w > 0 a
cluster's coverage target counts ``size * (1 + w * threat)`` times, so fires near buildings
weigh more.

Select with ``variant="clusters"`` in the environment config (``env.make_env``).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from gymnasium import spaces

from .env import BURNING, BURNT, FightingFireTogetherEnv

REPORT_SOURCES = ("view", "memory")
GLOBAL_CLUSTERS = 5  # Fire clusters in the global state.
GLOBAL_PARTS = ("fires", "positions", "buildings", "reports", "time")
SIZE_SCALE = 9  # Cluster sizes are given in units of one 3x3 suppression square.


def cluster_fires(cells: Iterable[tuple[int, int]], radius: int) -> list[tuple[int, int, int]]:
    """Group fire cells into clusters of fixed radius: ``[(centre_x, centre_y, size)]``.

    Greedy and deterministic: the cell with the most fires within ``radius`` on
    both axes seeds a cluster that takes all of them; repeat on the rest. Ties go
    to the first cell in (y, x) order. The centre is the rounded mean of the
    members. Clusters are returned largest first, then by position.
    """
    remaining = np.asarray(sorted(set(cells), key=lambda c: (c[1], c[0])), dtype=np.int64)
    remaining = remaining.reshape(-1, 2)
    clusters = []
    while len(remaining):
        near = np.abs(remaining[:, None, :] - remaining[None, :, :]).max(axis=-1) <= radius
        seed = int(near.sum(axis=1).argmax())
        members = remaining[near[seed]]
        x, y = np.rint(members.mean(axis=0)).astype(int)
        clusters.append((int(x), int(y), len(members)))
        remaining = remaining[~near[seed]]
    return sorted(clusters, key=lambda c: (-c[2], c[1], c[0]))


def cells_of(mask: np.ndarray) -> list[tuple[int, int]]:
    """(x, y) of every True cell in a [y, x] mask."""
    ys, xs = np.nonzero(mask)
    return list(zip(xs.tolist(), ys.tolist(), strict=True))


class ClusterReportEnv(FightingFireTogetherEnv):
    variant = "clusters"

    def __init__(
        self,
        *,
        report_source: str = "memory",
        target_source: str | None = None,
        cluster_radius: int = 2,
        cluster_slots: int = 3,
        global_critic_state: bool = False,
        global_state_drop: tuple[str, ...] | list[str] = (),
        threat_reports: bool = False,
        threat_weight: float = 0.0,
        **kwargs: Any,
    ) -> None:
        if report_source not in REPORT_SOURCES:
            raise ValueError(f"report_source must be one of {REPORT_SOURCES}")
        target_source = report_source if target_source is None else target_source
        if target_source not in REPORT_SOURCES:
            raise ValueError(f"target_source must be one of {REPORT_SOURCES}")
        if cluster_radius < 0 or cluster_slots < 1:
            raise ValueError("cluster_radius must be >= 0 and cluster_slots >= 1")
        self.report_source = report_source
        self.target_source = target_source
        self.cluster_radius = cluster_radius
        self.cluster_slots = cluster_slots
        self.global_critic_state = global_critic_state
        unknown = set(global_state_drop) - set(GLOBAL_PARTS)
        if unknown:
            raise ValueError(f"global_state_drop: unknown parts {sorted(unknown)}; choose from {GLOBAL_PARTS}")
        self.global_state_drop = tuple(global_state_drop)
        if threat_weight < 0:
            raise ValueError("threat_weight must be nonnegative")
        self.threat_reports = threat_reports
        self.threat_weight = threat_weight
        super().__init__(**kwargs)

        interior = self.size - 2
        self.messages = np.zeros((cluster_slots, 4), dtype=np.int64)
        report = [2, self.size, self.size, interior * interior + 1]
        if self.communication_enabled:
            self.action_space = spaces.Dict(
                {
                    **self.action_space.spaces,
                    "messages": spaces.MultiDiscrete(np.tile(report, (cluster_slots, 1))),
                }
            )
        observation = dict(self.observation_space["0"].spaces)
        observation["messages"] = spaces.MultiDiscrete(
            np.tile(report if self.communication_enabled else [1, 1, 1, 1], (cluster_slots, 1))
        )
        if self.share_positions:
            observation["closer_teammates"] = spaces.MultiDiscrete(
                np.full(cluster_slots, self.extinguisher_count)
            )
        self.observation_space = spaces.Dict(
            {str(i): spaces.Dict(observation) for i in range(self.agent_count)}
        )

    # --- Reports ---------------------------------------------------------------------
    def hand_coded_messages(self) -> np.ndarray:
        """The scouts' broadcast: their largest fire clusters, ``cluster_slots`` rows."""
        reports = np.zeros_like(self.messages)
        clusters = cluster_fires(cells_of(self._scout_known_fires()), self.cluster_radius)
        for row, (x, y, size) in zip(reports, clusters[: self.cluster_slots]):
            row[:] = (1, x, y, size)
        return reports

    def _read_messages(self, action: dict[str, Any]) -> np.ndarray:
        if not self.communication_enabled:
            return np.zeros_like(self.messages)
        reports = action.get("messages")
        if reports is None or not self.action_space["messages"].contains(
            np.asarray(reports, dtype=np.int64)
        ):
            raise ValueError("messages must be cluster_slots rows of [has, x, y, size]")
        reports = np.asarray(reports, dtype=np.int64).copy()
        reports[reports[:, 0] == 0] = 0
        return reports

    def report_features(self, messages: np.ndarray) -> np.ndarray:
        """Per report (0 without one): cluster size in 3x3 squares, and with
        ``threat_reports`` its closeness to the nearest building."""
        has = messages[:, :1]
        size = has * messages[:, 3:4] / SIZE_SCALE
        if not self.threat_reports:
            return size.astype(np.float32)
        threat = np.asarray([[self.threat(int(x), int(y)) if h else 0.0]
                             for h, x, y in messages[:, :3]])
        return np.concatenate([size, threat], axis=1).astype(np.float32)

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
        """Centres of the clusters of every fire the extinguishers know about.

        Known fires: those in an extinguisher's view, plus, with communication, the
        scouts' current views (``target_source="view"``) or the shared memory as
        refreshed this step (``"memory"``). A cluster of n fires appears n times, so it weighs n in the
        coverage loss.
        """
        burning = self.tree_states() == BURNING
        extinguishers = self._view_union(range(self.scout_count, self.agent_count))
        known = burning & extinguishers
        if self.communication_enabled:
            scouts = self._view_union(range(self.scout_count))
            if self.target_source == "memory":
                memory = self._known_fire.copy()
                observed = scouts | extinguishers
                memory[observed] = burning[observed]  # Same as after this step's update.
                known |= memory
            else:
                known |= burning & scouts
        targets = []
        for x, y, size in cluster_fires(cells_of(known), self.cluster_radius):
            weight = size + round(self.threat_weight * size * self.threat(x, y)) if self.threat_weight else size
            targets += [(x, y)] * weight
        return targets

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
        """True fire clusters, every agent's position, building states, reports, time.

        Privileged (the whole map), so only centralized critics may use it.
        """
        if not self.global_critic_state:
            return None
        scale = self.size - 1
        states = self.tree_states()
        clusters = np.zeros((GLOBAL_CLUSTERS, 4), dtype=np.float32)
        fires = cluster_fires(cells_of(states == BURNING), self.cluster_radius)
        for row, (x, y, size) in zip(clusters, fires[:GLOBAL_CLUSTERS]):
            row[:] = (1, x / scale, y / scale, size / SIZE_SCALE)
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
        reports[:, 3] /= SIZE_SCALE
        interior = (self.size - 2) ** 2
        summary = np.asarray(
            [(states == BURNING).sum() / interior, self.upstream.step_count / self.upstream.max_steps],
            dtype=np.float32,
        )
        # Ablation: zero the named parts (shapes stay the same, so the critic's size does not change).
        drop = set(self.global_state_drop)
        if "fires" in drop:
            clusters[:] = 0
            summary[0] = 0
        if "positions" in drop:
            positions[:] = 0
        if "buildings" in drop:
            buildings[:] = 0
        if "reports" in drop:
            reports[:] = 0
        if "time" in drop:
            summary[1] = 0
        return np.concatenate(
            [
                clusters.ravel(),
                positions.ravel() / scale,
                buildings.ravel(),
                reports.ravel(),
                summary,
            ]
        ).astype(np.float32)
