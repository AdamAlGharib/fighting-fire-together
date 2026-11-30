"""Intent messages between extinguishers (report notes 4.14): "I'm going to this fire, ETA N".

Separate code on top of the ``clusters`` variant (report notes 4.10): scouts still
broadcast fire clusters from the team's memory. In addition, every extinguisher
announces which reported cluster it is heading for, and the team hears an estimate of
how long that will take. Each extinguisher then observes, per reported cluster,

    [teammates heading there, best teammate ETA, its own ETA, 1 if it is heading there],

so it can tell whether a fire needs support (big cluster, nobody close) or whether to
spread out (a teammate with a short ETA is already on it). There is no central
coordinator: every extinguisher decides for itself and only announces its choice.

How the announced target is chosen (``intent_source``):

- ``"movement"``: hand-coded from behaviour. After each move, the announced cluster is
  the reported cluster that move brought the extinguisher closest to (largest drop in
  moves needed); a move that gets closer to none keeps the previous announcement.
- ``"learned"``: the extinguisher chooses it. Its action combines a move and an
  announcement (none, or one of the ``cluster_slots`` reports): ``action = announce *
  MOVES + move``. Only reported clusters can be announced (action mask). The learner is
  unchanged: one categorical over the combined actions.

ETA (steps) = 2 x moves until the cluster centre is in the 3x3 suppression square
(extinguishers move every other step) + 2 x ceil(cluster size / 9) (one suppression
square per move). Announcements are stored as the cluster's centre, and each step map to
the current report whose centre is within ``2 * cluster_radius`` (clusters drift as fire
spreads); otherwise the announcement lapses.

Select with ``variant="intent"``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from gymnasium import spaces

from .clustering import ClusterReportEnv
from .env import MOVE_OFFSETS

INTENT_SOURCES = ("movement", "learned")
MOVES = len(MOVE_OFFSETS) + 1  # Movement actions including STILL.
INTENT_FEATURES = 4  # heading, best teammate ETA, own ETA, mine


class IntentEnv(ClusterReportEnv):
    variant = "intent"

    def __init__(self, *, intent_source: str = "movement", **kwargs: Any) -> None:
        if intent_source not in INTENT_SOURCES:
            raise ValueError(f"intent_source must be one of {INTENT_SOURCES}")
        self.intent_source = intent_source
        self._intent: dict[int, tuple[int, int] | None] = {}
        self._previous: dict[int, tuple[int, int]] = {}
        super().__init__(**kwargs)
        slots = self.cluster_slots
        base = dict(self.observation_space["0"].spaces)
        base["intents"] = spaces.Box(0.0, 1.0, shape=(slots, INTENT_FEATURES), dtype=np.float32)
        observations = {}
        for i in range(self.agent_count):
            observation = dict(base)
            if self.learned and i >= self.scout_count:
                observation["action_mask"] = spaces.MultiBinary(MOVES * (slots + 1))
            observations[str(i)] = spaces.Dict(observation)
        self.observation_space = spaces.Dict(observations)
        if self.learned:
            moves = {
                key: (spaces.Discrete(MOVES * (slots + 1)) if int(key) >= self.scout_count else space)
                for key, space in self.action_space["moves"].spaces.items()
            }
            self.action_space = spaces.Dict({**self.action_space.spaces, "moves": spaces.Dict(moves)})

    @property
    def learned(self) -> bool:
        return self.intent_source == "learned"

    # --- Actions ----------------------------------------------------------------------
    def move_of(self, agent_index: int, action: int) -> int:
        """The movement part of an agent's action (see the module docstring)."""
        return action % MOVES if self.learned and agent_index >= self.scout_count else action

    def action_mask(self, agent_index: int) -> np.ndarray:
        mask = super().action_mask(agent_index)
        if not (self.learned and agent_index >= self.scout_count):
            return mask
        announce = np.concatenate([[1], self.messages[:, 0] > 0]).astype(np.int8)  # none + reports
        return np.outer(announce, mask).astype(np.int8).ravel()

    def step(self, action: dict[str, Any]):
        moves = dict(action["moves"])
        if self.learned:
            for i in range(self.scout_count, self.agent_count):
                choice, move = divmod(int(moves[str(i)]), MOVES)
                moves[str(i)] = move
                if choice == 0:
                    self._intent[i] = None
                elif self.messages[choice - 1, 0]:  # Announce what the agent heard this step.
                    self._intent[i] = self._centre(choice - 1)
        return super().step({**action, "moves": moves})

    # --- Announcements ---------------------------------------------------------------
    def _centre(self, slot: int) -> tuple[int, int]:
        return int(self.messages[slot, 1]), int(self.messages[slot, 2])

    def _reported(self) -> list[int]:
        return [r for r in range(len(self.messages)) if self.messages[r, 0]]

    def _update_movement_intents(self) -> None:
        """Hand-coded announcements: the report each extinguisher's last move approached most."""
        for i in range(self.scout_count, self.agent_count):
            position = self.agent_position(i)
            previous = self._previous.get(i)
            self._previous[i] = position
            if previous is None or previous == position:
                continue
            best, gain = None, 0
            for r in self._reported():
                centre = self._centre(r)
                drop = (self._moves_to_cover(previous, centre, 1)
                        - self._moves_to_cover(position, centre, 1))
                if drop > gain:
                    best, gain = centre, drop
            if best is not None:
                self._intent[i] = best

    def intent_slots(self) -> dict[int, int]:
        """Extinguisher -> the current report slot it announced (absent if none or lapsed)."""
        reported = self._reported()
        result = {}
        for i, target in self._intent.items():
            if target is None or not reported:
                continue
            slot = min(reported, key=lambda r: (max(abs(self._centre(r)[0] - target[0]),
                                                    abs(self._centre(r)[1] - target[1])), r))
            centre = self._centre(slot)
            if max(abs(centre[0] - target[0]), abs(centre[1] - target[1])) <= 2 * self.cluster_radius:
                result[i] = slot
        return result

    def eta(self, agent_index: int, slot: int) -> int:
        """Estimated steps for this extinguisher alone to reach and clear reported cluster ``slot``."""
        travel = 2 * self._moves_to_cover(self.agent_position(agent_index), self._centre(slot), 1)
        clear = 2 * math.ceil(int(self.messages[slot, 3]) / 9)
        return travel + clear

    def intent_features(self, agent_index: int) -> np.ndarray:
        features = np.zeros((self.cluster_slots, INTENT_FEATURES), dtype=np.float32)
        if agent_index < self.scout_count or not self.communication_enabled:
            return features
        slots = self.intent_slots()
        horizon = self.upstream.max_steps
        teammates = max(1, self.extinguisher_count - 1)
        for r in self._reported():
            heading = [j for j, s in slots.items() if s == r and j != agent_index]
            best = min((self.eta(j, r) for j in heading), default=horizon)
            features[r] = (
                len(heading) / teammates,
                min(best, horizon) / horizon,
                min(self.eta(agent_index, r), horizon) / horizon,
                float(slots.get(agent_index) == r),
            )
        return features

    # --- Observations and resets -----------------------------------------------------
    def _observations(self) -> dict[str, Any]:
        if not self.learned:
            self._update_movement_intents()
        result = super()._observations()
        for i in range(self.agent_count):
            result[str(i)]["intents"] = self.intent_features(i)
        return result

    def reset(self, **kwargs: Any):
        self._intent, self._previous = {}, {}
        return super().reset(**kwargs)
