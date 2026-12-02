"""Matched scout-to-extinguisher channels for the communication study."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces

from .clustering import central_fire_state
from .env import FightingFireTogetherEnv

SYMBOL_COUNT = 5
MESSAGE_MODES = ("none", "hand-coded", "learned")


class SymbolReportEnv(FightingFireTogetherEnv):
    """Vlad's wildfire rules with one five-symbol inbox slot per scout.

    The empty inbox is all zeros. In hand-coded mode, 0 means no fire and
    1–4 mean NW, NE, SW, and SE. The learned mode assigns no meaning to the IDs.
    """

    variant = "symbols"

    def __init__(
        self,
        *,
        message_mode: str = "learned",
        cluster_radius: int = 2,
        global_critic_state: bool = False,
        **kwargs: Any,
    ) -> None:
        if message_mode not in MESSAGE_MODES:
            raise ValueError(f"message_mode must be one of {MESSAGE_MODES}")
        if cluster_radius < 0:
            raise ValueError("cluster_radius must be nonnegative")
        if any(kwargs.get(key) for key in ("share_positions", "coverage_weight", "agent_coverage")):
            raise ValueError("symbol modes require coordinate-based shaping and position sharing off")
        if kwargs.pop("communication_enabled", message_mode != "none") != (message_mode != "none"):
            raise ValueError("message_mode and communication_enabled disagree")
        super().__init__(communication_enabled=message_mode != "none", **kwargs)
        self.message_mode = message_mode
        self.cluster_radius = cluster_radius
        self.global_critic_state = global_critic_state
        # Hold the scouts' data fixed across modes, including the no-message control.
        self.extinguishers_update_scout_memory = False
        self.messages = np.zeros((self.scout_count, SYMBOL_COUNT), dtype=np.int8)
        if self.communication_enabled:
            self.action_space["messages"] = spaces.Dict({
                str(i): spaces.Discrete(SYMBOL_COUNT) for i in range(self.scout_count)
            })
        for obs in self.observation_space.spaces.values():
            obs["messages"] = spaces.MultiBinary(self.messages.shape)

    def symbol_count(self, agent: str) -> int:
        return SYMBOL_COUNT if self.message_mode == "learned" and int(agent) < self.scout_count else 0

    def policy_action(self, actions: dict[str, Any]) -> dict[str, Any]:
        if self.message_mode != "learned":
            return super().policy_action(actions)
        moves = {key: int(action) for key, action in actions.items()}
        symbols = {}
        for key in self.action_space["messages"].spaces:
            moves[key], symbols[key] = divmod(moves[key], SYMBOL_COUNT)
        return {"moves": moves, "messages": symbols}

    def joint_action(self, moves: dict[str, int]) -> dict[str, Any]:
        if self.message_mode == "learned":
            # Movement-only baselines have no sender policy.
            return {"moves": moves, "messages": self.action_space["messages"].sample()}
        return super().joint_action(moves)

    def hand_coded_messages(self) -> dict[str, int]:
        reports = super().hand_coded_messages()
        middle = self.size // 2
        return {
            key: 1 + int(x >= middle) + 2 * int(y >= middle) if has_target else 0
            for key, (has_target, x, y) in reports.items()
        }

    def _read_messages(self, action: dict[str, Any]) -> np.ndarray:
        reports = np.zeros_like(self.messages)
        if self.communication_enabled:
            symbols = action.get("messages")
            if not self.action_space["messages"].contains(symbols):
                raise ValueError("messages must contain one symbol from 0 to 4 per scout")
            for key, symbol in symbols.items():
                reports[int(key), int(symbol)] = 1
        return reports

    def reported_fire_positions(self) -> set[tuple[int, int]]:
        return set()

    def encode_reports(self, messages: np.ndarray, position: np.ndarray) -> np.ndarray:
        return messages

    def global_state(self) -> np.ndarray | None:
        if self.global_critic_state:
            return central_fire_state(self, self.cluster_radius, self.messages)
        return None
