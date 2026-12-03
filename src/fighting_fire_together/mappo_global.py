"""MAPPO with a global-state critic: the meta-map study's centralized critic (report notes 4.10).

Identical to MAPPO except what the critics see: the environment's privileged
global state (``env.global_state()``: every agent's position, building
states, current reports, share of the map burning, time) instead of the concatenated
local observations. This is the "global state" critic input of Yu et al.
(2022) rather than their concatenated-observation variant. Needs an environment
that provides one (``variant="meta_map"`` with ``global_critic_state=True``).
"""

from __future__ import annotations

import torch

from .env import GLOBAL_STATE
from .ppo import PPOLearner


class MAPPOGlobalState(PPOLearner):
    algorithm = "mappo_global"

    def critic_groups(self) -> dict[str, list[str]]:
        return self.reward_groups

    def critic_input(self, states: dict, name: str) -> torch.Tensor:
        if GLOBAL_STATE not in states:
            raise ValueError("mappo_global needs an environment with global_critic_state=True")
        return states[GLOBAL_STATE]
