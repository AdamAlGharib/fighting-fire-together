"""Independent PPO: every agent has its own actor and its own local critic.

Each critic sees only its agent's local observation, so it treats teammates as
part of the environment (Schroeder de Witt et al., 2020). Everything else is
shared with MAPPO in ``ppo.py``.
"""

from __future__ import annotations

import torch

from .ppo import PPOLearner


class IPPO(PPOLearner):
    algorithm = "ippo"

    def critic_groups(self) -> dict[str, list[str]]:
        return {key: [key] for key in self.agent_keys}

    def critic_input(self, states: dict, name: str) -> torch.Tensor:
        return states[name]
