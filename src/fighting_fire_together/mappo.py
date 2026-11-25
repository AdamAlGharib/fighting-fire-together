"""MAPPO: decentralized actors with centralized critics (CTDE).

Actors act on local observations only. During training, every group of agents
that shares a reward has one critic that scores it from every agent's
observation, concatenated in agent-id order (the "concatenated local
observations" critic input of Yu et al., 2022). By default that is one critic
per role: scouts and extinguishers get different shaping terms, while the task
reward itself is shared. With per-agent coverage rewards (env option
``agent_coverage``) each extinguisher has its own centralized critic. Everything
else is shared with IPPO in ``ppo.py``; replacing ``critic_input`` with a global
state or meta-map is the planned upgrade.
"""

from __future__ import annotations

import torch

from .ppo import PPOLearner


class MAPPO(PPOLearner):
    algorithm = "mappo"

    def critic_groups(self) -> dict[str, list[str]]:
        return self.reward_groups

    def critic_input(self, states: dict, name: str) -> torch.Tensor:
        return torch.cat([states[key] for key in self.agent_keys])
