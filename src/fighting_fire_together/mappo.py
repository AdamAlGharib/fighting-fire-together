"""MAPPO: decentralized actors with centralized critics (CTDE).

Actors act on local observations only. During training, each role has one
critic that scores it from every agent's observation, concatenated in agent-id
order (the "concatenated local observations" critic input of Yu et al., 2022).
Scouts and extinguishers get different shaping terms, so each role's critic
predicts that role's return; the task reward itself is shared. Everything else
is shared with IPPO in ``ppo.py``; replacing ``critic_input`` with a global
state or meta-map is the planned upgrade.
"""

from __future__ import annotations

import torch

from .ppo import PPOLearner


class MAPPO(PPOLearner):
    algorithm = "mappo"

    def critic_groups(self) -> dict[str, list[str]]:
        return {"scouts": self.scout_keys, "extinguishers": self.extinguisher_keys}

    def critic_input(self, states: dict, name: str) -> torch.Tensor:
        return torch.cat([states[key] for key in self.agent_keys])
