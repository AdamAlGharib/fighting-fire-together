"""Role-based multi-agent wildfire environment and PPO learners."""

from . import clustering, communication  # noqa: F401 - register environment variants
from .baseline import make_upstream_baseline
from .env import FightingFireTogetherEnv, encode_hand_coded_message, make_env

__all__ = [
    "FightingFireTogetherEnv",
    "encode_hand_coded_message",
    "make_env",
    "make_upstream_baseline",
]
