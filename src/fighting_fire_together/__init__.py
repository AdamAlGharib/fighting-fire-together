"""Role-based multi-agent wildfire environment."""

from .baseline import make_upstream_baseline
from .env import FightingFireTogetherEnv, encode_hand_coded_message

__all__ = [
    "FightingFireTogetherEnv",
    "encode_hand_coded_message",
    "make_upstream_baseline",
]
