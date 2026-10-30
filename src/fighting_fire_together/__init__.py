"""Role-based multi-agent wildfire environment."""

from .baseline import make_upstream_baseline
from .env import FightingFireTogetherEnv

__all__ = ["FightingFireTogetherEnv", "make_upstream_baseline"]
