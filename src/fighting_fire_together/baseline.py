"""Factory for the imported Tran Research Group wildfire baseline."""

import gymnasium as gym
import gym_multigrid  # noqa: F401 - registers the upstream environment id


def make_upstream_baseline(**kwargs):
    """Create the imported upstream Wildfire environment for baseline runs."""
    return gym.make("multigrid-wildfire-v0", **kwargs)
