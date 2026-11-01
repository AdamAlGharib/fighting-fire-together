"""Factory for the imported Tran Research Group wildfire baseline."""

import gym_multigrid  # noqa: F401 - registers the upstream environment id
import gymnasium as gym


def make_upstream_baseline(**kwargs):
    """Create the imported upstream Wildfire environment for baseline runs."""
    # The upstream multi-agent API returns reward dictionaries, not Gymnasium scalars.
    kwargs.setdefault("disable_env_checker", True)
    return gym.make("multigrid-wildfire-v0", **kwargs)
