"""Run a short random-policy smoke simulation."""

import numpy as np

from .env import FightingFireTogetherEnv


def main() -> None:
    env = FightingFireTogetherEnv(render_mode="ansi")
    obs, info = env.reset(seed=7)
    total_reward = 0.0
    while True:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total_reward += reward
        if terminated or truncated:
            break
    print(env.render())
    print({**info, "episode_reward": round(total_reward, 2)})


if __name__ == "__main__":
    main()
