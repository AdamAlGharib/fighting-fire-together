"""Play fixed-seed episodes with any policy and summarize them."""

from __future__ import annotations

import random
import statistics
from collections.abc import Iterable
from typing import Any, Protocol

import numpy as np
import torch

from .curriculum import Scenario, scenario_label
from .env import FightingFireTogetherEnv
from .policies import LearnedPolicy, Policy


def seed_everything(seed: int) -> None:
    # Upstream wildfire uses the global Python/NumPy RNGs as well as Gym's RNG.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Recorder(Protocol):
    """Observes evaluation episodes, e.g. to render them."""

    def begin(self, env: FightingFireTogetherEnv, scenario: str, seed: int) -> None: ...
    def capture(self, env: FightingFireTogetherEnv, info: dict) -> None: ...
    def end(self, record: dict) -> None: ...


class EpisodeTotals:
    """Per-episode sums of the unshaped reward and each shaping term."""

    FIELDS = ("task_reward", "scout_shaping", "coverage_shaping")

    def __init__(self) -> None:
        self.sums = dict.fromkeys(self.FIELDS, 0.0)

    def add(self, info: dict) -> None:
        for field in self.FIELDS:
            self.sums[field] += info[field]

    def record(self, info: dict, scenario: str, **extra: Any) -> dict:
        return {
            "scenario": scenario,
            **self.sums,
            "forest_saved": info["forest_saved"],
            "buildings_saved": info["buildings_saved"],
            "steps": info["steps"],
            "contained": info["time_to_contain"] is not None,
            **extra,
        }


class MovementTracker:
    """Back-and-forth rate per role: how often an agent's move returns it to the
    tile it left on its previous movement turn (an A-B-A pattern)."""

    def __init__(self, env: FightingFireTogetherEnv) -> None:
        self.tracks = {i: [env.agent_position(i)] for i in range(env.agent_count)}

    def after_step(self, env: FightingFireTogetherEnv, movers: list[int]) -> None:
        for i in movers:
            self.tracks[i].append(env.agent_position(i))

    def rates(self, env: FightingFireTogetherEnv) -> dict[str, float]:
        def rate(indices: range) -> float:
            returns = turns = 0
            for i in indices:
                track = self.tracks[i]
                turns += max(0, len(track) - 2)
                returns += sum(
                    track[k] == track[k - 2] != track[k - 1] for k in range(2, len(track))
                )
            return returns / turns if turns else 0.0

        return {
            "scout_backtrack": rate(range(env.scout_count)),
            "extinguisher_backtrack": rate(range(env.scout_count, env.agent_count)),
        }


def run_episodes(
    policy: Policy,
    env_config: dict,
    scenario: Scenario,
    *,
    episodes: int,
    seed: int,
    human: bool = False,
    recorder: Recorder | None = None,
) -> list[dict]:
    """Play ``episodes`` episodes of ``scenario``; episode i reseeds every RNG with seed + i.

    Every policy and checkpoint therefore faces the same ignitions and spread
    randomness. The caller's RNG state is restored afterwards, so evaluating in
    the middle of training never changes the training run. A ``recorder`` sees
    the state after reset and after every step (see ``video.GifRecorder``).
    """
    if episodes < 1:
        raise ValueError("episodes must be positive")
    fire_stage, alpha = scenario
    config = {**env_config, "fire_stage": fire_stage}
    if alpha is not None:
        config["alpha"] = alpha
    if human:
        config["render_mode"] = "human"
    rng_state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    env = FightingFireTogetherEnv(**config)
    records = []
    try:
        for episode in range(episodes):
            episode_seed = seed + episode
            seed_everything(episode_seed)
            observations, info = env.reset(seed=episode_seed)
            env.action_space.seed(episode_seed)
            label = scenario_label(fire_stage, alpha)
            if recorder:
                recorder.begin(env, label, episode_seed)
                recorder.capture(env, info)
            totals = EpisodeTotals()
            movement = MovementTracker(env)
            terminated = truncated = False
            while not (terminated or truncated):
                if human:
                    env.render()
                movers = env.moving_agents()
                if isinstance(policy, LearnedPolicy):
                    action = policy.joint_action(env, observations)
                else:
                    moves = policy.moves(env, observations)
                    symbols = env.action_space["messages"].sample() if env.learned_messages else None
                    action = env.joint_action(moves, symbols)
                observations, _, terminated, truncated, infos = env.step(action)
                totals.add(infos["0"])
                movement.after_step(env, movers)
                if recorder:
                    recorder.capture(env, infos["0"])
            if human:
                env.render()
            records.append(
                totals.record(infos["0"], label, seed=episode_seed, **movement.rates(env))
            )
            if recorder:
                recorder.end(records[-1])
        return records
    finally:
        env.close()
        random.setstate(rng_state[0])
        np.random.set_state(rng_state[1])
        torch.set_rng_state(rng_state[2])


def summarize(records: list[dict]) -> dict[str, float | None]:
    """Means over episodes; time to contain averages contained episodes only."""
    contained = [r["steps"] for r in records if r["contained"]]
    summary = {
        metric: statistics.mean(r[metric] for r in records)
        for metric in ("task_reward", "forest_saved", "buildings_saved")
    }
    summary["contained_fraction"] = len(contained) / len(records)
    summary["mean_time_to_contain"] = statistics.mean(contained) if contained else None
    for metric in ("scout_backtrack", "extinguisher_backtrack"):
        summary[metric] = statistics.mean(r[metric] for r in records)
    return summary


def evaluation_suite(
    policy: Policy, env_config: dict, scenarios: Iterable[Scenario], episodes: int, seed: int
) -> dict[str, dict]:
    """Constant test set: the same seeds for every scenario, checkpoint, and policy."""
    return {
        scenario_label(*scenario): summarize(
            run_episodes(policy, env_config, scenario, episodes=episodes, seed=seed)
        )
        for scenario in scenarios
    }
