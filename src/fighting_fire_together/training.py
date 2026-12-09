"""Train a PPO learner through a curriculum; save and load checkpoints."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import ippo, mappo, mappo_global  # noqa: F401 - registers the algorithms
from .curriculum import Stage, scenario_label
from .env import make_env
from .evaluation import EpisodeTotals, evaluation_suite, seed_everything
from .paths import log_file
from .policies import LearnedPolicy, QMIXPolicy
from .ppo import PPOConfig, PPOLearner, encode_observations
from .qmix import EpisodeBuffer, QMIXConfig, QMIXLearner, ReplayBuffer, make_learner

PROTOCOL = "global_fire_coordinates_v1"
SYMBOL_PROTOCOL = "learned_symbols_v1"  # Learned messages: one symbol per scout per step.
ALGORITHMS = PPOLearner.registry


def train(
    algorithm: str,
    *,
    curriculum: list[Stage],
    output: str | Path,
    rollout_steps: int = 256,
    seed: int = 7,
    ppo: PPOConfig | None = None,
    qmix: QMIXConfig | None = None,
    eval_episodes: int = 20,
    eval_seed: int = 10000,
    eval_every: int | None = None,
    replay: float = 0.0,
    **env_config,
):
    if algorithm == "qmix":
        return train_qmix(
            algorithm,
            curriculum = curriculum,
            output = output,
            rollout_steps = rollout_steps,
            seed = seed,
            qmix = qmix,
            eval_episodes = eval_episodes,
            eval_seed = eval_seed,
            eval_every = eval_every,
            replay = replay,
            **env_config,
            )
    else:
        return train_ppo(
            algorithm,
            curriculum = curriculum,
            output = output,
            rollout_steps = rollout_steps,
            seed = seed,
            ppo = ppo,
            eval_episodes = eval_episodes,
            eval_seed = eval_seed,
            eval_every = eval_every,
            replay = replay,
            **env_config,
            )


def train_ppo(
    algorithm: str,
    *,
    curriculum: list[Stage],
    output: str | Path,
    rollout_steps: int = 256,
    seed: int = 7,
    ppo: PPOConfig | None = None,
    eval_episodes: int = 20,
    eval_seed: int = 10000,
    eval_every: int | None = None,
    replay: float = 0.0,
    **env_config,
) -> tuple[PPOLearner, dict]:
    """Train ``algorithm`` through ``curriculum``, then save ``model.pt`` and ``training.json``.

    Progress goes to the console and to the run's log file (``paths.log_file``).

    Stages switch at the first episode reset after a stage's step budget is spent.
    With ``replay`` > 0, that fraction of episodes after the first stage replays a
    uniformly chosen earlier stage, so later stages do not erase earlier skills.
    The evaluation suite runs at the end of every stage (and every ``eval_every``
    steps if set) on all curriculum scenarios, with fixed seeds.

    The step limit is part of the task (time is observed, and buildings still
    burning then count as lost), so a timeout is a true terminal state for GAE.
    """
    learner_cls = ALGORITHMS[algorithm]
    ppo = ppo or PPOConfig()
    if rollout_steps < 2:
        raise ValueError("rollout_steps must be at least two")
    if not 0.0 <= replay < 1.0:
        raise ValueError("replay must be in [0, 1)")
    curriculum = [Stage(*stage) for stage in curriculum]
    if len(curriculum) > 1 and any(stage.fire_stage is None for stage in curriculum):
        raise ValueError("a multi-stage curriculum needs explicit fire stages")
    boundaries = np.cumsum([stage.steps for stage in curriculum]).tolist()
    total_steps = boundaries[-1]
    scenarios = list(dict.fromkeys(stage.scenario for stage in curriculum))
    env_config = {**env_config, "fire_stage": curriculum[0].fire_stage}
    if curriculum[0].alpha is not None:
        env_config["alpha"] = curriculum[0].alpha

    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    log_path = log_file(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("")

    def report(line: str) -> None:
        print(line, flush=True)
        with log_path.open("a") as log_stream:
            log_stream.write(line + "\n")

    seed_everything(seed)
    torch.set_num_threads(1)
    env = make_env(**env_config)
    started = time.monotonic()
    try:
        observations, _ = env.reset(seed=seed)
        states = encode_observations(env, observations)
        learner = learner_cls(env, states, ppo)
        policy = LearnedPolicy(learner)
        stage_index, step = 0, 0
        playing = curriculum[0].scenario  # Scenario of the current episode.
        replay_rng = np.random.default_rng(seed)  # Own stream: env RNGs stay untouched.
        episodes, updates, evaluations = [], [], []
        totals = EpisodeTotals()
        pending_evals = list(boundaries)
        next_periodic = eval_every
        while step < total_steps:
            rollout = []
            for _ in range(min(rollout_steps, total_steps - step)):
                actions, log_probs = learner.act(states)
                values = learner.values(states)
                action = env.policy_action(actions)
                observations, rewards, terminated, truncated, infos = env.step(action)
                next_states = encode_observations(env, observations)
                ended = torch.tensor(float(terminated or truncated))
                rollout.append(
                    {
                        "states": states,
                        "actions": actions,
                        "log_probs": log_probs,
                        "values": values,
                        # Terminal next-states still get a value; GAE masks it out.
                        "next_values": learner.values(next_states),
                        "rewards": learner.critic_rewards(rewards),
                        "terminated": ended,
                        "episode_end": ended,
                    }
                )
                totals.add(infos["0"])
                step += 1
                states = next_states
                if ended:
                    episodes.append(
                        totals.record(
                            infos["0"],
                            scenario_label(*playing),
                            stage=curriculum[stage_index].label,
                            end_step=step,
                        )
                    )
                    totals = EpisodeTotals()
                    while stage_index < len(boundaries) - 1 and step >= boundaries[stage_index]:
                        stage_index += 1
                    playing = curriculum[stage_index].scenario
                    if stage_index and replay_rng.random() < replay:
                        playing = curriculum[int(replay_rng.integers(stage_index))].scenario
                    if playing[0] is not None:
                        env.set_fire_stage(*playing)
                    # Unseeded reset: one Gym RNG stream per run, never the eval seeds.
                    observations, _ = env.reset()
                    states = encode_observations(env, observations)

            label = curriculum[stage_index].label
            updates.append({"step": step, "scenario": label, **learner.update(rollout)})
            report(
                f"{algorithm.upper()}: {step}/{total_steps} steps, stage {label}, "
                f"{len(episodes)} episodes"
            )
            due = bool(pending_evals and step >= pending_evals[0])
            while pending_evals and step >= pending_evals[0]:
                pending_evals.pop(0)
            if next_periodic is not None and step >= next_periodic:
                due = True
                next_periodic += eval_every
            if due:
                results = evaluation_suite(policy, env_config, scenarios, eval_episodes, eval_seed)
                evaluations.append({"step": step, "results": results})
                report(f"  eval @ {step}: {json.dumps(results)}")

        metadata = {
            "algorithm": algorithm,
            "protocol": SYMBOL_PROTOCOL if getattr(env, "message_mode", None) == "learned" else PROTOCOL,
            "seed": seed,
            "steps": step,
            "env_config": env_config,
            "curriculum": [list(stage) for stage in curriculum],
            "ppo": asdict(ppo),
            "rollout_steps": rollout_steps,
            "replay": replay,
            "evaluation": {"episodes": eval_episodes, "seed": eval_seed},
        }
        torch.save({**metadata, **learner.state_dict()}, path / "model.pt")
        log = {
            **metadata,
            "seconds": round(time.monotonic() - started, 1),
            "episodes": episodes,
            "updates": updates,
            "evaluations": evaluations,
        }
        (path / "training.json").write_text(json.dumps(log, indent=2))
        return learner, log
    finally:
        env.close()


def train_qmix(
    algorithm: str,
    *,
    curriculum: list[Stage],
    output: str | Path,
    rollout_steps: int = 256,
    seed: int = 7,
    qmix: QMIXConfig | None = None,
    eval_episodes: int = 20,
    eval_seed: int = 10000,
    eval_every: int | None = None,
    replay: float = 0.0,
    **env_config,
):
    config = qmix if qmix is not None else QMIXConfig()

    curriculum = [Stage(*stage) for stage in curriculum]
    if not curriculum:
        raise ValueError("curriculum must contain at least one stage")
    if any(stage.steps < 1 for stage in curriculum):
        raise ValueError("Each stage must have a positive step budget")
    if len(curriculum) > 1 and any(
        stage.fire_stage is None for stage in curriculum
    ):
        raise ValueError("A multi-stage curriculum needs explicit fire stages")

    if not 0.0 <= replay < 1.0:
        raise ValueError("replay must be between 0 and 1")
    if eval_episodes < 1:
        raise ValueError("eval_episodes must be positive")
    if eval_every is not None and eval_every < 1:
        raise ValueError("eval_every must be positive")

    boundaries = np.cumsum([stage.steps for stage in curriculum]).tolist()
    total_steps = boundaries[-1]
    scenarios = list(dict.fromkeys(stage.scenario for stage in curriculum))

    env_config = {
        **env_config,
        "fire_stage": curriculum[0].fire_stage,
    }
    if curriculum[0].alpha is not None:
        env_config["alpha"] = curriculum[0].alpha

    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)

    if (path / "model.pt").exists() or (path / "training.json").exists():
        raise FileExistsError(f"Choose a fresh output directory: {path}")

    log_path = log_file(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("")

    def report(line):
        print(line, flush=True)
        with log_path.open("a") as stream:
            stream.write(line + "\n")

    seed_everything(seed)
    torch.set_num_threads(1)

    env = make_env(**env_config)
    started = time.monotonic()

    try:
        observations, _ = env.reset(seed=seed)
        states = encode_observations(env, observations)

        observation_sizes = {
            key: len(state) for key, state in states.items()
        }
        movement_spaces = env.action_space["moves"].spaces
        symbol_counts = {key: count for key in movement_spaces if (count := env.symbol_count(key))}
        action_counts = {
            key: int(space.n) * symbol_counts.get(key, 1) for key, space in movement_spaces.items()
        }

        learner = make_learner(observation_sizes, action_counts, config, symbol_counts)
        policy = QMIXPolicy(learner)
        new_buffer = (lambda: EpisodeBuffer(config.buffer_capacity)) if learner.recurrent else (
            lambda: ReplayBuffer(config.buffer_capacity))
        buffer = new_buffer()
        hidden = learner.initial_hidden() if learner.recurrent else None
        episode_steps = []  # Recurrent QMIX: the current episode, stored whole when it ends.

        episodes, updates, evaluations = [], [], []
        totals = EpisodeTotals()

        stage_index = 0
        step = 0
        update_count = 0
        steps_since_buffer_reset = 0

        playing = curriculum[0].scenario
        replay_rng = np.random.default_rng(seed)

        pending_evals = list(boundaries)
        next_periodic = eval_every

        while step < total_steps:
            # Gradually reduce random exploration.
            progress = min(step / config.epsilon_decay_steps, 1.0)
            epsilon = (
                config.epsilon_start
                + progress * (config.epsilon_end - config.epsilon_start)
            )

            # Replay keeps the same IDs the Q-networks scored, including scout symbols.
            actions = (learner.select_actions(states, epsilon, hidden) if learner.recurrent
                       else learner.select_actions(states, epsilon))
            action = env.policy_action(actions)

            observations, _, terminated, truncated, infos = env.step(action)
            next_states = encode_observations(env, observations)
            ended = bool(terminated or truncated)

            # QMIX learns from the shared task reward only: folding the shaping terms into its one
            # team reward made it worse (report notes 4.20).
            reward = float(infos["0"]["task_reward"])
            if config.scout_reward:
                reward += (env.explore_weight * infos["0"]["explored_cells"]
                           + env.spot_weight * infos["0"]["spotted_fires"])
            if learner.recurrent:
                episode_steps.append({"states": states, "actions": actions, "reward": reward,
                                      "next_states": next_states, "done": ended})
            else:
                buffer.add(states, actions, reward, next_states, ended)

            totals.add(infos["0"])
            step += 1
            steps_since_buffer_reset += 1
            states = next_states

            # Learn only after enough fresh experience has been collected.
            if (
                not learner.recurrent
                and steps_since_buffer_reset >= config.learning_starts
                and len(buffer) >= config.batch_size
                and step % config.train_every == 0
            ):
                transitions = buffer.sample(config.batch_size)
                stats = learner.update(transitions)
                update_count += 1

                updates.append({
                    "step": step,
                    "scenario": scenario_label(*playing),
                    "epsilon": epsilon,
                    **stats,
                })

                if update_count % config.target_update_interval == 0:
                    learner.sync_targets()

            # Recurrent QMIX: store the finished episode, then one update on sampled episodes.
            if ended and learner.recurrent:
                buffer.add(episode_steps)
                episode_steps = []
                if buffer.transitions >= config.learning_starts and len(buffer) >= config.batch_size:
                    stats = learner.update_episodes(buffer.sample(config.batch_size))
                    update_count += 1
                    updates.append({"step": step, "scenario": scenario_label(*playing),
                                    "epsilon": epsilon, **stats})
                    if update_count % config.target_update_interval == 0:
                        learner.sync_targets()

            if ended:
                episodes.append(
                    totals.record(
                        infos["0"],
                        scenario_label(*playing),
                        stage=curriculum[stage_index].label,
                        end_step=step,
                    )
                )
                totals = EpisodeTotals()

                # Advance curriculum stages only between episodes.
                while (
                    stage_index < len(boundaries) - 1
                    and step >= boundaries[stage_index]
                ):
                    stage_index += 1

                next_playing = curriculum[stage_index].scenario

                # Optionally revisit an earlier curriculum stage.
                if stage_index and replay_rng.random() < replay:
                    earlier = int(replay_rng.integers(stage_index))
                    next_playing = curriculum[earlier].scenario

                # Unless keep_buffer, avoid mixing transitions from different fire dynamics.
                if next_playing != playing and not config.keep_buffer:
                    buffer = new_buffer()
                    steps_since_buffer_reset = 0

                playing = next_playing
                if playing[0] is not None:
                    env.set_fire_stage(*playing)

                observations, _ = env.reset()
                states = encode_observations(env, observations)
                if learner.recurrent:
                    hidden = learner.initial_hidden()

            if step % 256 == 0 or step == total_steps:
                report(
                    f"QMIX: {step}/{total_steps} steps, "
                    f"stage {curriculum[stage_index].label}, "
                    f"{len(episodes)} episodes, "
                    f"{update_count} updates, epsilon={epsilon:.3f}"
                )

            due = bool(pending_evals and step >= pending_evals[0])

            while pending_evals and step >= pending_evals[0]:
                pending_evals.pop(0)

            if next_periodic is not None and step >= next_periodic:
                due = True
                while next_periodic <= step:
                    next_periodic += eval_every

            if due:
                results = evaluation_suite(
                    policy,
                    env_config,
                    scenarios,
                    eval_episodes,
                    eval_seed,
                )
                evaluations.append({
                    "step": step,
                    "results": results,
                })
                report(f"  eval @ {step}: {json.dumps(results)}")

        metadata = {
            "algorithm": "qmix",
            "protocol": SYMBOL_PROTOCOL if getattr(env, "message_mode", None) == "learned" else PROTOCOL,
            "seed": seed,
            "steps": step,
            "env_config": env_config,
            "curriculum": [list(stage) for stage in curriculum],
            "qmix": asdict(config),
            "observation_sizes": observation_sizes,
            "action_counts": action_counts,
            "symbol_counts": symbol_counts,
            "hidden_size": config.hidden_size,
            "reward": "task_reward" + (" + scout search" if config.scout_reward else ""),
            "replay": replay,
            "evaluation": {
                "episodes": eval_episodes,
                "seed": eval_seed,
            },
        }

        torch.save(
            {
                **metadata,
                "learner": learner.state_dict(),
            },
            path / "model.pt",
        )

        log = {
            **metadata,
            "seconds": round(time.monotonic() - started, 1),
            "episodes": episodes,
            "updates": updates,
            "evaluations": evaluations,
        }

        (path / "training.json").write_text(json.dumps(log, indent=2))
        return learner, log

    finally:
        env.close()


def load_checkpoint(checkpoint: str | Path) -> tuple[PPOLearner | QMIXLearner, dict]:
    """Rebuild the learner a checkpoint was trained with; returns (learner, saved metadata)."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Checkpoints saved before the memory options were removed still record them;
    # they load only if those options were off.
    if saved["algorithm"] == "qmix":
        known = QMIXConfig.__dataclass_fields__  # Settings of removed options are ignored.
        # Checkpoints saved before an option existed were trained without it.
        legacy = {"keep_buffer": False, "recurrent": False}
        config = (
            QMIXConfig(**{**legacy, **{k: v for k, v in saved["qmix"].items() if k in known}})
            if "qmix" in saved
            else QMIXConfig(hidden_size=saved["hidden_size"], **legacy)
        )
        learner = make_learner(saved["observation_sizes"], saved["action_counts"], config,
                               saved.get("symbol_counts"))

        learner.load_state_dict(saved["learner"])
        learner.eval()

        return learner, saved

    if saved["ppo"].pop("recurrent", False) or saved["env_config"].pop(
        "observe_previous_move", False
    ):
        raise ValueError(f"{checkpoint} uses a memory option that is no longer supported")
    saved["ppo"].pop("chunk_length", None)
    learner_cls = ALGORITHMS[saved["algorithm"]]
    env = make_env(**saved["env_config"])
    try:
        observations, _ = env.reset(seed=0)
        states = encode_observations(env, observations)
        learner = learner_cls(env, states, PPOConfig(**saved["ppo"]))
    finally:
        env.close()
    learner.load_state_dict(saved)
    for actor in learner.actors.values():
        actor.eval()
    return learner, saved
