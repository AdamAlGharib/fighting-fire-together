# Learning to Fight Fire Together

COMP 4900I project: can scouts and extinguishers learn to coordinate through short messages and a shared team reward?

## Environment

`fighting_fire_together` wraps the upstream `gym-multigrid` `WildfireEnv`; it reuses the upstream grid, fire propagation, tree states, agent movement, rendering, and episode loop. The current upstream registration is `multigrid-wildfire-v0`.

The wrapper adds the deck's proposed rules:

- Scouts have a wide local view, move quickly, cannot suppress fires, and report a fire coordinate each step.
- Extinguishers have a narrower view, move more slowly, and suppress a fire when they enter its cell. - EDIT: The environment has been adjusted so that extinguishers suppress fire in the occupying tile as well as all surrounding tiles.
- Scout messages use a shared coordinate format and arrive to extinguishers on the next step. The environment supports multiple scouts and extinguishers.
- Each scout sends `[has_target, global_x, global_y]`, with x increasing east and y increasing south. `[1, 12, 4]` reports a fire at grid coordinate `(12, 4)`; `[0, 0, 0]` reports no visible fire. Receivers do not need the scout's location. The message describes the state before the movement action and is delivered in the next observation; the fire can change before the receiver arrives.
- Use `env.hand_coded_messages()` after reset or a step to select the nearest visible fire per scout, then pass that dictionary as `action["messages"]`. The helper respects scout view radius. `encode_hand_coded_message(visible_global_fire_positions, scout_position)` also supports callers that already have visible fire coordinates. Policies must call these helpers explicitly; random action sampling does not produce hand-coded reports.
- This replaces the previous direction symbols and `message_count` option. Message actions have three integers per scout and received messages have shape `(scout_count, 3)`. Existing policies/checkpoints expecting compass symbols must be updated. Future learned symbolic messages will require a separate protocol.
- Set `communication_enabled=False` to remove scout message actions and deliver only neutral message observations. This is an explicit no-communication mode, not a special message token.
- Fire spreads according to `alpha`, burns out according to `beta`, and episodes end when fire is out, all forest is lost, or the step limit is reached.
- Buildings are placed as high-value assets; losing one incurs a configurable penalty. Team reward includes forest and building survival, with no spotting bonus.

The base package is pinned to an upstream commit so results do not silently change with its default branch. `make_upstream_baseline()` creates the unmodified environment for comparisons.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m fighting_fire_together
```

Install `.[train]` for the initial PyTorch IPPO learner. The upstream source revision is pinned in `pyproject.toml`; record it with experiment metadata.

## Planned comparisons

Use the same environment settings, rollout budget, and seed list for IPPO (no communication), MAPPO (centralized training critic and decentralized execution), MAPPO with hand-coded messages, and MAPPO with learned messages. Compare forest saved, buildings saved, containment steps, and training cost at slow/moderate/fast spread rates. Shuffle scout messages at evaluation to measure whether the team relies on communication. QMIX without messages is an optional additional check. If learned communication stalls, use the documented fallback: hand-coded messages on a smaller map with slower fire.

## Attribution

The base wildfire environment is from [Tran Research Group gym-multigrid](https://github.com/Tran-Research-Group/gym-multigrid), which requests citation of its repository and its upstream predecessor. The project must also disclose AI assistance in its course-required contribution statement. Keep Git author/committer metadata truthful; do not add an AI tool as a human contributor.

## Current scope and limitations

The wrapper implements asymmetric local views, delayed messages, slower extinguisher movement, direct suppression, and building stakes while reusing upstream wildfire dynamics. An initial IPPO learner and random-movement evaluation are available; MAPPO, QMIX, tank refill, and the full experiment matrix remain to be added. The shared-reward environment is a research prototype, not a validated wildfire model.

## Initial IPPO learner

Install the training dependencies with `python -m pip install -e '.[train,dev]'`.
The upstream environment imports PyTorch during initialization, so this extra is
also needed for the local runtime checks.

```bash
# Train four independent actor-critic models (one scout, three extinguishers).
python -m fighting_fire_together.ippo --steps 10000 --output outputs/ippo

# Evaluate the saved movement policies on held-out seeds.
python -m fighting_fire_together.ippo --evaluate outputs/ippo/model.pt --seed 10000

# Random-movement reference using the same environment and evaluation seeds.
python -m fighting_fire_together.ippo --evaluate outputs/ippo/model.pt --seed 10000 --random-policy

# Displays a human readable grid of an episode with the trained agents
python -m fighting_fire_together.ippo --evaluate outputs/ippo/model.pt --episodes 1 --human

# Train a separate no-communication comparison with the same agent roles.
python -m fighting_fire_together.ippo --steps 10000 --no-communication --output outputs/ippo-no-comms
```

`ippo.py` defines `ActorCritic`: two shared 64-unit Tanh layers, a categorical
movement actor, and a scalar value critic. Each agent has its own weights and Adam
optimizer. Both heads use only that agent's observation. The input adapter flattens
the local map, visible buildings, and received coordinate messages, and appends the
agent's own normalized grid position. This last field is read internally until the
coordinate observation work lands; it does not expose another agent's position.

Movement is learned. Scout reports are generated by `hand_coded_messages()` and
are not trainable actions in this version. Random evaluation also uses this same
reporting rule, while choosing random movements. Extinguishers retain the
wrapper's every-other-step movement restriction. Changing to a learned symbolic
communication protocol will require updating the actor outputs and training code.

The loop collects fresh rollouts, computes generalized advantage estimates (GAE),
and runs four shuffled minibatch PPO epochs per agent. Defaults are gamma 0.99,
GAE lambda 0.95, clipping 0.2, learning rate 0.0003, value-loss weight 0.5,
entropy weight 0.01, and gradient norm limit 0.5. True terminal states have no
bootstrap; timeouts bootstrap their final value without carrying advantages into
the next episode. Shared reward is recorded once per environment step.

Training writes `model.pt` (evaluation weights and environment configuration) and
`training.json` (completed episodes, losses, entropy, settings). The checkpoint is
for evaluation, not exact optimizer-state training resumption. Evaluation prints
per-episode JSON; it uses deterministic actor argmax and never updates weights.
Seed lists control the upstream Python/NumPy RNGs as well as Torch and Gym.
Short smoke runs check execution and weight updates, not improved firefighting;
compare multiple independent training seeds before making performance claims.
The baseline setup currently includes IPPO and random movement; greedy and QMIX are not implemented in this checkout.

## MAPPO Learner
MAPPO uses one movement actor per agent and one centralized team critic. Each actor only receives its local observations. The critic receives all agents' observations in numeric order in correspondence with agent-ID. This combines the teams obervations, though it does not reveal hidden areas to the agents.

Actors have separate parameters and optimizers. The centralized critic provides a shared team advantage for PPO updates. During evaluation, only the actors are used, and they select actions with the highest-probability movement.

Movement is learned; scout messages remain hand-coded reports of visible fire coordinates. Messaging is enabled by default.

Install the training dependencies in your active virtual environment:
```bash
python -m pip install -e '.[train,dev]'
```

You can run commands from the repository root:
```bash
# Train four actor models (one scout, three extinguishers) with once centralized critic.
python -m fighting_fire_together.mappo --steps 10000 --output outputs/mappo

# Evaluate the saved movement policies on held-out seeds.
python -m fighting_fire_together.mappo --evaluate outputs/mappo/model.pt --seed 10000

# Random-movement reference using the same environment and evaluation seeds.
python -m fighting_fire_together.mappo --evaluate outputs/mappo/model.pt --seed 10000 --random-policy

# Displays a human readable grid of an episode with the trained agents
python -m fighting_fire_together.mappo --evaluate outputs/mappo/model.pt --episodes 1 --human

# Train a separate no-communication comparison with the same agent roles.
python -m fighting_fire_together.mappo --steps 10000 --no-communication --output outputs/mappo-no-comms
```

Training writes `model.pt` (evaluation weights and environment configuration) and
`training.json` (completed episodes, losses, entropy, settings). The checkpoint is
for evaluation, not exact optimizer-state training resumption. Evaluation prints
per-episode JSON; it uses deterministic actor argmax and never updates weights.
Seed lists control the upstream Python/NumPy RNGs as well as Torch and Gym.
Short smoke runs check execution and weight updates, not improved firefighting;
compare multiple independent training seeds before making performance claims.
The baseline setup currently includes IPPO and random movement and the implementation for MAPPO - one of the candidate solutions; greedy and QMIX are not implemented in this checkout.

Please note that the MAPPO implementation was based on the IPPO implementation. This is in order to minimize the differences between the two algorithms and more effectively study the differences between actor-based critics and a centralized critic evaluating the team's performance as a whole.

## IPPO/MAPPO Comparison Runner
Run the automated comparison from the repository root:
```bash
python tests/run_policy_comparison.py
```

The script runs both IPPO and MAPPO with
- Training seeds 7, 8, and 9
- 100,000 environment steps per training seed
- 256-step rollouts
- 17 x 17 environment with 100-step episode limit
- Hand-coded communication
- 100 learned-policy evaluation using seeds 10000-10099
- 100 randome-movement evaluation episodes using the same seed range

This totals six training runs and 600,000 environment steps. Execution time can take several hours, and experiment setting are currently hard-coded rather than command-line-arguments.

Results are saved under "outputs/policy_comparison_<timestamp>/:
<algorithm>._seed<seed>/console.log": training progress
<algorithm>._seed<seed>/evaluation.json": results from evaluation on a per episode basis
<algorithm>._seed<seed>/model.pt": trained model
<algorithm>._seed<seed>/random-evaluation.json": results from evaluation of baseline random policy on a per episode basis
<algorithm>._seed<seed>/training.json": training metrics and results
settings.json": experiment settings
summary.json": summary of all evaluations for all algorithms

## Fire ignition stages and reignition cooldown

Both trainers accept `--fire-stage 1`, `2`, `3`, or `random`. The first
three stages use one, two, or three fixed ignition tiles, adding one
tile per stage. The random stage starts with one seeded ignition away
from occupied spawn tiles and buildings. For a given map size and agent
configuration, buildings and spawn positions are fixed across stages.
Fire can still spread and burn out in every stage.

With a fire stage selected, a tile extinguished on step 10 is protected
from reignition on steps 11–13 and eligible again on step 14. Override
the duration with `--reignition-cooldown`; use `0` to disable it.
Omitting both flags preserves the original randomized setup.

```bash
python -m fighting_fire_together.ippo --fire-stage 1 --steps 10000
python -m fighting_fire_together.mappo --fire-stage random --reignition-cooldown 3 --steps 10000
```

A checkpoint records the stage and cooldown used in training and
reuses them during evaluation.
