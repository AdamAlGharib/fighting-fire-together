# Learning to Fight Fire Together

COMP 4900I project: can scouts and extinguishers learn to coordinate through short messages and a shared team reward?

## Environment

`fighting_fire_together` wraps the upstream `gym-multigrid` `WildfireEnv`; it reuses the upstream grid, fire propagation, tree states, agent movement, rendering, and episode loop. The current upstream registration is `multigrid-wildfire-v0`.

The wrapper adds the deck's proposed rules:

- Defaults: 2 scouts and 3 extinguishers on a 17 x 17 grid (15 x 15 interior). Scouts see a 9 x 9 square (radius 4), move every step, cannot suppress fires, and report a fire coordinate each step. Views stop at the walls (no wrap-around).
- Extinguishers see a 5 x 5 square (radius 2), move every other step, and suppress every burning tile in the 3 x 3 square centred on them.
- Scout messages use a shared coordinate format and arrive to extinguishers on the next step. The environment supports multiple scouts and extinguishers.
- Each scout sends `[has_target, global_x, global_y]`, with x increasing east and y increasing south. `[1, 12, 4]` reports a fire at grid coordinate `(12, 4)`; `[0, 0, 0]` reports no visible fire. Receivers do not need the scout's location. The message describes the state before the movement action and is delivered in the next observation; the fire can change before the receiver arrives.
- Use `env.hand_coded_messages()` after reset or a step to select the nearest visible fire per scout, then pass that dictionary as `action["messages"]`. The helper respects scout view radius. `encode_hand_coded_message(visible_global_fire_positions, scout_position)` also supports callers that already have visible fire coordinates. Policies must call these helpers explicitly; random action sampling does not produce hand-coded reports.
- Default coordinate reports have shape `(scout_count, 3)`. The meta-map's message modes, including learned symbols, are described under [Message modes](#message-modes).
- Set `communication_enabled=False` to remove scout message actions and deliver only neutral message observations. This is an explicit no-communication mode, not a special message token.
- Fire spreads according to `alpha` (default 0.06) and burns out according to `beta`; episodes end when fire is out, all forest is lost, or the step limit is reached.
- Buildings are placed as high-value assets; losing one incurs a configurable penalty (default 20). A building is lost once burnt, or if it is still burning when the step limit ends the episode.
- Task reward (shared by all agents): change in healthy trees minus building losses. Optional per-role shaping is added on top (see below); `info["task_reward"]` is always the unshaped value.

The base package is pinned to an upstream commit so results do not silently change with its default branch. `make_upstream_baseline()` creates the unmodified environment for comparisons.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,dev]'
python -m fighting_fire_together evaluate --policy random --episodes 2   # smoke run
python -m pytest tests
```

The upstream environment imports PyTorch during initialization, so the `train` extra is needed even without training.

## Code layout

| Module | Contents |
|---|---|
| `env.py` | Environment wrapper: roles, views, messages, buildings, shared scout memory, rewards |
| `ppo.py` | PPO core shared by both learners: networks, value normalization, GAE, `PPOLearner`, observation encoding |
| `ippo.py`, `mappo.py` | Only what differs: each algorithm's critic layout |
| `qmix.py`| QMIX algorithm implementation: agent Q-Networks, monotonic mixer, target networks, replay buffer, and learning updates |
| `policies.py` | `LearnedPolicy` (trained actors), `RandomPolicy`, `OraclePolicy` (privileged best-response reference), `QMIXPolicy` (highest value valid action) |
| `curriculum.py` | `Stage`, curriculum and scenario parsing |
| `evaluation.py` | Fixed-seed episodes for any policy, summaries, the evaluation suite |
| `training.py` | Training loop, checkpoints, algorithm registry |
| `video.py` | `GifRecorder`: renders evaluation episodes to GIFs |
| `report.py` | Markdown evaluation table and training-curve figure from `training.json` |
| `paths.py` | Output layout: `outputs/runs/<budget>/<run>/` and matching `outputs/logs/` |
| `reports.py` | Environment variant `"meta_map"`: scouts report up to 3 fire tiles from their view or the team's shared memory (`report_source`), optionally with each tile's closeness to a house (`threat_reports`); message modes `none` / `hand-coded` (these tile reports) / `learned` (one of `symbol_count` symbols per scout, chosen by its policy); optional privileged global state for centralized critics |
| `mappo_global.py` | MAPPO whose critics read that global state (`mappo_global`) |
| `__main__.py` | Command line: `train`, `evaluate`, `report` |
| `studies/` | The experiments behind `docs/report_notes.md`, one module each (see [Studies](#studies)) |

Documents in `docs/`:

| File | Contents |
|---|---|
| `report_notes.md` | Every issue, fix and experiment in project order: full evidence, per-seed numbers, caveats, and the commands to reproduce them (section 6) |
| `ablation_studies.md` | Every study's question, outcome and meaning for the report, with one headline table |
| `report_additions.md` | Report tables (final results, development log, ablations, settings) and figure captions, built from the saved results |
| `report_revisions.md` | Suggested section-by-section edits to the written report |
| `presentation_script.md` | The video defence script: three parts, slide cues, comedic beats, production notes |

The upstream source revision is pinned in `pyproject.toml`; record it with experiment metadata.

## Communication comparison

IPPO, global-state MAPPO, and QMIX were each trained with no messages, hand-coded messages (fire-tile reports from the meta-map), and learned messages (16 symbols) on the final environment, with the same curriculum, training budget (350k), shaping, and evaluation seeds (`--study communication`, report notes 4.21). Hand-coded reports help all three algorithms (MAPPO three fires 57% -> 91%); learned symbols help none (within ±9 points of no messages, none significant). A probe (`studies/message_probe.py`) shows why: the symbols say mostly where the scout is, not where the fire is. Figures: `python -m fighting_fire_together.studies.figures` (written to `outputs/figures/communication/`); the report's environment and episode figures: `python -m fighting_fire_together.studies.report_figures` (`outputs/figures/report/`). Videos of the best seed per algorithm side by side on the same test episodes: `python -m fighting_fire_together.studies.side_by_side --mode hand` (or `--mode learned`; `outputs/videos/side-by-side-<mode>/`).

## Attribution

The base wildfire environment is from [Tran Research Group gym-multigrid](https://github.com/Tran-Research-Group/gym-multigrid), which requests citation of its repository and its upstream predecessor. The project must also disclose AI assistance in its course-required contribution statement. Keep Git author/committer metadata truthful; do not add an AI tool as a human contributor.

## Current scope and limitations

The wrapper implements asymmetric local views, delayed messages, slower extinguisher movement, 3 x 3 suppression, building stakes, fire stages, a scouts' shared memory, and optional reward shaping while reusing upstream wildfire dynamics. The communication protocols are one-tile coordinate reports (base environment) and, on the meta-map, no messages, hand-coded fire-tile reports from the scouts' shared memory, or learned symbols. IPPO, MAPPO (also with a global-state critic), and QMIX support curriculum training and a fixed evaluation suite. A partially observing greedy baseline and tank refill remain open. QMIX (`qmix.py`) learns from the unshaped task reward (see [QMIX](#qmix)). The environment is a research prototype, not a validated wildfire model.

## Spread rate and team size

`OraclePolicy` is a privileged best-response reference, not a baseline: every extinguisher reads the true fire state and heads for its own nearest burning tile (no two chase the same tile while others are free). It approximates the best a team can do, which shows whether a scenario is solvable at all. Containment rate over 20 episodes (seeds 0-19), 2 scouts:

| alpha | extinguishers | stage 1 | stage 2 | stage 3 | random |
|---|---|---|---|---|---|
| 0.03 | 3 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.06 | 3 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.10 | 3 | 1.00 | 0.90 | 0.85 | 1.00 |
| 0.15 | 3 | 0.70 | 0.15 | 0.00 | 0.75 |
| 0.15 | 4 | 1.00 | 0.80 | 0.70 | 0.95 |

At the old default `alpha=0.15`, even perfect extinguishers mostly cannot contain stages 2 and 3, so learning had little to find. The default is now 0.06, the fastest rate the oracle fully contains with 3 extinguishers; curricula ramp `alpha` up per stage. Reproduce a row with:

```bash
python -m fighting_fire_together evaluate --policy oracle --alpha 0.1 --extinguishers 3 --eval-seed 0
```

## Training: IPPO and MAPPO

Both learners share all PPO machinery (`ppo.py`, `training.py`); `ippo.py` and `mappo.py` only declare their critics:

| | Actors | Critics |
|---|---|---|
| IPPO | one per agent, local observation | one per agent, on that agent's local observation |
| MAPPO | one per agent, local observation | one per role (scouts, extinguishers), each on all agents' observations concatenated in agent-id order |

MAPPO has one critic per role because the roles receive different shaping terms; the task reward itself is shared. Shared PPO details: separate actor and critic networks (two 64-unit Tanh layers each), fixed-length rollouts (default 256 steps, spanning episodes), GAE (gamma 0.99, lambda 0.95), four shuffled minibatch epochs, clipping 0.2, Adam with learning rate 3e-4, entropy weight 0.01, gradient norm limit 0.5, and value normalization (critics regress running-normalized returns, as in Yu et al., 2022). The step limit is part of the task (time is observed, and burning buildings count as lost at the limit), so a timeout is a terminal state with no bootstrap.

Actor input: the local map, visible buildings, received coordinate messages, the scouts' shared memory (zeros for extinguishers), and the agent's own position (the `position` observation field), with coordinates scaled to [0, 1]. Each received report is encoded relative to the receiver, `[has_target, dx, dy]` (fire minus own position, scaled), so following a report does not require learning a subtraction; the message protocol itself still carries global coordinates. Movement is learned; scout messages are the hand-coded nearest-fire reports. Evaluation uses deterministic argmax actions.

```bash
# Curriculum: stage[@alpha]:steps; evaluated at the end of every stage.
# Current best settings (report notes 4.8); saved to outputs/runs/100k/mappo_seed7/.
python -m fighting_fire_together train --algorithm mappo \
    --curriculum 1@0.03:25000,2@0.05:25000,3@0.06:25000,random@0.08:25000 \
    --coverage-weight 0.5 --explore-weight 0.02 --spot-weight 0.5 --scout-coverage-weight 0.01 \
    --random-spawn --replay 0.3 --eval-episodes 20 --seed 7

# Single scenario, no curriculum.
python -m fighting_fire_together train --algorithm ippo --fire-stage 1 --alpha 0.03 --steps 20000

# Evaluate a checkpoint on its curriculum scenarios (or pick with --scenarios 2@0.05,random).
python -m fighting_fire_together evaluate --checkpoint outputs/runs/100k/mappo_seed7/model.pt
# Random movement and the oracle in the checkpoint's environment, same seeds.
python -m fighting_fire_together evaluate --checkpoint outputs/runs/100k/mappo_seed7/model.pt --policy random
python -m fighting_fire_together evaluate --checkpoint outputs/runs/100k/mappo_seed7/model.pt --policy oracle
# Watch one episode.
python -m fighting_fire_together evaluate --checkpoint outputs/runs/100k/mappo_seed7/model.pt --scenarios 1@0.03 --episodes 1 --human

# No-communication comparison with the same roles.
python -m fighting_fire_together train --algorithm ippo --curriculum 1@0.03:20000,random@0.08:20000 --no-communication
```

To share a finished run, `python -m fighting_fire_together report outputs/runs/100k/mappo_seed7` prints every evaluation as a Markdown table (paste it into GitHub, Discord, or the report) and saves `training.png` in the run directory: task reward per training episode with a moving mean (`--window`), and the contained fraction on the evaluation suite, with dashed lines at curriculum stage changes. `--no-plot` prints the table only.

`evaluate` prints a per-scenario summary (`--details` adds every episode), including the back-and-forth rate per role: the share of movement turns on which an agent returns to the tile it left on its previous movement turn. `python -m fighting_fire_together.studies.jitter` reruns the study in report notes 4.8. Add `--video DIR` to save every evaluated episode as a GIF (`<scenario>_seed<seed>.gif`) showing forest state, buildings, scouts and extinguishers with their view areas, and the fire coordinates scouts reported, e.g. `evaluate --checkpoint outputs/runs/100k/mappo_seed7/model.pt --scenarios 2@0.05 --episodes 3 --video outputs/runs/100k/mappo_seed7/videos`. Without `--checkpoint`, the environment options (`--alpha`, `--extinguishers`, ...) define the environment. Team composition and views are flags too: `--scouts`, `--extinguishers`, `--scout-view-radius`, `--extinguisher-view-radius`. `--random-spawn` starts agents on distinct random tiles each episode (never on a building, fire, or fixed ignition tile) instead of the top row. Every agent observes an `action_mask`; the actor never chooses a move into a wall, so a deterministic policy cannot get stuck pushing against one. On steps where an agent cannot move (extinguishers move every other step) the mask allows only STILL, so those choices carry no training signal and the agent can see which steps count. `--share-positions` lets extinguishers broadcast their positions: each observes, per scout report, how many teammates are closer to the reported fire (0 = it is the closest). `--agent-coverage` gives each extinguisher its own difference coverage reward (the coverage it alone provides) instead of the team's; MAPPO then uses one centralized critic per extinguisher.

Training writes `model.pt` (actor, critic, and value-normalization weights plus the environment, curriculum, and PPO settings) and `training.json` (episodes with their scenario, per-update losses, and every evaluation). Checkpoints from before the shared `ppo.py` module cannot be loaded. On a laptop CPU, 10k steps take about 3 minutes for MAPPO and 4 for IPPO, including evaluation.

## QMIX
QMIX trains decentralized agent Q-networks using a centralized mixing network.
Each agent predicts movement-action values from its local observation. During
training, the mixer combines selected-action values conditioned on the
environment's privileged global state when it provides one (`global_critic_state`,
as for `mappo_global`), otherwise on the team's concatenated observations.
Nonnegative mixing weights enforce monotonicity. The studies evaluate QMIX
checkpoints like any other (`policies.trained_policy`); `core-realistic` has a
`qmix` arm on the final setup.
```bash
# Trains a team using qmix
python -m fighting_fire_together train --algorithm qmix \
    --fire-stage 1 --alpha 0.03 --steps 20000 \
    --replay 0.0 --output outputs/qmix_stage1
```

This implementation uses one recurrent (GRU) agent network per agent, trained on whole episodes
(4 sampled episodes per update, one update per finished episode), with frozen target networks
and epsilon-greedy exploration, as in the original QMIX. `QMIXConfig(recurrent=False)` selects
feed-forward agent networks trained on single transitions (the first implementation).

Training is done through the same CLI as the PPO algorithms with a few exceptions. Using `--algorithm qmix` performs the command with the qmix algorithm. 
Note that:
- QMIX does not use reward shaping like the PPO algorithms: adding the shaping terms to its one team reward (all of them, or only the extinguishers' coverage term) made it worse (report notes 4.20).
- `--rollout-steps` applies to PPO. QMIX uses replay sampling and its own update frequency
- `--sample-actions` supported only for PPO evaluation
- The replay buffer is kept across curriculum scenario changes (`QMIXConfig.keep_buffer`, default on). The first implementation started a new buffer at every change; with curriculum replay that skipped about half of all updates and contained 13 points fewer three-fire episodes (report notes 4.20).

QMIX defaults to hand-coded coordinates. With learned messages, the scout's Q-network scores each move–symbol pair, and replay stores the selected pair. QMIX evaluation uses epsilon 0.

QMIX uses one scalar team reward. Combining role-specific shaping into that reward is not currently implemented.

## Message modes

On the meta-map (`variant="meta_map"`, `reports.py`), `message_mode` selects what the scouts send: `none` (`communication_enabled=False`), `hand-coded` (up to 3 remembered fire tiles nearest a scout, the default), or `learned` (each scout chooses one of `symbol_count` symbols, default 5, with no built-in meaning). On the command line: `--message-mode none|hand-coded|learned` (selects the meta-map with memory reports and a global state) and `--symbol-count`. With learned messages each extinguisher receives one one-hot vector per scout on the next step; an all-zero vector is an empty inbox, distinct from symbol 0. With `held_messages=True` (learned only), symbol 0 is silence and each extinguisher keeps every scout's last other symbol together with its age and the offset to where the scout was when it sent it, so a symbol can mean "fire near me" and outlasts one step; `studies/message_probe.py` measures whether symbols carry fire information and whether extinguishers use them. `sender_positions=False` drops the sender's position from held messages. With `pointing=True` (10 symbols) symbols 1-9 point at the centre of one of the 3 x 3 blocks of the scout's view, and the message carries that tile instead of the scout's position. These held-message options were design studies (report notes 4.21) and are off by default. Their gain came entirely from the sender's position, which the environment supplies and no other mode's actors observe, so the final learned arm uses plain symbols (`symbol_count=16`, `LEARNED_SYMBOLS` in `studies/meta_map.py`).

On the meta-map the shared memory holds the team's knowledge (every agent's view) in every mode. With messages (hand-coded or learned) the scouts observe it, so they share one map; without messages nobody can tell anyone anything, so each scout observes a private memory of its own views. The training signals come from the shared memory in every mode: the scouts' search rewards, the coverage shaping targets, the critic's (or mixer's) global state, and the behaviour measures. So shaping and critic are identical across modes, and with hand-coded messages everything is exactly the earlier setup (checked bit for bit). Hand-coded and learned modes differ only in what the extinguishers receive. Position sharing (`closer_teammates`) needs coordinates, so it is zero with learned messages.

IPPO and MAPPO sample a move–symbol pair and use its joint log probability. QMIX scores every pair per scout (5 moves x `symbol_count`), masks invalid movement for all symbols, and uses those same IDs in replay and target estimation (feed-forward and recurrent). Extinguishers still choose movement only. Checkpoints store the mode for evaluation.

```bash
# A single short QMIX run with learned symbols.
python -m fighting_fire_together train --algorithm qmix --learned-messages \
    --fire-stage 1 --steps 4096 --output outputs/qmix-symbols
python -m fighting_fire_together evaluate --checkpoint outputs/qmix-symbols/model.pt

# Matched pilot on the final setup (FINAL_SETUP), one short curriculum.
python -m fighting_fire_together.studies.communication_pilot \
    --steps 4096 --seeds 7 8 --episodes 16 --workers 4 --output outputs/communication-pilot
```

The pilot uses the study settings (standard shaping and position sharing) and writes per-seed checkpoints, scores, and symbol counts. Its shuffle test replaces only the extinguishers' inboxes using reports from different episodes in the same scenario and movement phase (position sharing is recomputed for the replacement). It also checks whether the greedy move changes at the same observation. A response to shuffled messages shows that the policy uses the channel, while a drop in containment or houses saved is evidence that the original messages helped.

For a longer run of the same two-stage curriculum, set `--qmix-epsilon-decay-steps 10000` to keep Vlad's default exploration schedule rather than stretching it with the training budget. Pass one seed per cloud job with a distinct `--output` directory if jobs have separate time limits.

## Curriculum and fixed evaluation suite

Fire stages 1, 2, and 3 use one, two, or three fixed ignition tiles; `random` uses one seeded ignition away from spawn tiles and buildings, and `random2` / `random3` two or three (so a team cannot memorise where multiple fires start). Map size, buildings, spawn tiles, and reignition cooldown stay fixed across stages; a curriculum entry may also set the spread rate (`2@0.05`). Stages switch at the first episode reset after a stage's budget is spent; with `--replay 0.3`, 30% of episodes after the first stage replay a uniformly chosen earlier stage, so later stages do not erase earlier skills (training episodes record both their `stage` and the `scenario` played); training episodes use one unseeded RNG stream, so they never replay evaluation seeds.

At the end of every stage (and every `--eval-every` steps), the current actors are evaluated on every curriculum scenario with the same seeds (`--eval-seed`, default 10000, `--eval-episodes` per scenario). Evaluation saves and restores all RNG state, so it does not change the training run. Reported per scenario: mean task reward, forest saved, buildings saved, the fraction of episodes contained, and mean time to contain over contained episodes only.

With a fire stage selected, a tile extinguished on step 10 is protected from reignition on steps 11-13 and eligible again on step 14 (`--reignition-cooldown`, `0` disables it).

## Reward shaping

All terms default to 0 (off). Each role receives the shared task reward plus its own terms, so a role is only rewarded for what it can influence. Compare runs on `task_reward`; episode records also log each shaping sum.

**Extinguishers: coverage loss** (`--coverage-weight`). With `L(s)` = sum over burning tiles of the moves the closest extinguisher needs to bring the tile into its 3 x 3 suppression square, each step adds `w * (L(s) - gamma * L(s'))`, with `L = 0` at episode end. Moving toward uncovered fire pays; a second extinguisher on an already-covered fire earns nothing, so agents spread out. Being potential-based, it does not change the optimal policy. Targets are the fires the extinguishers know about (`env.coverage_targets()`): the scouts' latest reports plus burning tiles inside an extinguisher's own view, so the shaping rewards following reports, never approaching fires they cannot know about. The oracle uses the true state (`env.burning_cells()`). In the `meta_map` variant with memory reports the targets are every fire tile the team knows about, the same in every message mode. (The removed `clusters` variant used fire-cluster centres weighted by size; outdated, see report notes 4.20.)

**Scouts: exploration and spotting** (`--explore-weight`, `--spot-weight`, `--stale-after`). Scouts share a memory of the interior: which cells were last seen burning and how long ago each cell was observed. Each step, scouts earn `explore_weight` per cell in their combined view not observed for `stale_after` steps (or never), and `spot_weight` per burning cell discovered in a stale cell (fire that spreads or reignites under a scout's watch earns nothing, so a scout is not paid to stay at one fire). **Scouts: coverage loss** (`--scout-coverage-weight`, suggested 0.01): the same potential-based shaping as the extinguishers', with stale cells as targets and the scout view as reach. Only the nearest scout counts per stale cell, so a scout trailing another gains nothing and scouts are pushed to split up. Re-scanning recently seen ground earns nothing, so circling explored areas does not pay, while long-unvisited areas become worth checking again. Scouts observe the memory (extinguishers receive zeros and still depend on messages). With communication on, extinguisher views also refresh the memory, so a fire they put out is reported as cleared. Unlike coverage shaping, these bonuses can change the optimal policy; they are training aids.

Suggested starting weights (per episode, they add roughly 15-60 for scouts and up to 50 for extinguishers, against task rewards of about -25 to -200): `--coverage-weight 0.1 --explore-weight 0.02 --spot-weight 0.5`.

Note that there is no reward shaping for QMIX as of now.

## Studies

Every experiment in `docs/report_notes.md` is a module in `src/fighting_fire_together/studies/`, run from the repository root with `python -m fighting_fire_together.studies.<module>`:

| Module | Report notes | What it does |
|---|---|---|
| `jitter` | 4.8-4.9 | Training fixes on the old setup: wait-step mask, coverage weight, coordination; IPPO on the same arms |
| `meta_map` | 4.10-4.21 | Registry of the size-21 studies (`--study`), in the order of the project: `cluster-study`, `ippo-cluster-study`, `work-splitting`, `scout-search`, `house-protection` (old fire), then `realistic-fire`, `house-clearance`, `core-realistic`, `no-clusters`, `qmix-scouts`, `qmix-longer` (realistic fire), then the communication studies `message-vocab`, `message-held`, `message-held-variants`, `communication` |
| `fire_dynamics` | 4.18 | Fire calibration: random, oracle, and a trained model over burn-out rates and re-ignition cooldowns |
| `reevaluation` | 4.10-4.20 | What happened: final checkpoints on 100 fresh episodes per scenario, unseen spread rates, three fires at random tiles; containment and houses saved, paired differences with 95% CIs |
| `behaviour` | 4.14-4.20 | How the team behaved, on the same episodes for every role: scouts (idling, wall time, re-scanning, map freshness, memory accuracy), extinguishers (fires attended, doubling up, back-and-forth), houses (losses by distance from the starting fire); references: random, oracle, greedy scout |
| `videos` | 4.11 | GIFs of the best IPPO vs best MAPPO model on the unseen scenarios, episodes chosen by outcome |
| `communication_pilot` | 4.21 | Short matched run of the message modes, with a message-shuffle test |
| `message_probe` | 4.21 | Do learned symbols carry fire information (speaker), and do extinguishers use the messages (shuffle test)? |
| `figures` | 4.21 | PNG figures of the communication study from the saved results: learning curves, containment, message effect, houses, behaviour, learned-message variants, probe, training time |
| `seed_ranking` | 4.21 | Best and worst training seed of every arm of a study (containment averaged over every re-evaluation scenario); writes `<study>/seed_ranking.md` |
| `side_by_side` | 4.21 | GIFs with the best IPPO, MAPPO and QMIX model side by side on the same episode of every re-evaluation scenario, panels aligned step by step; `--mode none|hand|learned` |
| `report_figures` | 4.21 | Report figures that need models to play: the final environment with its elements labelled, and one three-fire episode played by MAPPO with hand-coded reports vs learned symbols |

The meta-map studies share one setup (map 21, 150-step limit, 2 scouts, 3 extinguishers, the best settings of 4.8) and run one arm and seed per job. The final environment is `FINAL_ENV` in `studies/meta_map.py`: realistic fire (`beta` 0.95, so a tile burns about 20 steps; `reignition_cooldown` 15), rectangular houses (`building_shapes` 2x2, 2x3, 1x2; a house is lost when any tile burns) kept 3 tiles from every fire start and from each other (`building_clearance` 3). `FINAL_SETUP` adds the best method (memory reports, global-state critic: algorithm `mappo_global`). The environment's own defaults stay those of the old setup, so every saved checkpoint reloads exactly as it was trained.

```bash
python -m fighting_fire_together.studies.meta_map --study core-realistic --arms memory --seeds 7 --no-summary
python -m fighting_fire_together.studies.meta_map --study core-realistic --seeds 7,8,9,10,11 --summarize
python -m fighting_fire_together.studies.reevaluation --run outputs/runs/300k/core-realistic/memory_seed7
python -m fighting_fire_together.studies.reevaluation --summarize 300k/core-realistic   # or several: cluster-study ippo-cluster-study
python -m fighting_fire_together.studies.behaviour --run outputs/runs/300k/core-realistic/memory_seed7
python -m fighting_fire_together.studies.behaviour --summarize 300k/core-realistic
```

Each run takes about an hour on one CPU core at 200k steps; a GPU does not help (small networks, CPU-bound simulation). On a Slurm cluster, submit one array task per arm and seed and chain the summaries with job dependencies.

## Output layout

```
outputs/
  runs/<budget>/<run>/          model.pt, training.json, training.png, videos, reeval.json, behaviour.json
  runs/<budget>/<study>/<run>/  runs that belong to one study, plus the study's summary
  logs/<budget>/<run>.log       console output of the matching run (same sub-path)
  runs/<budget>/{reevaluation,behaviour}/  summaries across studies (summary.md, summary-<study>.md)
  figures/communication/        PNG figures from studies/figures.py
  figures/report/               PNG figures from studies/report_figures.py
  videos/unseen/                GIFs from studies/videos.py
  videos/side-by-side-<mode>/   GIFs from studies/side_by_side.py (hand: all 8 scenarios; learned: 3@0.06)
  videos/presentation-clips/    GIFs used in the video defence, with a README on each clip
  downloads/                    zips of the final models, other models and videos (not in git)
  archive/                      superseded outputs, each with a README:
    old-local-saves/            the laptop runs of report notes 4.1-4.9 (10k, 40k, 100k budgets)
    qmix-variants*/             QMIX options removed after testing (report notes 4.20): code patch, runs
    videos-200k-old-fire/       GIFs of the 200k models on the old fire (report notes 4.11)
```

`<budget>` is the total training steps (`200k`, `300k`, `350k`, `450k`; the early `10k`, `40k` and `100k` runs are in `archive/old-local-saves/` under the same sub-paths). Only small results are tracked in git (summaries, `reeval.json`, `behaviour.json`, `message_probe.json`, figures, archive READMEs and patches; see `.gitignore`); checkpoints, training logs and GIFs stay out.
