# Report notes: issues, fixes, and evidence

Working notes for the final report. Each issue lists what we saw, the evidence, the cause, what we changed, and where it stands. Numbers come from runs in `outputs/` (not committed); commands to reproduce them are at the end.

Status key: **Fixed** (change made and tested), **Partly fixed**, **Open**.

## Contents

1. [Summary](#1-summary)
2. [Issues and fixes](#2-issues-and-fixes)
3. [Design decisions](#3-design-decisions)
4. [Experiment log](#4-experiment-log)
5. [Open work](#5-open-work)
6. [Reproducing the numbers](#6-reproducing-the-numbers)

## 1. Summary

The prof's diagnosis (Nov 23) was right: the main problems were the setup, not IPPO/MAPPO themselves. In order of impact:

1. **The task was nearly unsolvable.** At the old spread rate (`alpha = 0.15`), even a perfect, all-seeing team of 3 extinguishers contained 0% of stage-3 episodes. No algorithm could learn much there.
2. **The reward did not measure what we cared about.** Buildings almost never counted as lost, scouts had no signal of their own, and nothing discouraged clustering.
3. **The PPO implementations had avoidable weaknesses.** IPPO's critic swamped its policy gradient, and the IPPO/MAPPO code differed in many places, so a comparison would not isolate the centralized critic.
4. **Learned behaviour exposed environment and evaluation traps.** Agents pushed into walls forever under deterministic evaluation, memorised a fixed route from the fixed spawn, scouts travelled as a pair, and later curriculum stages erased earlier ones.

After fixing (1)-(3), MAPPO contained stage 1 fully within 40k steps, but with fixed spawns that turned out to be largely a memorised route. Fixing (4) made the scouts spread out, find, and report fires, but extinguishers still ignored the reports (2.14, run 2 in 4.5). Encoding each report relative to the receiver and rewarding extinguishers for approaching *reported* fires fixed that: run 3 (4.6) is the first run with random spawns where extinguishers head to reported fires and MAPPO clearly beats random (stage 2: 50-60% contained vs 5%). Remaining: three simultaneous fires, some late-stage regression, and two-tile jitter, which the memory study (4.7) addresses.

## 2. Issues and fixes

### 2.1 Fire spread too fast: the task was close to unsolvable

- **Symptom.** After 10k steps, IPPO and MAPPO contained 0% of fires in every stage and scored no better than random (task reward about -235 to -249 for all, random about -220 to -239).
- **Evidence.** We scripted an *oracle*: extinguishers read the true fire state and each heads for its own nearest burning tile. It approximates the best a team can do. Containment over 20 episodes, 2 scouts:

  | alpha | extinguishers | stage 1 | stage 2 | stage 3 | random |
  |---|---|---|---|---|---|
  | 0.03 | 3 | 1.00 | 1.00 | 1.00 | 1.00 |
  | 0.06 | 3 | 1.00 | 1.00 | 1.00 | 1.00 |
  | 0.10 | 3 | 1.00 | 0.90 | 0.85 | 1.00 |
  | 0.15 | 3 | 0.70 | 0.15 | 0.00 | 0.75 |
  | 0.15 | 4 | 1.00 | 0.80 | 0.70 | 0.95 |

- **Cause.** Spread rate 0.15 outpaces 3 extinguishers that move every other step.
- **Fix.** Default `alpha` lowered to 0.06 (fastest rate the oracle fully contains with 3 extinguishers). Curriculum stages can set their own rate (`1@0.03:10000,2@0.05:10000,...`).
- **Status.** Fixed. This was also the prof's first suggestion ("start by slowing down the fire").
- **Report angle.** The oracle is a cheap solvability check worth describing in Methods: it separates "the algorithm failed" from "the task cannot be done".

### 2.2 The curriculum was not a curriculum

- **Symptom.** With fixed ignition stages 1, 2, 3 at the same `alpha = 0.15`, all stages scored the same (about -240).
- **Cause.** At that spread rate, one fire covers most of the map within 100 steps, so adding ignition points barely changes difficulty.
- **Fix.** Per-stage spread rate (issue 2.1). Random play now scores about -36, -140, -202, -200 across `1@0.03`, `2@0.05`, `3@0.06`, `random@0.08`: a real easy-to-hard progression.
- **Status.** Fixed.

### 2.3 Buildings still burning at the step limit counted as saved

- **Symptom.** Prof's issue 6.
- **Evidence.** Worse than described: with burnout rate `beta = 0.99`, a burning cell burns out with probability 0.01 per step, so a building on fire is almost never *burnt* within 100 steps. The -20 building penalty almost never fired at all.
- **Fix.** A building still burning when the episode hits its step limit counts as lost (penalty applied on the final step). Because the timeout now carries a penalty and the time step is observed, the trainer treats the step limit as a true terminal state (no bootstrapping past it).
- **Status.** Fixed. Open question for the team: should a building count as lost as soon as it *ignites* (stronger, earlier signal)?

### 2.4 IPPO's critic swamped its policy (implementation issue)

- **Cause.** IPPO used one network trunk for actor and critic. Returns are about -200, so the critic's squared error dominated the shared gradient (after clipping to 0.5), drowning the policy signal. MAPPO already had separate networks, so the comparison was unfair to IPPO.
- **Fix.** Separate actor and critic networks for both algorithms, plus value normalization (critics regress running-normalized returns), as recommended by Yu et al. (2022).
- **Status.** Fixed.

### 2.5 IPPO and MAPPO differed in more than the critic

- **Cause.** Two ~400-line files with independent changes.
- **Fix.** All PPO machinery moved to `ppo.py` and `training.py`. `ippo.py` and `mappo.py` now only declare what their critics see (about 25 lines each). A test fails if they ever differ in anything else.
- **Status.** Fixed. Supports the report's "change one thing at a time" evaluation design.

### 2.6 Scout view covered the whole map; views leaked through walls

- **Cause.** Scout radius 7 on a 15 x 15 interior means one scout sees everything from the centre, so scouting is pointless. Separately, upstream observations wrap around the map, so agents (and hand-coded messages) "saw" fires across a wall on the far side.
- **Fix.** Scout radius 4 (a 9 x 9 view); views and messages now stop at walls.
- **Status.** Fixed. View radii are now explicit for the report (scouts 4, extinguishers 2), as the earlier feedback asked.

### 2.7 Extinguishers camping instead of moving toward fire

- **Symptom.** Prof's issue 1.
- **Fix.** Coverage loss for extinguishers (prof's suggestion): `L = sum over burning tiles of the moves the closest extinguisher needs to bring the tile into its 3x3 suppression square`. Added as potential-based shaping, `w * (L(s) - gamma * L(s'))`, which does not change the optimal policy (Ng et al., 1999). A second extinguisher heading for an already-covered fire lowers `L` by nothing, so agents spread out. Weight 0.1.
- **Status.** Fixed (in use since run 1). The reignition cooldown (from the Nov 24 commit) also removes the extinguish-reignite-extinguish loop.

### 2.8 Scouts had no reason to move

- **Symptom.** Prof's issues 2 and 3: scouts earned nothing they could influence.
- **Fix.**
  - *Per-role rewards.* Every agent gets the shared task reward; scouts add scouting terms, extinguishers add coverage shaping. Each role is rewarded for what it controls.
  - *Shared scout memory.* Scouts observe a map of known fires and how long ago each cell was seen. Extinguisher views also refresh it, so a fire they put out is reported as cleared (answers "how do others know the fire went out?"). Extinguishers do not see this memory, so they still depend on scout messages.
  - *Exploration and spotting bonuses.* Scouts earn 0.02 per cell scanned that was not seen for 20 steps, and 0.5 per newly spotted fire. Re-scanning recent ground earns nothing.
- **Status.** Fixed, but see 2.10 and 2.11 for what the scouts then learned.
- **Consequence for MAPPO.** Roles now have different rewards, so MAPPO has one centralized critic per role (each sees all agents' observations).

### 2.9 Agents stuck pushing into walls during evaluation

- **Symptom.** In stage-2 videos, scouts reached the bottom corners and never moved again.
- **Evidence.** Action probabilities at the corners: scout 0 at (1, 15) chose WEST (into the wall) with 0.47; scout 1 at (15, 15) chose SOUTH (into the wall) with 0.84.
- **Cause.** A move into a wall is a silent no-op. Evaluation took each actor's most likely action; in an unchanging state, it repeats the same failed move forever. Training samples actions, so this did not show up there.
- **Fix.** Every observation carries an `action_mask`; the actor gives moves into walls zero probability (invalid action masking). Random play also picks only valid moves. `evaluate --sample-actions` evaluates with sampled actions for comparison.
- **Evidence the trap mattered** (run 1 checkpoint, same 20 seeds, task reward / contained):

  | scenario | argmax | sampled |
  |---|---|---|
  | 1@0.03 | 0.9 / 100% | 0.8 / 100% |
  | 2@0.05 | -94.2 / 25% | -51.7 / 30% |
  | 3@0.06 | -184.1 / 0% | -159.9 / 5% |
  | random@0.08 | -103.2 / 45% | -105.4 / 35% |

- **Status.** Fixed.

### 2.10 Scouts memorised a route instead of reacting to fire

- **Evidence.** From step 0, both scouts chose SOUTH with probability 0.83-0.89, regardless of where the fire was.
- **Cause.** All agents spawned in the top row. Walking straight down reveals about 9 never-seen cells per step, the fastest way to earn the exploration bonus; once at the bottom, everything nearby was just scanned, so nothing pays. With a fixed spawn and fixed ignition tiles, a memorised open-loop route is easy to learn.
- **Fix.** `--random-spawn`: agents start on distinct random tiles each episode (never on a building, fire, or fixed ignition tile). This was one of the two spawn options in the earlier feedback.
- **Status.** Fixed; effect measured in run 2.

### 2.11 Scouts moved as a pair instead of splitting

- **Symptom.** In stage 1, the two scouts travelled side by side.
- **Cause.** Both scouts share one scouting reward (computed on their combined view), so neither is penalised individually for overlapping; side by side, two radius-4 views overlap by about 90%, and the benefit of splitting only appears several steps later. The identical starting positions (2.10) made it worse.
- **Fix.** Scout coverage loss, the prof's coverage idea applied to scouts: `L = sum over stale cells of the moves the closest scout needs to bring the cell into view`. Potential-based like the extinguisher version, weight 0.01 (about +0.5 per useful step). Only the nearest scout counts per cell, so trailing another scout earns nothing, every step. Both coverage losses share one implementation (`_coverage(agents, targets, reach)`).
- **Status.** Fixed; effect measured in run 2.

### 2.12 Later curriculum stages erased earlier ones

- **Evidence.** Run 1: stage 2 reached 50% contained at the end of its stage, dropped to 0% while training on stage 3, and recovered only to 25%.
- **Cause.** Catastrophic forgetting: each stage trains only on its own scenario.
- **Fix.** `--replay 0.3`: after the first stage, 30% of episodes replay a uniformly chosen earlier stage. Episodes record both the curriculum stage and the scenario played.
- **Status.** Fixed; effect measured in run 2. Alternative still open: advance stages on a performance threshold (e.g. 80% contained) instead of a fixed step budget.

### 2.13 Smaller correctness issues

- Training episodes were seeded `seed + episode_index`, which on long runs would replay the evaluation seeds (10000+). Training now uses one unseeded RNG stream after the first reset.
- Evaluation during training could disturb the training RNG; it now saves and restores all RNG state (tested).
- The smoke-run entry point crashed (added a reward dict to a float); replaced by `evaluate --policy random`.
- A numpy integer in episode records broke JSON export; fixed.
- Agents' own (x, y) was read from environment internals; it is now an observation field (`position`), as the earlier feedback suggested.

### 2.14 Extinguishers do not act on scout messages (open)

- **Evidence.** Run 2 videos (4.5): fire reported continuously, extinguishers do not approach. Agents also jitter between two tiles. Replaying seed 10000 with the run-2 checkpoint (A-B-A = returning to the tile of two moves ago, counted on each agent's moving steps):

  | agent | A-B-A moves | mean top action probability | mean entropy (1 = uniform) |
  |---|---|---|---|
  | scouts S0, S1 | 18-26 of 100 | 0.35-0.60 | 0.67-0.89 |
  | extinguisher E3 | 42 of 50 (8 distinct tiles) | 0.66 | 0.60 |
  | extinguishers E2, E4 | 14-30 of 50 | 0.40-0.61 | 0.57-0.76 |

  Scouts are near-undecided (e.g. EAST 0.32 vs WEST 0.30 at the first oscillating tile), so argmax flips between neighbouring tiles. Extinguishers are more decided but still dither: their actions do not depend on the fire, so the best they learned is to head for where fires usually are and hover there.
- **Likely causes.**
  - The message is a global coordinate `(x, y)`; to use it, an extinguisher must subtract its own position inside a small MLP, from 6 message numbers among roughly 2,500 inputs (local map, memory, buildings).
  - Extinguisher coverage shaping rewards approaching *true* fires, including ones the extinguisher cannot know about; the reward and the information the agent has are misaligned.
  - 40k steps is short for learning this mapping with random spawns.
- **Fixes (implemented, being evaluated in run 3).**
  - *Reports relative to the receiver.* Each report is encoded as `[has_target, dx, dy]`, the fire's offset from the extinguisher (same information, egocentric form).
  - *Coverage over known fires.* Extinguisher coverage targets are the scouts' latest reports plus fires inside an extinguisher's own view, not the true fire state (prof's "partial reward for following the trail to a spotted fire"). The oracle keeps using the true state.
  - *Longer training.* 100k steps (25k per stage) instead of 40k.
- **Status.** Largely fixed: in run 3 extinguishers head to reported fires and MAPPO clearly beats random (4.6). Three simultaneous fires remain hard.

### 2.15 Scouts paid to watch one fire instead of searching

- **Symptom.** Scouts can stay at one fire front while new and reignited fires keep appearing there.
- **Cause.** The spotting bonus paid for every burning cell a scout saw that was not already *known* to burn. At a fire front, every spread or reignition is "new", so a scout earned the bonus repeatedly for watching instead of searching. Reignition itself is governed by the fire rules and the extinguishers (cooldown, suppression); the scout's incentive was ours to fix.
- **Fix.** A sighting counts only when the fire is in a cell nobody has observed recently (a *stale* cell, as for the exploration bonus). A scout watching a fire still reports it every step, which extinguishers depend on, but earns nothing extra for staying.
- **Status.** Fixed (after run 3; the memory study uses the new rule in every arm, so its arms compare fairly with each other but not directly with runs 1-3).

### 2.16 Agents jitter between two tiles (being studied)

- **Evidence.** See 2.14: two-tile back-and-forth on 18-26% of scout moves and up to 84% of an extinguisher's moves under argmax evaluation.
- **Cause.** Memoryless actors evaluated by their most likely move: when two moves are close in probability, or when the agent hovers around a learned spot, nothing stops it from undoing its previous step.
- **Candidate fixes, compared in the memory study (4.7).** (a) Observe the previous move (one-hot of the move made on the agent's last movement turn): the cheapest memory, enough to learn "do not reverse". (b) Recurrent (GRU) actors trained on 16-step sequences, as in recurrent MAPPO; also lets an extinguisher keep acting on a report after the scout moves on, as the proposal planned.
- **New metric.** Every evaluation now reports the back-and-forth rate per role (share of movement turns that return to the tile left on the previous movement turn), so the effect is measured, not eyeballed.

## 3. Design decisions

| Decision | Why | Alternative considered |
|---|---|---|
| Coverage losses as potential-based reward shaping | Agent positions cannot be backpropagated through; potential-based shaping keeps the optimal policy unchanged | Adding the loss to the PPO objective (not differentiable w.r.t. the policy) |
| Per-role rewards (task + role shaping) | Each role is rewarded for what its own actions change; scouts no longer get extinguisher noise | One team reward for everyone (original design) |
| MAPPO with one centralized critic per role | Roles have different rewards; standard MAPPO handling of heterogeneous agents | One team critic (only valid with one shared reward) |
| Critic input = concatenated local observations | Standard MAPPO variant; simplest centralized input | True global state or meta-map (planned, section 5) |
| Timeout treated as terminal | Time is observed and burning buildings are penalised at the limit, so the horizon is part of the task | Bootstrapping past timeouts (correct only when the limit is not part of the task) |
| Scout memory visible to scouts only | Keeps extinguishers dependent on messages, so the communication experiments stay meaningful | Shared with everyone (would make messages redundant) |
| Oracle as a reference, not a baseline | It reads the true state, so it is not a fair competitor; it bounds what is achievable | Full-view greedy as an "upper baseline" (same thing, framed as a baseline) |
| Fixed-budget curriculum with replay | Reproducible; matches the prof's "N steps per stage" | Threshold-based stage promotion (open) |
| Invalid-action masking | Removes a no-op that traps deterministic policies and wastes training samples | Penalising wall bumps (adds a reward term to tune) |

## 4. Experiment log

All runs: 17 x 17 grid, 100-step episodes, 2 scouts + 3 extinguishers unless noted, hand-coded coordinate messages, evaluation on fixed seeds 10000-10019 (20 episodes per scenario) with the most likely action.

### 4.1 Timing (old setup: 1 scout, alpha 0.15)

10k steps including evaluation: IPPO 249 s, MAPPO 179 s on a laptop CPU. IPPO is slower because it trains one critic per agent.

### 4.2 Oracle solvability sweep

See the table in 2.1.

### 4.3 Run 1: MAPPO, 40k steps, curriculum with per-stage alpha

Settings: `1@0.03:10000,2@0.05:10000,3@0.06:10000,random@0.08:10000`; shaping: extinguisher coverage 0.1, explore 0.02, spot 0.5; fixed spawn; no replay; no action masking. Wall time 810 s. Output: `outputs/mappo-curriculum-40k/` (the checkpoint no longer loads after the action-mask change; table, chart, and GIFs remain).

Final evaluation (task reward / contained):

| scenario | random | MAPPO run 1 | oracle |
|---|---|---|---|
| 1@0.03 | -20.6 / 35% | **0.9 / 100%** | 0.9 / 100% |
| 2@0.05 | -153.4 / 0% | -94.2 / 25% | 0.6 / 100% |
| 3@0.06 | -216.6 / 0% | -184.1 / 0% | -5.8 / 100% |
| random@0.08 | -187.8 / 5% | -103.2 / 45% | -2.9 / 100% |

Contained over training (end of each stage): stage 1 10% -> 100% -> 100% -> 100%; stage 2 0% -> 50% -> 0% -> 25%; stage 3 0% -> 5% -> 0% -> 0%; random 10% -> 20% -> 25% -> 45%.

Findings: stage 1 solved; forgetting (2.12); stage 3 never learned in 10k steps; random@0.08 still improving at the end; videos show scouts walking south and parking at the edge (2.9, 2.10).

### 4.4 Evaluation mode: argmax vs sampled

See the table in 2.9.

### 4.5 Run 2: MAPPO 40k with spawn, replay, and scout coverage

Settings: as run 1 plus `--random-spawn --replay 0.3 --scout-coverage-weight 0.01`, with action masking. Output: `outputs/mappo-curriculum-40k-v2/`.

Wall time 900 s. Final evaluation (task reward / contained); random and oracle re-scored in this run's environment (random spawn, masked random moves), same seeds:

| scenario | random | MAPPO run 2 | oracle |
|---|---|---|---|
| 1@0.03 | -23.9 / 35% | -37.0 / 30% | 0.9 / 100% |
| 2@0.05 | -123.2 / 5% | -152.8 / 5% | 1.7 / 100% |
| 3@0.06 | -196.9 / 0% | -195.4 / 0% | 1.9 / 100% |
| random@0.08 | -148.6 / 20% | -162.5 / 25% | 0.6 / 100% |

Contained over training (end of each stage): stage 1 25% -> 30% -> 30% -> 30%; stage 2 10% -> 5% -> 10% -> 5%; stage 3 5% -> 0% -> 10% -> 0%; random 25% -> 15% -> 15% -> 25%. The "contained" stage-1 episodes end in about 5.5 steps: fires that start next to a randomly spawned extinguisher, not fires the team went after.

Findings:

- **Scout fixes worked (2.9-2.11).** Videos show the scouts spread out (one mid-map, one along the top), find the fire, and report it every step. No pairing and no parking in corners.
- **Extinguishers ignore the reports.** In the stage-1 video, the fire is reported for 25+ steps while all three extinguishers stay near the edges. This isolates the prof's issue 3 ("communication isn't being learned") now that scouting works. See 2.14.
- **Run 1's stage-1 success was most likely route memorisation.** With fixed spawns and a fixed ignition tile, containing stage 1 only needed one memorised walk from the top row. With random spawns, MAPPO is at random level after 40k steps. For the report, this is an argument for randomised starts in evaluation: fixed layouts can overstate what was learned.
- **Caveat.** Three changes went in together (random spawn, replay, scout coverage), so this run cannot attribute the drop in stage-1 performance to one of them; the videos attribute the remaining failure to the extinguishers.

### 4.6 Run 3: MAPPO 100k with relative reports and known-fire coverage

Settings: as run 2 (random spawn, replay 0.3, scout coverage 0.01, action masking), plus relative report encoding and known-fire coverage targets (2.14); curriculum `1@0.03:25000,2@0.05:25000,3@0.06:25000,random@0.08:25000`. Output: `outputs/mappo-curriculum-100k-v3/`. Wall time 1,902 s (about 32 min).

Contained (task reward) at the end of each stage:

| after | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| stage 1 (25k) | 20% (-32) | 5% (-138) | 0% (-197) | 10% (-162) |
| stage 2 (50k) | 75% (-11) | 35% (-62) | 15% (-126) | 30% (-104) |
| stage 3 (75k) | 90% (-2) | 60% (-31) | 10% (-102) | 45% (-58) |
| final (100k) | 65% (-18.6) | 50% (-45.2) | 15% (-104.4) | 45% (-88.6) |
| random (ref.) | 35% (-23.9) | 5% (-123.2) | 0% (-196.9) | 20% (-148.6) |
| oracle (ref.) | 100% (0.9) | 100% (1.7) | 100% (1.9) | 100% (0.6) |

Findings:

- **First run that learns with random spawns.** MAPPO beats random on every scenario at every evaluation from 50k on; stage 2 goes from 5% (run 2) to 50-60%.
- **Extinguishers now follow reports.** In the stage-2 video (seed 10000), a scout reports the fire at step 4, two extinguishers reach it by step 12, and it is out at step 19 with no forest or building lost. Runs 1-2 never showed this. This is the main evidence that 2.14's fixes (relative reports, known-fire coverage) worked.
- **No catastrophic forgetting during stages 2-3:** stage 1 kept improving (20% -> 75% -> 90%) while training on later stages, consistent with replay (2.12) working.
- **Some regression in the final stage:** stage 1 fell from 90% to 65% and stage 2 from 60% to 50% while training on random@0.08. With 20 evaluation episodes per scenario, a 10-point change is within noise for one seed, but the stage-1 drop is larger; worth watching across seeds (memory study, 4.7).
- **Three simultaneous fires remain hard** (15%), though the task reward halved the damage versus random (-104 vs -197).
- The training-time evaluations of this run predate the back-and-forth metric (blank columns in its report table). Re-evaluating its checkpoint now gives back-and-forth rates of 18-29% for extinguishers and 11-19% for scouts on the video episodes.

### 4.7 Memory study: feed-forward vs previous move vs recurrent

Script: `scripts/run_memory_study.py`. Three arms differing only in actor memory (2.16), each trained on seeds 7 and 8 with run 3's settings (random spawn, replay 0.3, relative reports, known-fire coverage, scout coverage 0.01) and the discovery-only spotting rule (2.15). Runs go in parallel; random and oracle are scored on the same suite. Output: `outputs/memory_study_<timestamp>/summary.md`.

| arm | change |
|---|---|
| feedforward | none (control) |
| previous_move | agents observe the move made on their last movement turn |
| recurrent | GRU actors, 16-step sequences (critics stay feed-forward) |

Metrics: contained fraction, task reward, scout and extinguisher back-and-forth rates.

_Results pending._

## 5. Open work

- **Meta-map / global critic state (task 6).** Fire clusters (centre and size) as coverage targets and as the MAPPO critic input. Hook points: `env.coverage_targets()` and `MAPPO.critic_input`.
- **Learned messages** (proposal's main experiment) and the message-shuffle test.
- **IPPO runs on the same settings** for the IPPO vs MAPPO comparison, and multiple training seeds (at least 3) before claiming differences.
- **Partially observing greedy baseline** (the proposal's "greedy policy"), distinct from the oracle.
- **Threshold-based curriculum promotion** (alternative to 2.12).
- **Parameter sharing within a role** (the proposal's "one network per role"); currently one network per agent.
- **Building loss at ignition** (open question in 2.3).
- **AI tool disclosure.** Done: `AI_USAGE.md` now cites both OpenAI Codex and Anthropic Claude (Claude Code). Keep it current if other tools are used, and cite it in the report as the course requires.

## 6. Reproducing the numbers

```bash
# Oracle solvability sweep (one row; vary --alpha and --extinguishers)
python -m fighting_fire_together evaluate --policy oracle --alpha 0.1 --extinguishers 3 --eval-seed 0

# Run 2
python -m fighting_fire_together train --algorithm mappo \
    --curriculum 1@0.03:10000,2@0.05:10000,3@0.06:10000,random@0.08:10000 \
    --coverage-weight 0.1 --explore-weight 0.02 --spot-weight 0.5 --scout-coverage-weight 0.01 \
    --random-spawn --replay 0.3 --eval-episodes 20 --output outputs/mappo-curriculum-40k-v2

# Table + training curves, references on the same seeds, videos
python -m fighting_fire_together report outputs/mappo-curriculum-40k-v2
python -m fighting_fire_together evaluate --checkpoint outputs/mappo-curriculum-40k-v2/model.pt --policy random
python -m fighting_fire_together evaluate --checkpoint outputs/mappo-curriculum-40k-v2/model.pt --policy oracle
python -m fighting_fire_together evaluate --checkpoint outputs/mappo-curriculum-40k-v2/model.pt \
    --scenarios 1@0.03,2@0.05 --episodes 2 --video outputs/mappo-curriculum-40k-v2/videos
```
