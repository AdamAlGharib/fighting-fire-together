# Report notes: issues, fixes, and evidence

Working notes for the final report. Each issue lists what we saw, the evidence, the cause, what we changed, and where it stands. Numbers come from runs in `outputs/runs/<budget>/` with console logs in `outputs/logs/<budget>/` (not committed); commands to reproduce them are at the end.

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

After fixing (1)-(3), MAPPO contained stage 1 fully within 40k steps, but with fixed spawns that turned out to be largely a memorised route. Fixing (4) made the scouts spread out, find, and report fires, but extinguishers still ignored the reports (2.14, run 2 in 4.5). Encoding each report relative to the receiver and rewarding extinguishers for approaching *reported* fires fixed that: run 3 (4.6) is the first run with random spawns where extinguishers head to reported fires and MAPPO clearly beats random (stage 2: 50-60% contained vs 5%). Remaining: three simultaneous fires, some late-stage regression, and two-tile jitter. The memory study (4.7) found recurrent (GRU) actors the best memory option (consistent gain on random-start fires, +11% parameters, 1.28x training time), but no memory option removed extinguisher jitter. Investigating the jitter (2.16, 4.8) found a training flaw: extinguishers chose an action on every step but only moved on every other one, and the ignored choices were trained on as if they mattered, so half of their policy-gradient samples were noise. Masking those steps to STILL, with coverage weight 0.5, is the largest improvement so far: 98/100/55/70% contained on stages 1/2/3/random vs 50/22/2/18% for the same setup without the mask (and 65/50/15/45% for run 3). Extinguisher position sharing with per-agent difference rewards (2.17) may add a smaller gain on random starts, but that gain is within evaluation noise, and it does not yet produce a division of labour. The memory options were removed afterwards (4.7).

**How much to trust these numbers (details in 4.8, "Reliability").** Each contained percentage is the share of 20 fixed test episodes per scenario, averaged over two training seeds. The mask's improvement is consistent in every run (all four masked runs beat both unmasked runs on every scenario, by far more than evaluation noise) and matches the diagnosed mechanism, so we treat it as real; with only 2 seeds per arm it is not yet a formal significance result. Differences of about 10-15 points between the newer arms (e.g. coordination vs mask only) are within noise. Before the final report: re-evaluate on 100 episodes per scenario and train at least 3-5 seeds per arm. IPPO on the same settings (4.9) is roughly tied with MAPPO and also benefits fully from the fix.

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
- **Status.** Implemented after run 3; kept for now. The memory study's feedforward arm scored well below run 3 on the same seed (4.7), which raised the worry that this change hurt learning. The jitter study (4.8) uses the same rule and far exceeds run 3 once the wait-step flaw (2.16) is fixed, so the rule is not what held results back. A direct old-vs-new comparison on the fixed setup would still settle it.

### 2.16 Agents jitter between two tiles (cause found; largely fixed)

- **Evidence.** See 2.14: two-tile back-and-forth on 18-26% of scout moves and up to 84% of an extinguisher's moves under argmax evaluation.
- **Cause.** Memoryless actors evaluated by their most likely move: when two moves are close in probability, or when the agent hovers around a learned spot, nothing stops it from undoing its previous step.
- **Candidate fixes, compared in the memory study (4.7).** (a) Observe the previous move (one-hot of the move made on the agent's last movement turn): the cheapest memory, enough to learn "do not reverse". (b) Recurrent (GRU) actors trained on 16-step sequences, as in recurrent MAPPO; also lets an extinguisher keep acting on a report after the scout moves on, as the proposal planned.
- **New metric.** Every evaluation now reports the back-and-forth rate per role (share of movement turns that return to the tile left on the previous movement turn), so the effect is measured, not eyeballed.
- **Memory did not fix it (4.7),** so we diagnosed run 3 directly: 80 evaluation episodes, each extinguisher movement turn classified by what the agent knew (`scripts/diagnose_extinguishers.py`).
  - Jitter is rare with a fire in the agent's own view (6% of turns) and common when the only information is a scout report 11-15 tiles away (21% back-and-forth, 44% standing still).
  - It is *not* caused by the reports: of 808 reversals, only 4 followed a reported target that moved; 498 happened with the reported fire unchanged, and reports dropped out on only 89 of 3,752 turns.
  - The policy had simply not learned to follow distant reports: even the closest extinguisher moved toward the report on only 36% of its turns.
- **Root causes (training signal).**
  - *Ignored choices trained as real ones.* Extinguishers move every other step, but chose an action on every step; the off-step choice was discarded by the environment yet stored and trained with the full advantage. Half of every extinguisher's policy-gradient samples were therefore noise, and the only cue for which steps count was the normalised time input (a 0.01 difference).
  - *Weak, shared following signal.* One step toward a reported fire earns +0.1 coverage shaping, shared by all three extinguishers, against a per-step task-reward standard deviation of 2.7.
- **Fix.** On steps where an agent cannot move, its action mask allows only STILL. The masked actor then puts all probability on STILL, so those samples carry zero gradient, and the mask itself tells the agent which steps count. Coverage weight raised from 0.1 to 0.5 (potential-based, so the optimal policy is unchanged).
- **Status.** Largely fixed (4.8): containment rose sharply and the closest extinguisher now follows a report on about 70% of its turns. Remaining back-and-forth is concentrated in extinguishers with nothing to do (no fire seen, no report), where it is harmless wandering, and in extinguishers that are not the closest to a report (see 2.17).

### 2.17 Extinguishers cannot tell who should answer a report

- **Problem.** Every extinguisher hears every report, but sees teammates only within its view radius of 2, so it cannot know whether it is the closest to a reported fire. The team-shared coverage reward did not help either: the closest extinguisher's approach was credited equally to all three, and a non-closest one's approach changed nothing.
- **Design choice.** The intended behaviour is "scouts report to everyone; one extinguisher follows the trail; more join if the patch is large". We considered a dispatcher protocol (extinguishers send distances, the scout replies "extinguisher 2, go"), a contract-net auction. It reaches the same decision as plain position sharing (the scout would compute the same argmin each agent can compute locally), but adds two message rounds of delay, conflicting awards from two scouts, and, if the award is hand-coded, leaves the extinguisher little to learn. A learned dispatcher is a possible future extension.
- **Implemented (options, off by default).**
  - `share_positions` (`--share-positions`): extinguishers broadcast their positions; each observes, per report, how many teammates are closer to the reported fire (0 = it is the closest; ties go to the lower id). Off with `--no-communication`.
  - `agent_coverage` (`--agent-coverage`): each extinguisher's coverage shaping is a difference reward, the team term minus the team term without it, i.e. potential-based with phi_k = L(without k) - L. It is credited only for the coverage it provides itself, so a second agent heading for a covered fire gains nothing, while joining a large patch it can partly cover still pays. MAPPO then has one centralized critic per extinguisher (`env.reward_groups()`).
- **Status.** Partly effective (4.8): with coverage weight 0.5 it raised random-start containment on both seeds (80-85% vs 70%), but the closest extinguisher is no more likely to head for a report than the others (64-74% vs 64-73%), so the intended division of labour has not emerged. All extinguishers still converge on the reported fire, which is not costly with one or two fires but limits multi-fire episodes.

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

Settings: `1@0.03:10000,2@0.05:10000,3@0.06:10000,random@0.08:10000`; shaping: extinguisher coverage 0.1, explore 0.02, spot 0.5; fixed spawn; no replay; no action masking. Wall time 810 s. Output: `outputs/runs/40k/mappo-run1/` (the checkpoint no longer loads after the action-mask change; table, chart, and GIFs remain).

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

Settings: as run 1 plus `--random-spawn --replay 0.3 --scout-coverage-weight 0.01`, with action masking. Output: `outputs/runs/40k/mappo-run2/`.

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

Settings: as run 2 (random spawn, replay 0.3, scout coverage 0.01, action masking), plus relative report encoding and known-fire coverage targets (2.14); curriculum `1@0.03:25000,2@0.05:25000,3@0.06:25000,random@0.08:25000`. Output: `outputs/runs/100k/mappo-run3/`. Wall time 1,902 s (about 32 min).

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

Script: `scripts/run_memory_study.py` (removed with the memory options afterwards, see below; check out commit 52657ff to rerun it). Three arms differing only in actor memory (2.16), each trained on seeds 7 and 8 with run 3's settings (random spawn, replay 0.3, relative reports, known-fire coverage, scout coverage 0.01) and the discovery-only spotting rule (2.15). Runs go in parallel; random and oracle are scored on the same suite. Output: `outputs/runs/100k/memory-study/summary.md`.

| arm | change |
|---|---|
| feedforward | none (control) |
| previous_move | agents observe the move made on their last movement turn |
| recurrent | GRU actors, 16-step sequences (critics stay feed-forward) |

Metrics: contained fraction, task reward, scout and extinguisher back-and-forth rates.

Ran 2026-11-25 00:31-01:35, six runs in parallel. Output: `outputs/runs/100k/memory-study/summary.md` (full tables, including per seed).

**Afterwards:** the jitter study (4.8) showed the extinguisher problem was a training flaw, not missing memory, and its best setups use feed-forward actors. The previous-move and recurrent options were therefore removed from the code to keep it simple; the study's recurrent and previous-move checkpoints no longer load (feed-forward ones still do).

**Cost.**

| arm | parameters per actor | training time | vs control |
|---|---|---|---|
| feedforward | 181,701 | 49 min | 1.00x |
| previous_move | 182,021 (+0.2%) | 49 min | 1.00x |
| recurrent | 202,501 (+11%) | 62 min | 1.28x |

**Final evaluation, mean of seeds 7 and 8** (contained / task reward):

| arm | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| feedforward | 50% / -24.6 | 22% / -80.7 | 2% / -163.0 | 18% / -146.8 |
| previous_move | 57% / -18.2 | 30% / -77.0 | 5% / -148.4 | 30% / -113.2 |
| recurrent | **70% / -17.0** | **32% / -66.8** | 5% / -152.1 | **38% / -110.9** |
| random (ref.) | 35% / -23.9 | 5% / -123.2 | 0% / -196.9 | 20% / -148.6 |
| oracle (ref.) | 100% / 0.9 | 100% / 1.7 | 100% / 1.9 | 100% / 0.6 |

Per-seed contained: feedforward 30/5/0/15% (seed 7) and 70/40/5/20% (seed 8); previous_move 80/40/5/45% and 35/20/5/15%; recurrent 65/30/0/30% and 75/35/10/45%.

**Back-and-forth (mean of seeds; random is about 13-17%):** scouts: feedforward 13-23%, previous_move 12-32%, recurrent 9-14%. Extinguishers: feedforward 16-30%, previous_move 30-36%, recurrent 23-31%.

Findings:

- **Recurrent actors are the best memory option.** Highest containment and best task reward on stages 1, 2, and random, and the lowest, most consistent scout back-and-forth. On the random-start scenario both recurrent seeds beat both feed-forward seeds (contained 30-45% vs 15-20%; task reward -96 to -126 vs -136 to -158), so that gain exceeds seed-to-seed spread. On stages 1-2 the seed ranges overlap: a consistent direction but not yet conclusive with two seeds. Cost: +11% parameters, 1.28x training time.
- **Previous move is inconclusive.** One excellent seed and one poor one; the spread swamps any effect. It *increased* extinguisher back-and-forth (30-36% vs 16-30%), so it does not deliver the cheap "do not reverse" behaviour hoped for.
- **No memory option removed extinguisher jitter.** All arms stay above random's rate. Extinguisher back-and-forth is therefore not mainly a memory problem; part of it may be benign (hovering beside a fire still suppresses it with the 3x3 square), which the metric cannot tell apart from aimless dithering.
- **Three simultaneous fires remain unsolved** in every arm (2-5%).
- **Flag: the feedforward arm is clearly worse than run 3.** It differs from run 3 only in the discovery-only spotting rule (2.15), yet on the same training seed (7) it reached 30/5/0/15% contained vs run 3's 65/50/15/45%. Seed-to-seed spread is large (feedforward seed 8 reached 70/40/5/20%), so this is not proof, but the spotting change may have hurt learning (e.g. scouts no longer staying near fires that extinguishers are heading for). Every study arm used the new rule, so the arm comparison stays fair; the absolute numbers are not comparable with run 3.
- **Next step suggested:** rerun run 3's configuration with recurrent actors (old vs new spotting rule, or simply recurrent + old rule) to check whether the gains combine; add a third seed before stating effects in the final report.

### 4.8 Jitter study: wait-step masking and extinguisher coordination

Same settings as the memory study's feedforward arm (MAPPO, 100k-step curriculum `1@0.03,2@0.05,3@0.06,random@0.08`, 25k each, replay 0.3, random spawn, discovery-only spotting), seeds 7 and 8, same 20-episode evaluation suite. Script: `scripts/run_jitter_study.py`. Outputs: `outputs/runs/100k/jitter-study/<arm>_seed<seed>/` (`training.json`, `extinguisher-diagnostics.txt` from `scripts/diagnose_extinguishers.py`), logs in `outputs/logs/100k/jitter-study/`.

| arm (mean of seeds 7, 8) | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 | ext. back-and-forth |
|---|---|---|---|---|---|
| no mask, coverage 0.1 (memory study control) | 50% | 22% | 2% | 18% | 16-30% |
| run 3 (seed 7, old spotting rule) | 65% | 50% | 15% | 45% | - |
| mask, coverage 0.1 | 88% | 90% | 52% | 72% | 20-26% |
| **mask, coverage 0.5** | **98%** | **100%** | 55% | 70% | 9-20% |
| mask + coordination, coverage 0.1 | 80% | 80% | 40% | 75% | 18-33% |
| **mask + coordination, coverage 0.5** | **98%** | 95% | **60%** | **82%** | 13-20% |

Task reward (same order, stages 1/2/3/random): mask 0.1: -3.5/-5.2/-38.7/-20.9; mask 0.5: 0.0/1.2/-31.9/-18.1; coordination 0.1: -6.7/-7.3/-47.0/-38.2; coordination 0.5: 0.5/-0.1/-22.9/-11.3. ("Coordination" = `share_positions` + `agent_coverage`.)

Per-seed contained: mask 0.5: 95/100/60/70% and 100/100/50/70%; coordination 0.5: 95/90/45/80% and 100/100/75/85%.

Extinguisher behaviour on movement turns without a fire in own view (`extinguisher-diagnostics.txt`):

- Closest extinguisher moves toward a report: 36% (run 3) -> 70-71% (mask 0.5) -> 62-67% (coordination 0.5).
- Moves toward a report by rank (0 = closest): mask 0.5: 72/67/53% and 72/63/65%; coordination 0.5: 64/64/69% and 74/69/73%. No division of labour in either.
- Back-and-forth when the agent has no information at all: 31-45% in every arm (was 25% in run 3, when it mostly stood still); with a fire in view: 4-10%.

Findings:

- **Masking wait steps is the main fix.** It roughly doubles containment on every scenario at the same coverage weight, makes three simultaneous fires solvable about half the time (from 2%), and doubles the rate at which the closest extinguisher follows a report. Both seeds agree; the gap to the control is far larger than seed spread.
- **Coverage weight 0.5 beats 0.1** with the mask: higher containment on stages 1-2 and lower extinguisher back-and-forth, both seeds.
- **Coordination (position sharing + difference rewards) helps a little on random starts** at weight 0.5 (both seeds 80-85% vs 70%) and on stage 3 on one seed, but it is within seed spread elsewhere and slightly worse at weight 0.1. It does not make the closest extinguisher the one that goes: all extinguishers still head for reports at similar rates. Likely reasons: the shared task reward dominates the per-agent shaping, and with one or two fires, converging on the only known fire is not wrong.
- **Remaining jitter is mostly idle wandering**, not failure to act on information.
- **Spotting rule (2.15) is not the culprit.** These runs use the discovery-only rule and far exceed run 3.

**Reliability: what a cell means and how much luck is in it.**

- *What a cell is.* The model saved at the end of training (100k steps, not the best checkpoint along the way) plays 20 test episodes of that scenario with its most likely action; "contained" means every fire was out before the 100-step limit. The two training seeds' fractions are averaged. Every model, random movement, and the oracle play the same 20 episodes (evaluation seeds 10000-10019), so comparisons are paired. References on the same suite: random 35/5/0/20%, oracle 100% everywhere (some fires burn out unaided, hence random's 35% on stage 1).
- *Evaluation noise.* 20 episodes per seed is coarse: one episode moves a cell by 5 points, and a model whose true rate is 55% will often score 35-75% on 20 episodes. Averaging two seeds (40 episodes) gives roughly +/-15 points at mid-range rates.
- *Training-seed variance (the largest source).* Identical settings can end far apart: the memory study's feedforward control reached 30/5/0/15% (seed 7) and 70/40/5/20% (seed 8). Two seeds per arm is the minimum.
- *Selection.* We tried four arms and highlight the best two, which inflates the winners slightly.

Per-seed contained counts (out of 20; stages 1/2/3/random):

| arm | seed 7 | seed 8 |
|---|---|---|
| no mask, coverage 0.1 (control) | 6/1/0/3 | 14/8/1/4 |
| mask, coverage 0.1 | 16/17/8/14 | 19/19/13/15 |
| mask, coverage 0.5 | 19/20/12/14 | 20/20/10/14 |
| mask + coordination, coverage 0.5 | 19/18/9/16 | 20/20/15/17 |

Verdicts:

- **The mask is a real improvement.** Every masked run beats every unmasked run on every scenario (stage 2: 17-20 of 20 vs 1-8), gaps far beyond evaluation noise and beyond the seed spread seen so far, and the behaviour changed as the diagnosed cause predicts (closest extinguisher follows reports 70% of turns vs 36%). With 4 runs against 2 this is "consistent in every run", not a formal significance test.
- **Coordination's gain is not established.** On random starts it is 16-17 vs 14 of 20, i.e. two or three episodes, within noise; on stage 2 it goes the other way. Treat the two best arms as tied.
- **Absolute levels** (stages 1-2 nearly solved, three fires about half the time) are plausible but carry roughly +/-10-15 points.
- **Reproducibility is not the same as robustness.** Retraining `mask_cw0.5` and `coord_cw0.5` (seed 7) from scratch with the final code (`run_jitter_study.py --study repro-check`) reproduced every training episode, update, and evaluation of the original runs exactly. That shows the pipeline is deterministic, not that the seed was typical.

To firm up before the final report: re-evaluate the existing checkpoints on 100 episodes per scenario (cheap; cuts evaluation noise to about +/-5-7 points), train seeds 9-11 for the control, mask, and coordination arms, and report per-seed values or mean +/- spread next to every mean.

### 4.9 IPPO vs MAPPO on the final settings

IPPO trained on exactly the two best MAPPO arms of 4.8 (same settings, seeds 7 and 8, same 20-episode evaluation suite): `python scripts/run_jitter_study.py --study ippo-study --algorithm ippo --arms mask_cw0.5,coord_cw0.5`. Outputs: `outputs/runs/100k/ippo-study/`, logs in `outputs/logs/100k/ippo-study/`.

| setup (mean of seeds 7, 8) | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 | training time |
|---|---|---|---|---|---|
| random movement | 35% | 5% | 0% | 20% | - |
| MAPPO, no wait-step fix (start of this work) | 50% | 22% | 2% | 18% | 49 min |
| MAPPO, fix, coverage 0.5 | 98% | 100% | 55% | 70% | 45 min |
| IPPO, fix, coverage 0.5 | 90% | 82% | 62% | 78% | 39 min |
| MAPPO, fix + coordination | 98% | 95% | 60% | 82% | 51 min |
| IPPO, fix + coordination | 98% | 92% | 82% | 70% | 40 min |

Per-seed contained (out of 20): IPPO fix 19/16/13/16 and 17/17/12/15; IPPO fix + coordination 19/18/14/9 and 20/19/19/19 (MAPPO per seed in 4.8). Task reward, same order (IPPO): fix -2/-8/-24/-20; fix + coordination 0/-3/-10/-19. Extinguisher back-and-forth 11-21%, as for MAPPO. Training times are wall-clock with several runs in parallel, so only roughly comparable.

Findings:

- **The wait-step fix helps both algorithms.** IPPO with the fix far exceeds the unfixed MAPPO control on every scenario, so the fix is not specific to MAPPO's centralized critic.
- **IPPO and MAPPO are roughly tied.** MAPPO is ahead on stages 1-2 with the fix alone (stage 2: 20 and 20 of 20 vs 16 and 17, consistent on both seeds but only 3-4 episodes); IPPO is ahead on three fires (62-82% vs 55-60%) on every matched seed, but by only 1-5 episodes of 20; on random starts the algorithms trade places (one IPPO coordination seed contained only 9 of 20). None of the differences clearly exceeds the evaluation and seed noise in 4.8. This matches the literature, where IPPO is often competitive with MAPPO (Schroeder de Witt et al., 2020; Yu et al., 2022).
- **A likely reason MAPPO gains little:** its critic sees only the concatenated local observations, not a true global state, so it knows little more than the actors together. The planned meta-map critic input (task 6) is the change that would test centralized training properly.
- **IPPO trains about 15-20% faster** (smaller critic inputs).
- **No division of labour with IPPO either:** the closest extinguisher heads for a report about as often as the others (rank 0/1/2: 57-76% / 58-80% / 60-85%).

### 4.10 Cluster (meta-map) study: set up, not yet run

Idea (team sketch): scouts report *clusters* of fire (centre and size) instead of one tile; clusters are the extinguishers' targets, so separate clusters can go to separate extinguishers; and once a scout has seen a fire it stays reported, so the scout can move on and search ("it won't need to report it again").

Implemented as separate code so it can be compared before integrating:

- `clustering.py`, environment variant `"clusters"`. `cluster_fires` groups fire cells greedily: the cell with the most fires within `cluster_radius` (default 2, a 5x5 area) seeds a cluster that takes them all; repeat. Scouts broadcast up to `cluster_slots` (3) clusters `[has, x, y, size]`, largest first. Source `view`: fires the scouts see now. Source `memory`: the scouts' shared memory of known fires (the meta-map), so reports outlive the scout's view. Extinguisher coverage targets are the clusters of all fires they know about, each weighted by its size. Position sharing ranks extinguishers per cluster, as before.
- `global_critic_state` adds a privileged global state (true fire clusters, every agent's position, building states, current reports, time), used only by `mappo_global.py`: MAPPO whose critics read it instead of the concatenated observations (task 6).
- Core changes are behaviour-preserving hooks (`make_env` variants, `_read_messages`, `report_features`, `global_state`); an earlier checkpoint re-evaluates identically.

Study (`scripts/run_cluster_study.py`): a larger map, size 21 with a 150-step limit (the oracle contains 100/100/95/95% of stages 1/2/3/random, random movement 15/0/0/0%; size 21 with 100 steps leaves even the oracle at 80% on three fires). 200k steps (50k per stage), since 100k is undertrained (teammate's long runs: about 62-72% at 100k, about 94% from 500k on, IPPO about equal to MAPPO). Arms, all with the 4.8 best settings (mask, coverage 0.5, position sharing, per-extinguisher rewards), seeds 7 and 8: `nearest` (current protocol, baseline at the new size), `view`, `memory`, `view_critic`, `memory_critic`. Training speed is about 30-45 ms per step per process on a laptop CPU; a GPU does not help (small networks, CPU-bound simulation).

## 5. Open work

- **Division of labour between extinguishers (2.17).** Measure it where it matters (two separate reports at once), then try a stronger per-agent signal (larger coverage weight under `agent_coverage`, or reporting fire clusters so "this patch needs two" is explicit; ties into the meta-map).
- **Third seed** for the mask and coordination arms before final claims; combine with recurrent actors (4.7).

- **Meta-map / global critic state (task 6).** Implemented as a separate study (4.10); run it, then integrate the better report source into the core environment.
- **Learned messages** (proposal's main experiment) and the message-shuffle test.
- **IPPO vs MAPPO (4.9): done on 2 seeds, roughly tied.** Needs at least 3-5 seeds and 100-episode evaluations before claiming a difference; a meta-map critic input is the change most likely to separate them.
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
    --random-spawn --replay 0.3 --eval-episodes 20 --output outputs/runs/40k/mappo-run2

# Jitter study (4.8): all eight runs plus diagnostics and summary, or a subset
python scripts/run_jitter_study.py
python scripts/run_jitter_study.py --study repro-check --arms coord_cw0.5 --seeds 7
python scripts/diagnose_extinguishers.py outputs/runs/100k/mappo-run3

# Table + training curves, references on the same seeds, videos
python -m fighting_fire_together report outputs/runs/40k/mappo-run2
python -m fighting_fire_together evaluate --checkpoint outputs/runs/40k/mappo-run2/model.pt --policy random
python -m fighting_fire_together evaluate --checkpoint outputs/runs/40k/mappo-run2/model.pt --policy oracle
python -m fighting_fire_together evaluate --checkpoint outputs/runs/40k/mappo-run2/model.pt \
    --scenarios 1@0.03,2@0.05 --episodes 2 --video outputs/runs/40k/mappo-run2/videos
```
