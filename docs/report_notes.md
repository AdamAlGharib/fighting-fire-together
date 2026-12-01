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

**Meta-map studies (4.10-4.15; Alliance cluster, size-21 map, 5 seeds, re-evaluated on 100 fresh episodes per scenario plus unseen spread rates).** Scouts report fire clusters from the team's shared memory instead of one visible tile, and MAPPO's critics read a privileged global state. This is the largest gain since the wait-step fix: three-fire containment 19% -> 50% at 200k steps (one-tile reports -> `memory_critic`), better on every seed in every scenario, including spread rates never trained on (4.10). Why it works: the extinguishers gain from *knowing* about fires the scouts saw earlier, carried in the messages; a reward pointing at remembered fires only helps where fires start on fixed tiles (4.12). The memory reports need centralized training: with IPPO they make learning unstable (4.11), and with a centralized critic no single privileged input carries the gain, because the reports already hold most of it (4.13). Intent messages ("I'm going to this fire, ETA N", hand-coded or learned) do not make extinguishers split (4.14); measured on the true fire, the team already attends as many fires as the oracle on two fires, and on three fires attended fires barely move while containment varies widely. What does help three fires is more training: 1.5x the budget adds +17 points (50% -> 67%), while shifting the same budget toward three fires does not (4.15). Open: the 200k results are undertrained; the gap to the oracle on three fires (67% vs 99%) remains.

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
- **Memory did not fix it (4.7),** so we diagnosed run 3 directly: 80 evaluation episodes, each extinguisher movement turn classified by what the agent knew (`studies/diagnostics.py`).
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

Same settings as the memory study's feedforward arm (MAPPO, 100k-step curriculum `1@0.03,2@0.05,3@0.06,random@0.08`, 25k each, replay 0.3, random spawn, discovery-only spotting), seeds 7 and 8, same 20-episode evaluation suite. Script: `studies/jitter.py`. Outputs: `outputs/runs/100k/jitter-study/<arm>_seed<seed>/` (`training.json`, `extinguisher-diagnostics.txt` from `studies/diagnostics.py`), logs in `outputs/logs/100k/jitter-study/`.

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

IPPO trained on exactly the two best MAPPO arms of 4.8 (same settings, seeds 7 and 8, same 20-episode evaluation suite): `python -m fighting_fire_together.studies.jitter --study ippo-study --algorithm ippo --arms mask_cw0.5,coord_cw0.5`. Outputs: `outputs/runs/100k/ippo-study/`, logs in `outputs/logs/100k/ippo-study/`.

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

**Later results (kept as reported above, for this setting: size 17, 100k steps, one-tile reports).** On the meta-map (4.11, size 21, 200k), IPPO and MAPPO stay tied with one-tile reports, while MAPPO with a global-state critic is clearly ahead once reports come from shared memory. IPPO was not retrained at 300k (4.15), so how IPPO responds to more training is untested.

### 4.10 Meta-map: clusters from shared memory help; the global-state critic adds more

Idea (team sketch): scouts report fire *clusters* (centre and size) instead of one tile, the clusters become the extinguishers' coverage targets, and a fire stays reported after the scout has moved on ("it won't need to report it again").

- `clustering.py` (variant `"clusters"`): scouts broadcast up to 3 clusters `[has, x, y, size]`, largest first, of the fires they see now (`report_source="view"`) or of the team's shared memory of known fires (`"memory"`, the meta-map). Coverage targets are the clusters the extinguishers know about, weighted by size.
- `global_critic_state` with `mappo_global.py`: MAPPO whose critics read a privileged global state (true fire clusters, agent positions, building states, current reports, time) instead of the concatenated observations (task 6). Actors never see it.

Setup (`--study cluster-study`): map size 21 with a 150-step limit (with 100 steps even the oracle contains only 80% of three-fire episodes), 200k steps (50k per stage), the best 4.8 settings, seeds 7-11, one Slurm task per run on the Alliance cluster Nibi (about 1 h each). Arms: `nearest` (one-tile reports, baseline), `view`, `memory`, `view_critic`, `memory_critic`.

**How results are reported from here on.** Each final model plays 100 fresh episodes per scenario (seeds 20000+, never used before) on the four training scenarios and on three spread rates no stage trained on (`studies/reevaluation.py`); 4.15 adds three fires at random tiles. The training scenarios are not new environments: stages 1-3 use fixed ignition tiles and all stages the same buildings, so test episodes differ only in start tiles, spread randomness, and the random stage's ignition tile. Differences are paired (same seeds and episodes); a difference counts as real when its 95% CI over seeds excludes 0 (bold) and most seeds agree. Training-time evaluations (20 episodes, `summary.md` per study) gave the same rankings; per-seed counts are in `outputs/runs/200k/reevaluation/summary.md` and, for the 300k studies, `outputs/runs/300k/reevaluation/summary-<study>.md`.

Contained (mean ± sd over 5 seeds):

| study (mean ± sd over 5 seeds) | 1 fire, 0.03 (trained) | 2 fires, 0.05 (trained) | 3 fires, 0.06 (trained) | random tile, 0.08 (trained) | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random tile, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| random movement | 30% | 3% | 1% | 14% | 2% | 0% | 10% |
| `nearest` | 69 ± 8% | 44 ± 13% | 19 ± 7% | 42 ± 7% | 18 ± 7% | 8 ± 2% | 33 ± 8% |
| `view` | 75 ± 19% | 50 ± 12% | 20 ± 10% | 41 ± 11% | 22 ± 10% | 10 ± 5% | 35 ± 8% |
| `memory` | 93 ± 4% | 72 ± 9% | 40 ± 8% | 58 ± 6% | 37 ± 8% | 19 ± 6% | 45 ± 8% |
| `view_critic` | 91 ± 3% | 68 ± 7% | 41 ± 11% | 57 ± 8% | 33 ± 8% | 19 ± 5% | 47 ± 5% |
| `memory_critic` | **98 ± 2%** | **84 ± 3%** | **50 ± 12%** | **69 ± 6%** | **44 ± 7%** | **24 ± 8%** | **52 ± 9%** |
| oracle | 100% | 100% | 99% | 100% | 95% | 95% | 97% |

Paired differences (points, mean ± 95% CI; seeds better/worse):

| comparison | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| `memory_critic` − `nearest` | **+29 ± 9** (5/0) | **+41 ± 16** (5/0) | **+31 ± 14** (5/0) | **+28 ± 6** (5/0) | **+26 ± 10** (5/0) | **+16 ± 9** (5/0) | **+19 ± 4** (5/0) |
| `view` − `nearest` | +5 ± 27 (4/1) | +6 ± 15 (3/2) | +1 ± 19 (2/3) | −1 ± 19 (1/4) | +4 ± 17 (2/3) | +2 ± 9 (3/2) | +2 ± 18 (3/2) |
| `memory` − `view` | +19 ± 28 (5/0) | **+22 ± 12** (5/0) | **+20 ± 15** (5/0) | **+18 ± 17** (4/0) | +16 ± 17 (5/0) | +9 ± 12 (4/1) | +10 ± 16 (4/1) |
| `view_critic` − `view` | +16 ± 25 (4/1) | **+18 ± 12** (5/0) | **+21 ± 12** (5/0) | **+16 ± 10** (5/0) | **+11 ± 3** (5/0) | **+9 ± 6** (5/0) | **+12 ± 10** (5/0) |
| `memory_critic` − `memory` | +5 ± 7 (5/0) | **+12 ± 11** (5/0) | +10 ± 25 (3/2) | **+11 ± 11** (5/0) | +6 ± 17 (2/1) | +5 ± 17 (2/3) | +7 ± 14 (4/1) |
| `memory_critic` − `view_critic` | **+7 ± 3** (5/0) | **+17 ± 10** (5/0) | +9 ± 29 (3/2) | **+13 ± 12** (4/0) | +11 ± 15 (4/1) | +5 ± 13 (4/1) | +6 ± 16 (3/2) |

- **The meta-map is what helps, not clustering itself.** `memory` beats `nearest` on every seed in every scenario (+11 to +28 points); `view` (the same clusters, but only of fires in view now) is no better than `nearest`.
- **The global-state critic helps with either report source**: +9 to +21 over `view` (significant on six of seven scenarios), +5 to +12 over `memory` (significant on two). It is the first evidence here that centralized training pays off once the critic sees real global information.
- **`memory_critic` is the best setup**: ahead of `nearest` on every scenario and seed (+16 to +41), including the unseen spread rates. Against `view_critic` it is significantly better on 1 fire, 2 fires, and random starts, not on three fires or the unseen rates.
- **It carries over to a new fire layout.** On three fires at random tiles (added in 4.15; no arm here trained on random multi-fire layouts), `memory_critic` contains 38 ± 4% vs `nearest` 12 ± 5% (+25 ± 7, 5/0 seeds), and the global critic adds significantly to memory reports there (`memory_critic` − `memory`: +14 ± 9, 5/0).
- Task reward and extinguisher back-and-forth follow the same order (12-16% back-and-forth with the global critic, 16-26% without). Division of labour: 4.14.

### 4.11 IPPO on the meta-map: memory reports need centralized training

IPPO (local critics only) on the 4.10 setup: `ippo_nearest` and `ippo_memory`, seeds 7-11 (`--study ippo-cluster-study`), against the 4.10 MAPPO arms.

| study (mean ± sd over 5 seeds, 100 episodes each) | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| `ippo_nearest` | 75 ± 18% | 43 ± 17% | 20 ± 16% | 46 ± 11% | 24 ± 12% | 9 ± 7% | 36 ± 12% |
| `ippo_memory` | 55 ± 32% | 34 ± 35% | 16 ± 19% | 34 ± 21% | 17 ± 18% | 9 ± 11% | 27 ± 16% |
| `nearest` (MAPPO, 4.10) | 69 ± 8% | 44 ± 13% | 19 ± 7% | 42 ± 7% | 18 ± 7% | 8 ± 2% | 33 ± 8% |
| `memory` (MAPPO, 4.10) | 93 ± 4% | 72 ± 9% | 40 ± 8% | 58 ± 6% | 37 ± 8% | 19 ± 6% | 45 ± 8% |
| `memory_critic` (4.10) | 98 ± 2% | 84 ± 3% | 50 ± 12% | 69 ± 6% | 44 ± 7% | 24 ± 8% | 52 ± 9% |

- **Memory reports do not help IPPO; they make it unstable.** `ippo_memory` − `ippo_nearest` is −1 to −20 points (2 seeds better, 3 worse), with the widest seed spread of any arm: two seeds learn well (the best matches MAPPO), two learn and then collapse late (seed 7 at training time: 85/50/10/15% at 100k, 35/5/10/25% at 200k), one never learns. The cause is untested; IPPO's critics do see the memory reports, so it is not missing fire information.
- **With one-tile reports IPPO and MAPPO stay tied** (`nearest` − `ippo_nearest`: −6 to 0, mixed seeds), as in 4.9. Centralized training pays off only once the messages carry persistent, team-level information.
- `memory_critic` beats `ippo_memory` in every scenario (4-5 of 5 seeds, +15 to +51 points); most CIs are wide because of IPPO's spread.

### 4.12 Messages vs targets: the messages carry the memory gain

In 4.10 the report source set both what scouts broadcast (an observation) and which fires the coverage reward targets (reward shaping). `target_source` (in `clustering.py`) separates them: a 2x2 on `memory_critic` (`--study source-study`, seeds 7-11), whose other two corners are `view_critic` and `memory_critic`.

| study (mean ± sd over 5 seeds, 100 episodes each) | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| view messages + view targets (`view_critic`, 4.10) | 91 ± 3% | 68 ± 7% | 41 ± 11% | 57 ± 8% | 33 ± 8% | 19 ± 5% | 47 ± 5% |
| view messages + memory targets (`msg_view_tgt_memory`) | 96 ± 5% | 82 ± 13% | 53 ± 10% | 61 ± 9% | 46 ± 13% | 25 ± 6% | 47 ± 7% |
| memory messages + view targets (`msg_memory_tgt_view`) | 98 ± 2% | 83 ± 10% | **57 ± 7%** | **72 ± 7%** | 45 ± 9% | **27 ± 7%** | **55 ± 8%** |
| memory messages + memory targets (`memory_critic`, 4.10) | 98 ± 2% | 84 ± 3% | 50 ± 12% | 69 ± 6% | 44 ± 7% | 24 ± 8% | 52 ± 9% |

| comparison | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| memory messages only − `view_critic` | **+7 ± 6** (5/0) | +15 ± 22 (4/1) | +16 ± 20 (4/1) | +16 ± 19 (4/1) | +13 ± 24 (4/1) | +8 ± 15 (4/1) | +8 ± 14 (4/1) |
| memory targets only − `view_critic` | +5 ± 9 (4/1) | +14 ± 26 (4/1) | +12 ± 25 (4/1) | +5 ± 13 (4/1) | +13 ± 28 (4/1) | +6 ± 13 (3/1) | +0 ± 9 (3/2) |
| `memory_critic` − memory messages only | +0 ± 4 (1/2) | +2 ± 17 (2/3) | −6 ± 21 (1/4) | −3 ± 12 (2/3) | −2 ± 21 (2/3) | −3 ± 21 (2/3) | −2 ± 17 (2/3) |
| `memory_critic` − memory targets only | +2 ± 7 (3/1) | +3 ± 20 (2/3) | −2 ± 14 (2/3) | +8 ± 11 (4/0) | −3 ± 22 (2/3) | −1 ± 13 (1/4) | +5 ± 10 (4/1) |

- **Memory messages alone match the full setup** (`memory_critic` − memory messages only: −6 to +2 points, mixed seeds).
- **Memory targets alone help only where fires start on fixed tiles**: most of the gain on stages 1-3, but 61% vs 72% at random@0.08 and no gain over `view_critic` at random@0.10. On fixed tiles the reward can teach where fires usually are; when they can start anywhere, only the messages say where. On the 4.10-4.14 scenarios every seed points this way but each difference is within its CI; on three fires at random tiles (4.15) it is significant: memory messages only 43% vs memory targets only 31% (+12 ± 11, 5/0 seeds), and only the messages improve on `view_critic` (+18 ± 15, 5/0 vs +6 ± 11, 4/1).
- The halves are not additive: either alone captures most of the effect.

### 4.13 Critic ablation: no single part of the global state carries the gain

`memory_critic` with the true fire clusters (`critic_no_fires`) or the agent positions (`critic_no_positions`) zeroed in the critic's global state (`global_state_drop`; the size stays, only the information changes), seeds 7-11 (`--study critic-ablation`).

| study (mean ± sd over 5 seeds, 100 episodes each) | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| `memory` (critic on concatenated observations) | 93 ± 4% | 72 ± 9% | 40 ± 8% | 58 ± 6% | 37 ± 8% | 19 ± 6% | 45 ± 8% |
| `critic_no_fires` | 93 ± 6% | 76 ± 12% | 50 ± 8% | 67 ± 7% | 42 ± 10% | 21 ± 7% | 52 ± 6% |
| `critic_no_positions` | 95 ± 4% | 86 ± 6% | 56 ± 14% | 72 ± 5% | 45 ± 10% | 28 ± 9% | 53 ± 6% |
| `memory_critic` (full global state) | 98 ± 2% | 84 ± 3% | 50 ± 12% | 69 ± 6% | 44 ± 7% | 24 ± 8% | 52 ± 9% |

- **Neither removal is significant against the full state** (no positions: −6 to +3 points; no fires: 0 to +9 in favour of the full state, mixed seeds). The likely reason is redundancy: the state still holds the broadcast memory reports, which locate every fire the team knows about.
- The critic's value is therefore not tied to one input, but it is real (4.10). Removing the reports as well would be the cleaner test (not run). An early hint (at 100k, `critic_no_fires` no better than `memory`) did not hold by 200k.

### 4.14 Intent messages: "I'm going to this fire, ETA N" does not make extinguishers split

After a dispatch approach was dropped (a central coordinator is a single point of failure in the field), extinguishers announce which reported cluster they head for. Each then sees, per cluster, how many teammates are heading there, the best teammate's ETA, its own ETA, and whether it is heading there itself (`intent.py`; ETA = 2 x moves to cover + 2 x ceil(size / 9), since extinguishers move every other step). `intent_movement` infers the announcement from the extinguisher's moves; `intent_learned` lets the policy choose it as part of its action (5 moves x 4 announcements). On `memory_critic`, rewards unchanged, seeds 7-11 (`--study intent-study`).

**Separation metric** (`studies/separation.py`, 50 episodes per multi-fire scenario, scored on the true fire so every arm is measured alike): at each step with at least two fire clusters, *attended* = share of clusters with an extinguisher within 2 moves of having it in its 3x3 square. Random movement scores 14-16%, the oracle 37-50%. (*Spread*, distinct clusters that are some extinguisher's closest, is uninformative: random movement scores as high as any model.)

Contained:

| study | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| `memory_critic` (no intents) | 98 ± 2% | 84 ± 3% | 50 ± 12% | 69 ± 6% | 44 ± 7% | 24 ± 8% | 52 ± 9% |
| `intent_movement` | 96 ± 4% | 85 ± 10% | 56 ± 11% | 71 ± 9% | 47 ± 8% | 27 ± 6% | 54 ± 9% |
| `intent_learned` | 85 ± 9% | 57 ± 18% | 28 ± 14% | 49 ± 7% | 22 ± 12% | 10 ± 6% | 37 ± 8% |

Attended fires:

| study | 2 fires, 0.05 | 3 fires, 0.06 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) |
|---|---|---|---|---|
| random movement | 14% | 16% | 16% | 16% |
| `nearest` (one-tile reports, 4.10) | 26 ± 2% | 27 ± 2% | 26 ± 2% | 25 ± 2% |
| `memory_critic` | 37 ± 2% | 36 ± 3% | 33 ± 2% | 30 ± 2% |
| `intent_movement` | 39 ± 3% | 37 ± 3% | 33 ± 1% | 31 ± 2% |
| `intent_learned` | 39 ± 4% | 33 ± 3% | 32 ± 3% | 29 ± 3% |
| oracle | 37% | 46% | 44% | 50% |

- **Hand-coded intents change nothing**: containment −2 to +6 and attended fires −0.1 to +1.6 points against `memory_critic`, none significant.
- **Learned intents are worse**: −13 to −27 points of containment, on every seed in six of seven scenarios, and still improving at 200k (four times the actions, and nothing rewards an honest announcement): undertrained rather than shown to fail.
- **The team already attends as many fires as the oracle on two fires** (37% vs 37%); the meta-map is what raised attendance (+5 to +11 over `nearest`, all seeds). The gap is on three fires (30-36% vs 46-50%).

### 4.15 Work splitting on three fires: more training helps, rebalancing the curriculum does not

**Diagnostic** (existing 200k models): on steps with a cluster nobody is within 2 moves of, *doubled* = two or more extinguishers work the same cluster; *away* = share of extinguishers near no cluster.

| steps with an unattended cluster | 2 fires, 0.05 | 3 fires, 0.06 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) |
|---|---|---|---|---|
| doubled, `memory_critic` | 8 ± 1% | 10 ± 1% | 11 ± 2% | 11 ± 1% |
| doubled, `nearest` | 6 ± 1% | 6 ± 2% | 7 ± 1% | 7 ± 1% |
| doubled, oracle | 10% | 16% | 18% | 18% |
| away, `memory_critic` | 64 ± 3% | 45 ± 4% | 33 ± 2% | 30 ± 1% |
| away, oracle | 78% | 60% | 53% | 48% |

The oracle, which contains 99% of three-fire episodes, doubles up and is away *more* than the learners: piling on is not the failure (finishing one fire before moving on can beat splitting thinly). Each policy also reaches different states, so these per-step measures cannot diagnose a policy on their own. A planned per-extinguisher credit against doubling up (`suppression_credit` in `env.py`) was therefore not trained.

**Study** (`--study work-splitting`, seeds 7-11): 1.5x the budget (300k); the control is retrained at 300k so budget and curriculum are not confounded. `memory_critic` with the default curriculum scaled (75k per stage) against `rebalanced` (1 fire 45k, 2 fires 60k, 3 fires 75k, 3 fires at random tiles 75k, random start 45k: half the budget on three fires, no scenario under 45k). Fire stages `random2`/`random3` place fires at random tiles; the re-evaluation adds three fires at random tiles (spread 0.06), a layout no earlier arm trained on.

| study | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) | 3 fires at random tiles, 0.06 |
|---|---|---|---|---|---|---|---|---|
| `memory_critic`, 200k (4.10) | 98 ± 2% | 84 ± 3% | 50 ± 12% | 69 ± 6% | 44 ± 7% | 24 ± 8% | 52 ± 9% | 38 ± 4% |
| `memory_critic`, 300k (control) | 98 ± 1% | 92 ± 2% | 67 ± 4% | 78 ± 3% | 60 ± 6% | 36 ± 6% | 61 ± 5% | 50 ± 4% |
| `rebalanced`, 300k | 98 ± 2% | 88 ± 9% | 64 ± 9% | 78 ± 9% | 51 ± 14% | 30 ± 7% | 61 ± 9% | 46 ± 6% |
| random movement | 30% | 3% | 1% | 14% | 2% | 0% | 10% | 0% |
| oracle | 100% | 100% | 99% | 100% | 95% | 95% | 97% | 100% |

| comparison | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 | 3 fires, 0.08 | random, 0.10 | 3 fires, random tiles |
|---|---|---|---|---|---|---|---|---|
| `rebalanced` − control (300k) | −1 ± 3 (2/2) | −4 ± 15 (2/3) | −4 ± 17 (2/3) | −0 ± 16 (3/2) | −9 ± 27 (2/3) | −6 ± 18 (2/3) | −0 ± 14 (2/3) | −5 ± 13 (2/3) |
| control 300k − `memory_critic` 200k | +0 ± 3 (2/2) | +7 ± 6* (5/0) | +17 ± 16* (4/1) | +8 ± 8 (5/0) | +16 ± 12* (5/0) | +12 ± 8* (5/0) | +9 ± 15 (4/1) | +13 ± 10* (5/0) |

- **Rebalancing does not help** (−9 to 0 points, never more than 3 of 5 seeds better), not even on random-tile three fires, which it trained on (46% vs 50%). It learned three fires sooner (57% at 105k) but levelled off at about 70% from 180k (training-time evaluation).
- **More training does help**: +7 to +17 points on the multi-fire scenarios at 300k vs 200k (significant on four of seven), and three-fire containment was still rising at 300k. The 200k results are undertrained for three fires.
- **Splitting is not the bottleneck.** Across the memory-report MAPPO arms (4.10-4.15), attended fires on three fires (spread 0.06) stay at 32-38% (oracle 46%) while three-fire containment ranges from 28% to 67%; the extra training raised containment by 17 points and attendance by 1-3. The gains come from fighting the reached fires better, not from covering more of them.
- Random-tile three fires are harder than the fixed layout (control: 50% vs 67%; at 200k 38% vs 50%): part of the fixed-stage skill is tied to the layout. The extra budget helps there too (+13 ± 10, 5/0).

### 4.16 Scout search: scouts sat still and hugged walls; an exploration reward with no STILL fixes most of it

**Setup for 4.16-4.17.** Houses become rectangles (one 2x2, one 2x3, one 1x2 at random positions with a one-tile gap; a house is lost when any of its tiles burns), 300k steps with the 4.15 curriculum, `memory_critic`, seeds 7-11. The control (`memory_critic` with these houses) is retrained and shared by both studies. It contains fewer three-fire episodes than the 4.15 control, which had 1x1 houses (52% vs 67%).

**Why the control is weaker** (`nibi/jobs/diagnose_houses.py`, 50 episodes per seed). It is not a reporting problem: burning house tiles are in the scouts' memory as often as burning forest tiles or more (52-85% of burning steps vs 53-69%), inside a broadcast report as often (44-71% vs 39-62%), and detected at least as fast (mean 2.7-7.8 steps vs 5.3-7.9). Nor is the map much harder. Cross-evaluated on three fires at 0.06, the 1x1-trained control contains 65% on its own layout and 64% on rectangles, and saves more houses on rectangles than the rectangle-trained control does on its own layout (2.18 vs 2.07). The rectangle-trained control is weaker on both layouts (48% on rectangles, 54% on 1x1). **Training with rectangles made the policy worse, not the task harder.** A likely cause (not tested) is the house-loss penalty: larger houses are lost more often, so the −20 penalty fires more often and makes the reward noisier. This matches 4.17, where a larger penalty destabilized training. 4.16-4.17 compare only against their own control. Fire dynamics are the original ones (called the old dynamics from 4.18 on).

**Diagnostic** (control, deterministic actions, 20 episodes on five scenarios). Scouts chose STILL on 15% of their steps (one 200k seed: 66%). On those steps stale cells were always left and an unknown fire was burning 83-99% of the time. They stood at the map edge 32% of the time (random walk over valid moves: 18-20%) and were pinned there (several steps without leaving) 17% of the time. Only 17-51% of STILL steps had a (masked) wall move as the top choice, so the wall mask was not the whole cause. Their moves headed toward the stale side only 59% of the time (random walk 53%), with no fixed heading and no extra time near houses.

**The stale map is correct.** On 49k checks, every scout's staleness input matched the environment's own last-seen record exactly. What was missing was the incentive to use it, not the information.

Arms (each changes the scouts only):
- `scouts_move`: STILL is masked for scouts whenever a move is valid (`scouts_always_move`).
- `scouts_explore`: exploration reward 0.1 (default 0.02).
- `scouts_explore_high`: exploration reward 0.3.
- `scouts_coverage`: scout coverage shaping 0.05.
- `scouts_explore_move`, `scouts_explore_move_mid`, `scouts_explore_move_high`: no STILL plus exploration 0.1 / 0.2 / 0.3.

Scout behaviour comes from the scout and wall diagnostics. Stale cells is the mean number of interior cells unseen for longer than the stale limit (lower = fresher map). Team results are paired differences against the control (points of containment; * = 95% CI excludes 0):

| arm | STILL | at wall | stale cells | 2 fires, 0.05 | 3 fires, 0.06 | houses saved, 3 fires 0.06 |
|---|---|---|---|---|---|---|
| control | 15% | 32% | ~105 | - | - | 2.09 |
| `scouts_move` | 0% | 30% | 101 | +5 ± 19 (3/2) | +11 ± 17 (4/1) | 2.28 |
| `scouts_explore` (0.1) | 6% | 29% | 89 | +5 ± 16 (3/2) | **+13 ± 11*** (5/0) | 2.28 |
| `scouts_explore_high` (0.3) | 5% | 22% | 69 | +2 ± 11 (3/2) | +6 ± 12 (4/1) | 2.14 |
| `scouts_coverage` | 10% | 22% | 91 | +3 ± 10 (3/2) | +8 ± 23 (3/2) | 2.18 |
| `scouts_explore_move` (0.1) | 0% | 32% | 82 | **+8 ± 6*** (5/0) | +15 ± 26 (4/1) | 2.30 |
| `scouts_explore_move_mid` (0.2) | 0% | 27% | 82 | +4 ± 9 (3/1) | +7 ± 16 (4/1) | 2.12 |
| `scouts_explore_move_high` (0.3) | 0% | 23% | 67 | +7 ± 7 (5/0) | +12 ± 18 (4/1) | 2.23 |

- **Removing STILL alone** stops idling, but the scouts then pace along the wall (30%), and the map stays as stale as the control's.
- **The exploration reward is what makes scouts search.** At 0.3, stale cells drop to 67-69 and wall time to 22-23%. Measured by re-scanning (stale cells brought into view per scout step), the exploration arms reach 1.9-2.0. For comparison: control 1.4, random walk 0.7, and a scripted greedy scout that reads the stale map 2.4 (mean stale cells 62, about the floor for two scouts with this view radius).
- **Team results barely separate the arms.** Every arm is positive on two and three fires, but differences between the fix arms are within noise. Better search buys a modest, consistent gain, not a large one.
- **Chosen fix:** no STILL plus exploration 0.3 (`scouts_explore_move_high`; `SCOUT_BASE` in the registry). It searches best (no idling, wall time near a random walk's, map about as fresh as the greedy scout's), and its team results are within noise of the best arm. 4.17 and 4.18 build on it.
- **Negative result, removed:** a "stale compass" (scouts observe the share of stale cells to the north, east, south and west) did not help. Alone, it left scouts at the wall 36% of the time; with exploration 0.1, they idled 23% of the time. The option was removed before committing.

### 4.17 House protection (old dynamics): house-aware reports help a little; house-aware reward targets do not

Can extinguishers prioritize fires that threaten houses? Each fire cluster gets a threat value of 1 / (1 + Chebyshev distance to the nearest house tile). Arms:
- `threat_reports`: the threat is added to each cluster report, so extinguishers can see it.
- `threat_targets`: the coverage reward counts high-threat clusters more (target repeats weighted by threat, weight 2).
- The same on top of the 4.16 scout fix: `scouts` (the fix alone), `scouts_threat` (fix plus threat reports), and `scouts_penalty` / `scouts_threat_penalty` (house loss penalty 50 instead of 20).

Houses saved per episode (of 3; mean of 5 seeds; contained in brackets):

| arm | 2 fires, 0.05 | 3 fires, 0.06 | 3 fires, 0.08 (unseen) | 3 fires, random tiles |
|---|---|---|---|---|
| control | 2.73 (85%) | 2.09 (52%) | 1.03 (23%) | 2.08 (46%) |
| `threat_reports` | 2.80 (89%) | 2.27 (61%) | 1.11 (28%) | 2.14 (48%) |
| `threat_targets` | 2.78 (87%) | 2.14 (55%) | 0.96 (23%) | 1.99 (42%) |
| `scouts` | 2.79 (92%) | 2.23 (63%) | 1.19 (29%) | 2.08 (46%) |
| `scouts_threat` | 2.87 (93%) | 2.34 (64%) | 1.26 (31%) | 2.17 (51%) |
| `scouts_penalty` | 2.76 (88%) | 1.94 (55%) | 0.98 (25%) | 1.92 (44%) |
| `scouts_threat_penalty` | 2.83 (91%) | 2.31 (59%) | 1.18 (25%) | 2.25 (54%) |
| random movement | 0.37 (2%) | 0.10 (0%) | 0.02 (0%) | 0.33 (1%) |
| oracle | 2.97 (100%) | 2.91 (99%) | 2.65 (93%) | 2.96 (99%) |

Paired differences in houses saved (95% CI over seeds; seeds better/worse):

| comparison | 2 fires, 0.05 | 3 fires, 0.06 | 3 fires, 0.08 | 3 fires, random tiles |
|---|---|---|---|---|
| `threat_reports` − control | +0.07 ± 0.30 (4/1) | **+0.18 ± 0.16** (5/0) | +0.08 ± 0.24 (3/2) | +0.06 ± 0.12 (4/1) |
| `threat_targets` − control | +0.05 ± 0.18 (4/1) | +0.05 ± 0.56 (2/3) | −0.07 ± 0.35 (1/4) | −0.09 ± 0.17 (1/4) |
| `scouts_threat` − `scouts` | +0.09 ± 0.13 (5/0) | +0.11 ± 0.30 (3/2) | +0.07 ± 0.31 (2/3) | +0.09 ± 0.29 (3/2) |
| `scouts_penalty` − `scouts` | −0.03 ± 0.29 (3/2) | −0.29 ± 0.86 (3/2) | −0.21 ± 0.73 (2/2) | −0.15 ± 0.82 (3/2) |
| `scouts_threat_penalty` − `scouts` | +0.05 ± 0.15 (3/1) | +0.08 ± 0.16 (3/2) | −0.01 ± 0.24 (3/1) | **+0.17 ± 0.08** (5/0) |

- **Threat in the reports helps a little.** It is the only option significant on the trained three-fire scenario (+0.18 houses, 5/0), and the same direction holds on top of the scout fix (`scouts_threat` is the best arm on most columns). Containment also rises, but not significantly.
- **Threat in the reward targets does nothing.** This matches 4.12: telling extinguishers where things are works; shaping the reward toward them does not.
- **A larger loss penalty alone destabilizes training.** Two of five seeds collapse (35-37% on three fires, against 64-72% for the others). Combined with threat reports it trains stably, and it is the only significant gain on random-tile fires (+0.17, 5/0). On three fires at unseen spread, it contains less on all five seeds (−4 ± 5), so it may trade some containment for houses.
- The 4.16 scout fix alone saves more houses than the control on every multi-fire column (+0.06 to +0.17). Only random start at spread 0.08 is significant (+0.17 ± 0.17, 5/0).

### 4.18 Realistic fire: the old fire was unfair; under a calibrated fire the plain control is best

Two parts: calibrate the fire without training (`studies/fire_dynamics.py`), then retrain on the chosen setting (`--study realistic-fire`).

**The old rules.** A healthy tile ignites with probability 1 − (1 − α)^n, where n is its number of burning neighbours. A burning tile burns out with probability 1 − β per step. With β = 0.99, a tile burns for about 100 steps (longer than the 150-step episode), so fires hardly ever burn out. Extinguished tiles become healthy and were protected for only 3 steps (`reignition_cooldown`), so they re-ignited right behind the extinguishers. The model in the table below re-lit 102 extinguished tiles per three-fire episode (spread 0.08). Random movement saved almost no houses (0.13 of 3) and contained 0% of multi-fire episodes.

**Calibration** (`studies/fire_dynamics.py`). Random movement, the oracle, and one trained model (`scouts_explore_move_high` seed 7, trained on the old rules, not retrained) play 30 episodes per scenario on a grid of β ∈ {0.99, 0.95, 0.90} and cooldown ∈ {3, 15, 1000}; 1000 means extinguished ground never re-ignites. Contained (houses saved of 3; model re-ignitions per episode) on three fires:

| β | cooldown | random, 0.06 | random, 0.08 | oracle, 0.08 | model, 0.06 | model, 0.08 | model re-ignitions, 0.08 |
|---|---|---|---|---|---|---|---|
| 0.99 (old) | 3 (old) | 0% (0.13) | 0% (0.13) | 97% (2.63) | 87% (2.70) | 47% (1.60) | 102 |
| 0.99 | 15 | 0% (0.23) | 0% (0.03) | 97% (2.73) | 83% (2.57) | 50% (1.60) | 82 |
| 0.99 | 1000 | 0% (0.43) | 0% (0.23) | 100% (2.73) | 83% (2.67) | 57% (2.27) | 0 |
| 0.95 | 3 | 7% (0.93) | 0% (0.43) | 100% (2.90) | 93% (2.80) | 80% (2.37) | 3.8 |
| **0.95** | **15** | **13% (1.20)** | **7% (0.63)** | **100% (2.90)** | **93% (2.77)** | **80% (2.53)** | **2.2** |
| 0.95 | 1000 | 27% (1.43) | 7% (0.73) | 100% (2.90) | 93% (2.77) | 80% (2.50) | 0 |
| 0.90 | 15 | 100% (2.80) | 90% (2.03) | 100% (2.93) | 100% (2.93) | 100% (2.83) | 0.0 |

- **The burn-out rate sets the difficulty.** At β 0.90 random movement contains almost everything, so the task no longer needs a team. At 0.99 it contains nothing.
- **The cooldown mostly affects re-ignition,** and with it houses saved under the old β: with permanent protection, the model saves 2.27 houses on three fires at 0.08 instead of 1.60.
- **Chosen: β 0.95 with a 15-step cooldown** (`REALISTIC_FIRE` in the registry). A tile burns for about 20 steps, and extinguished ground stays protected for 15, like wetted fuel. Under these rules the task is neither trivial (random movement contains 7-43%) nor impossible (oracle 100%), and re-ignitions fall from about 100 to about 2 per episode.
- 30 episodes and one model per cell. This calibrates the environment; it does not compare methods.

**Retraining** (`--study realistic-fire`): β 0.95 and a 15-step cooldown, rectangular houses, 300k steps, seeds 7-11. All arms are retrained: the control `memory_critic` (no scout fix), plus `scouts`, `scouts_threat`, `scouts_penalty` and `scouts_threat_penalty` as in 4.17.

Contained (mean ± sd over seeds) and houses saved (mean):

| arm | 2 fires, 0.05 | 3 fires, 0.06 | 3 fires, 0.08 (unseen) | 3 fires, random tiles | houses, 3 fires 0.06 | houses, 3 fires 0.08 |
|---|---|---|---|---|---|---|
| `memory_critic` | 98 ± 1% | 92 ± 4% | 70 ± 5% | 90 ± 2% | 2.61 | 2.10 |
| `scouts` | 96 ± 7% | 85 ± 11% | 60 ± 19% | 85 ± 8% | 2.58 | 1.93 |
| `scouts_threat` | 97 ± 4% | 87 ± 10% | 65 ± 7% | 87 ± 5% | 2.54 | 2.00 |
| `scouts_penalty` | 97 ± 2% | 88 ± 6% | 65 ± 8% | 84 ± 3% | 2.57 | 2.07 |
| `scouts_threat_penalty` | 90 ± 9% | 73 ± 9% | 46 ± 7% | 75 ± 9% | 2.43 | 1.80 |
| random movement | 40% | 16% | 3% | 21% | 1.12 | 0.45 |
| oracle | 100% | 100% | 100% | 100% | 2.94 | 2.81 |

| comparison (contained, points) | 2 fires, 0.05 | 3 fires, 0.06 | 3 fires, 0.08 | 3 fires, random tiles |
|---|---|---|---|---|
| `scouts` − `memory_critic` | −2 ± 9 (2/3) | −7 ± 16 (1/4) | −10 ± 33 (1/4) | −5 ± 13 (2/3) |
| `scouts_threat` − `scouts` | +1 ± 13 (2/2) | +3 ± 21 (3/2) | +5 ± 25 (3/2) | +2 ± 16 (3/2) |
| `scouts_penalty` − `scouts` | +1 ± 12 (1/3) | +4 ± 12 (2/3) | +5 ± 22 (4/1) | −1 ± 14 (2/3) |
| `scouts_threat_penalty` − `scouts` | −6 ± 18 (1/4) | −12 ± 27 (1/4) | −14 ± 35 (1/4) | −10 ± 21 (1/4) |

- **The task is much easier for the learners than under the old dynamics,** on the same scenarios: the control contains 92% of three-fire episodes (52% in 4.17) and 90% at random tiles. The remaining gap to the oracle is on unseen spread (70% vs 100% on three fires at 0.08).
- **None of the 4.16-4.17 options improves on the plain control.** No difference is significant. The scout fix is lower on 4 of 5 seeds on three fires, and threat reports or the larger penalty on top of it are within noise. Threat reports with the larger penalty are lower on 4 of 5 seeds on every multi-fire scenario (houses −0.09 to −0.28).
- **Meaning:** the old-dynamics gains came from a fire that never burned out and re-lit behind the extinguishers. There, finding every burning tile and guarding houses was decisive. With fires that burn out and stay out, the extra scout reward and the house-aware inputs are not needed, and adding both of the house-aware options costs containment. Not tested: whether the control's scouts still idle under the new dynamics (the 4.16 diagnostic was not run on these models).
- Division of labour (separation summary): attended fires on three fires stay at 24-31% for every arm (oracle 41-46%), lower than under the old dynamics, plausibly because fires now burn out on their own.

## 5. Open work

Done since the first version of this list: the meta-map and global-state critic (task 6; 4.10-4.13), IPPO vs MAPPO with 5 seeds and 100-episode evaluations (4.11), division of labour measured on the true fire (4.14-4.15), scout search, house protection, and realistic fire dynamics (4.16-4.18), and the AI tool disclosure (`AI_USAGE.md`).

- **Settle the defaults after 4.18:** realistic fire (β 0.95, 15-step cooldown) and rectangular houses on the plain `memory_critic`; the scout fix and the house-aware options did not help there. Options that never helped anywhere (`threat_weight`, `suppression_credit`, intents) could be removed. Check first whether the 4.18 control's scouts still idle (the 4.16 diagnostic was not run on those models).
- **Unseen spread under realistic fire** is the largest remaining gap (three fires at 0.08: 70% vs the oracle's 100%).

- **More experience for three fires** (4.15): the 300k control was still improving. Either a larger budget, or *one shared network per role* (with an agent-id input: three times the experience per update for the extinguisher policy; the proposal's "one network per role").
- **Integrate memory messages into the core environment** (4.12: the messages carry the gain), replacing one-tile reports.
- **Learned messages** (the proposal's main experiment) and the message-shuffle test. If intents are revisited (4.14): a separate announcement output instead of combined actions, and a small reward for moving toward what was announced, so announcements carry meaning.
- **IPPO at the larger budget** (4.9 note): untested at 300k.
- **More seeds for 4.7-4.9** (2 seeds each, 20-episode evaluations): their smaller differences are not established.
- **Smaller items:** a partially observing greedy baseline (the proposal's "greedy policy", distinct from the oracle); threshold-based curriculum promotion (2.12); building loss at ignition (2.3); spawn tiles kept away from ignition tiles (in 20-49% of evaluation episodes an extinguisher starts within 2 tiles of a fire, which flatters every arm's absolute numbers equally).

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
python -m fighting_fire_together.studies.jitter
python -m fighting_fire_together.studies.jitter --study repro-check --arms coord_cw0.5 --seeds 7
python -m fighting_fire_together.studies.diagnostics outputs/runs/100k/mappo-run3

# Meta-map studies (4.10-4.18): one Slurm array task per arm and seed, then the summaries
python -m fighting_fire_together.studies.meta_map --study cluster-study --arms memory_critic --seeds 7 --no-summary
python -m fighting_fire_together.studies.meta_map --study cluster-study --seeds 7,8,9,10,11 --summarize
#   other studies: --study ippo-cluster-study | source-study | critic-ablation | intent-study | work-splitting
#                  | scout-search | house-protection | realistic-fire (300k)
python -m fighting_fire_together.studies.reevaluation --run outputs/runs/200k/cluster-study/memory_critic_seed7
python -m fighting_fire_together.studies.reevaluation --summarize cluster-study ippo-cluster-study source-study critic-ablation intent-study
python -m fighting_fire_together.studies.separation --run outputs/runs/200k/cluster-study/memory_critic_seed7
python -m fighting_fire_together.studies.separation --summarize cluster-study ippo-cluster-study source-study critic-ablation intent-study
python -m fighting_fire_together.studies.videos
#   other summaries: --summarize 300k/work-splitting (or 300k/scout-search, 300k/house-protection, 300k/realistic-fire)

# Fire-dynamics calibration (4.18): one setting per job, then the summary
python -m fighting_fire_together.studies.fire_dynamics --beta 0.95 --cooldown 15 \
    --model outputs/runs/300k/scout-search/scouts_explore_move_high_seed7
python -m fighting_fire_together.studies.fire_dynamics --summarize

# Table + training curves, references on the same seeds, videos
python -m fighting_fire_together report outputs/runs/40k/mappo-run2
python -m fighting_fire_together evaluate --checkpoint outputs/runs/40k/mappo-run2/model.pt --policy random
python -m fighting_fire_together evaluate --checkpoint outputs/runs/40k/mappo-run2/model.pt --policy oracle
python -m fighting_fire_together evaluate --checkpoint outputs/runs/40k/mappo-run2/model.pt \
    --scenarios 1@0.03,2@0.05 --episodes 2 --video outputs/runs/40k/mappo-run2/videos
```
