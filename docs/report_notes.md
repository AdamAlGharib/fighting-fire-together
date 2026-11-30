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

### 4.10 Cluster (meta-map) study: clusters from shared memory help; the global-state critic adds more

Idea (team sketch): scouts report *clusters* of fire (centre and size) instead of one tile; clusters are the extinguishers' targets, so separate clusters can go to separate extinguishers; and once a scout has seen a fire it stays reported, so the scout can move on and search ("it won't need to report it again").

Implemented as separate code so it can be compared before integrating:

- `clustering.py`, environment variant `"clusters"`. `cluster_fires` groups fire cells greedily: the cell with the most fires within `cluster_radius` (default 2, a 5x5 area) seeds a cluster that takes them all; repeat. Scouts broadcast up to `cluster_slots` (3) clusters `[has, x, y, size]`, largest first. Source `view`: fires the scouts see now. Source `memory`: the scouts' shared memory of known fires (the meta-map), so reports outlive the scout's view. Extinguisher coverage targets are the clusters of all fires they know about, each weighted by its size. Position sharing ranks extinguishers per cluster, as before.
- `global_critic_state` adds a privileged global state (true fire clusters, every agent's position, building states, current reports, time), used only by `mappo_global.py`: MAPPO whose critics read it instead of the concatenated observations (task 6).
- Core changes are behaviour-preserving hooks (`make_env` variants, `_read_messages`, `report_features`, `global_state`); an earlier checkpoint re-evaluates identically.

Study (`studies/meta_map.py`): a larger map, size 21 with a 150-step limit (the oracle contains 100/100/95/95% of stages 1/2/3/random, random movement 15/0/0/0%; size 21 with 100 steps leaves even the oracle at 80% on three fires). 200k steps (50k per stage), since 100k is undertrained (teammate's long runs: about 62-72% at 100k, about 94% from 500k on, IPPO about equal to MAPPO). Arms, all with the 4.8 best settings (mask, coverage 0.5, position sharing, per-extinguisher rewards): `nearest` (current protocol, baseline at the new size), `view`, `memory`, `view_critic`, `memory_critic`. Training speed is about 30-45 ms per step per process on a laptop CPU; a GPU does not help (small networks, CPU-bound simulation).

**Run (Nov 29, Alliance cluster Nibi).** Seeds 7-11 (five instead of the planned two, at no extra wall time: one Slurm array task per arm and seed, 1 CPU each), 20 test episodes per scenario from seed 10000, final evaluation after 200k steps. Command per task: `python -m fighting_fire_together.studies.meta_map --study cluster-study --arms <arm> --seeds <seed> --no-summary`, then `--study cluster-study --seeds 7,8,9,10,11 --summarize`. Outputs: `outputs/runs/200k/cluster-study/` (`summary.md`, `references.json`, one folder per run with `extinguisher-diagnostics.txt`), logs in `outputs/logs/200k/cluster-study/`. Training time per run: 48-51 min for the global-critic arms, 57-67 min for the others (Nibi cores, all runs in parallel).

| arm (mean ± sd over 5 seeds) | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| random movement (reference) | 15% | 5% | 0% | 10% |
| `nearest` (one-tile reports, baseline) | 67 ± 3% | 44 ± 13% | 22 ± 13% | 38 ± 9% |
| `view` (clusters of what scouts see now) | 73 ± 23% | 43 ± 21% | 18 ± 19% | 35 ± 17% |
| `memory` (clusters of the shared meta-map) | 89 ± 11% | 74 ± 11% | 43 ± 13% | 44 ± 10% |
| `view_critic` (`view` + global-state critic) | 91 ± 4% | 59 ± 15% | 38 ± 14% | 46 ± 10% |
| `memory_critic` (`memory` + global-state critic) | **97 ± 4%** | **80 ± 6%** | **56 ± 12%** | **60 ± 18%** |
| oracle (reference) | 100% | 100% | 100% | 100% |

Per-seed contained out of 20 (seeds 7/8/9/10/11; scenarios 1@0.03, 2@0.05, 3@0.06, random@0.08):

- `nearest`: 14/13/13/13/14, 7/13/9/6/9, 4/7/7/1/3, 9/6/10/7/6
- `view`: 13/20/8/15/17, 7/12/2/11/11, 1/2/1/10/4, 5/7/5/13/5
- `memory`: 18/20/16/15/20, 16/16/12/17/13, 8/13/8/8/6, 8/11/6/10/9
- `view_critic`: 17/19/18/19/18, 7/13/13/15/11, 5/6/11/10/6, 6/11/10/9/10
- `memory_critic`: 20/18/20/20/19, 14/16/16/17/17, 12/12/12/7/13, 7/12/15/10/16

Paired differences (same seed, same test episodes), in points, with the number of seeds better/worse:

| comparison | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| `memory_critic` − `nearest` | +30 (5/0) | +36 (5/0) | +34 (5/0) | +22 (4/1) |
| `memory` − `nearest` | +22 (5/0) | +30 (5/0) | +21 (5/0) | +6 (3/2) |
| `view` − `nearest` | +6 (3/2) | −1 (2/2) | −4 (2/3) | −3 (2/3) |
| `memory` − `view` | +16 (3/0) | +31 (5/0) | +25 (4/1) | +9 (4/1) |
| `view_critic` − `view` | +18 (4/1) | +16 (3/0) | +20 (4/0) | +11 (4/1) |
| `memory_critic` − `memory` | +8 (3/2) | +6 (2/1) | +13 (3/2) | +16 (3/1) |

Task reward follows the same order (`memory_critic` −0.6/−18/−78/−95, `nearest` −19/−79/−181/−168, oracle about 0). Extinguisher back-and-forth: 12-16% with the global-state critic, 16-26% without (random movement 14-16%).

Findings:

- **The meta-map (clusters from shared memory) is what helps, not clustering by itself.** `memory` beats `nearest` on stages 1-3 on every seed (+21 to +30 points); `view`, the same clusters but only of fires in view now, is no better than `nearest` and is the least stable arm (seed sd up to 23 points). Keeping a fire reported after the scout has moved on is the part of the idea that matters.
- **The global-state critic helps in both report sources**, the first evidence in this project that centralized training with real privileged information pays off (task 6): +11 to +20 points over `view` (mostly 4 of 5 seeds) and +6 to +16 over `memory` (smaller, mixed per seed: within noise on its own). It also lowers back-and-forth and trains about 20% faster.
- **Best setup: `memory_critic`**, ahead of the baseline on every scenario on 5 of 5 seeds for stages 1-3 (4 of 5 on random starts), and the only arm whose stage-2 result is tight (80 ± 6%).
- **Still no division of labour.** Pooled over seeds, the closest extinguisher heads for a report about as often as its teammates in every arm (`memory_critic`: rank 0/1/2 move toward the report on 65/68/66% of turns; `nearest`: 61/57/52%). Clusters as targets did not, by themselves, make extinguishers split between fires.
- **Absolute level.** The larger map is harder: the best arm is far from the oracle on three fires and random starts (56% and 60% vs 100%), and 200k steps is still short of the plateau seen in longer runs, so these are comparisons at a fixed budget, not final performance.

Reliability: five seeds and 20 episodes per scenario (100 test episodes per arm and scenario in total). With seed sd of 10-20 points, a difference in means is only credible above about 15 points and when it holds on most seeds; the `memory` and `memory_critic` gains over `nearest` on stages 1-3 meet both (5 of 5 seeds, +21 to +36), while `memory_critic` vs `memory` and every random-start difference except `memory_critic` vs `nearest` do not. The cluster arms change both the messages and the extinguishers' coverage targets (clusters weighted by size), so this study cannot say which of the two causes the gain (4.12 separates them). IPPO on the same settings: 4.11.

**Re-evaluation on a larger, fresh test set.** The training-time evaluation above uses the curriculum scenarios themselves: stages 1-3 have fixed ignition tiles and every stage has the same fixed building layout, so test episodes differ from training only in agent start tiles, spread randomness, and (random stage) the ignition tile. It measures the trained task on new episodes, not generalization. `studies/reevaluation.py` replays every final checkpoint on 100 episodes per scenario from seed 20000 (never used before) and on three held-out scenarios with spread rates no stage was trained on (2@0.08, 3@0.08, random@0.10). Output: `outputs/runs/200k/reevaluation/summary.md` (per-seed counts out of 100 and all paired differences).

| study (mean ± sd over 5 seeds) | 1 fire, 0.03 (trained) | 2 fires, 0.05 (trained) | 3 fires, 0.06 (trained) | random tile, 0.08 (trained) | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random tile, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| random movement | 30% | 3% | 1% | 14% | 2% | 0% | 10% |
| `nearest` | 69 ± 8% | 44 ± 13% | 19 ± 7% | 42 ± 7% | 18 ± 7% | 8 ± 2% | 33 ± 8% |
| `view` | 75 ± 19% | 50 ± 12% | 20 ± 10% | 41 ± 11% | 22 ± 10% | 10 ± 5% | 35 ± 8% |
| `memory` | 93 ± 4% | 72 ± 9% | 40 ± 8% | 58 ± 6% | 37 ± 8% | 19 ± 6% | 45 ± 8% |
| `view_critic` | 91 ± 3% | 68 ± 7% | 41 ± 11% | 57 ± 8% | 33 ± 8% | 19 ± 5% | 47 ± 5% |
| `memory_critic` | **98 ± 2%** | **84 ± 3%** | **50 ± 12%** | **69 ± 6%** | **44 ± 7%** | **24 ± 8%** | **52 ± 9%** |
| oracle | 100% | 100% | 99% | 100% | 95% | 95% | 97% |

Paired differences (points, mean ± 95% CI over the 5 seeds; seeds better/worse; **bold** = CI excludes 0):

| comparison | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| `memory_critic` − `nearest` | **+29 ± 9** (5/0) | **+41 ± 16** (5/0) | **+31 ± 14** (5/0) | **+28 ± 6** (5/0) | **+26 ± 10** (5/0) | **+16 ± 9** (5/0) | **+19 ± 4** (5/0) |
| `memory` − `nearest` | **+24 ± 15** (5/0) | **+28 ± 22** (5/0) | **+21 ± 15** (5/0) | **+17 ± 15** (5/0) | **+19 ± 18** (5/0) | **+11 ± 9** (5/0) | +12 ± 14 (5/0) |
| `view` − `nearest` | +5 ± 27 (4/1) | +6 ± 15 (3/2) | +1 ± 19 (2/3) | −1 ± 19 (1/4) | +4 ± 17 (2/3) | +2 ± 9 (3/2) | +2 ± 18 (3/2) |
| `memory` − `view` | +19 ± 28 (5/0) | **+22 ± 12** (5/0) | **+20 ± 15** (5/0) | **+18 ± 17** (4/0) | +16 ± 17 (5/0) | +9 ± 12 (4/1) | +10 ± 16 (4/1) |
| `view_critic` − `view` | +16 ± 25 (4/1) | **+18 ± 12** (5/0) | **+21 ± 12** (5/0) | **+16 ± 10** (5/0) | **+11 ± 3** (5/0) | **+9 ± 6** (5/0) | **+12 ± 10** (5/0) |
| `memory_critic` − `memory` | +5 ± 7 (5/0) | **+12 ± 11** (5/0) | +10 ± 25 (3/2) | **+11 ± 11** (5/0) | +6 ± 17 (2/1) | +5 ± 17 (2/3) | +7 ± 14 (4/1) |
| `memory_critic` − `view_critic` | **+7 ± 3** (5/0) | **+17 ± 10** (5/0) | +9 ± 29 (3/2) | **+13 ± 12** (4/0) | +11 ± 15 (4/1) | +5 ± 13 (4/1) | +6 ± 16 (3/2) |

Re-evaluation findings:

- **The 4.10 ranking holds on 5x more, fresh test episodes**, and the per-arm numbers moved by only a few points (`memory_critic` 97/80/56/60% at training time vs 98/84/50/69% now). The training-time evaluation was therefore not lucky; seed-to-seed spread, not the test set, is now the main uncertainty.
- **The gains carry over to unseen spread rates.** `memory_critic` beats `nearest` on all three held-out scenarios on every seed (+16 to +26), with every CI excluding 0. Everything gets harder at faster spread (even the oracle drops to 95%), but the ranking is the same.
- **The global-state critic is the most reliable single effect**: `view_critic` − `view` is significant on six of seven scenarios, all on 5 of 5 seeds. On top of memory clusters it is smaller (`memory_critic` − `memory`: significant on two trained scenarios only).
- **`memory_critic` vs `view_critic`**: significant on 1 fire, 2 fires, and random@0.08; ahead but within noise on 3 fires and on the unseen scenarios. Say "best setup", not "significantly better than `view_critic` everywhere".

### 4.11 IPPO on the meta-map: memory clusters do not help independent learners

Question: is the 4.10 gain a communication effect that also helps IPPO (local critics only), and does the best centralized setup now beat IPPO? Script: `python -m fighting_fire_together.studies.meta_map --study ippo-cluster-study` (the 4.10 settings; only the learner changes). Arms `ippo_nearest`, `ippo_memory`, seeds 7-11, 200k steps, re-evaluated exactly like 4.10. Outputs: `outputs/runs/200k/ippo-cluster-study/`, `outputs/runs/200k/reevaluation/summary.md`. Training time about 1 h per run on Nibi.

| study (mean ± sd over 5 seeds, 100 episodes each) | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| `ippo_nearest` | 75 ± 18% | 43 ± 17% | 20 ± 16% | 46 ± 11% | 24 ± 12% | 9 ± 7% | 36 ± 12% |
| `ippo_memory` | 55 ± 32% | 34 ± 35% | 16 ± 19% | 34 ± 21% | 17 ± 18% | 9 ± 11% | 27 ± 16% |
| `nearest` (MAPPO, 4.10) | 69 ± 8% | 44 ± 13% | 19 ± 7% | 42 ± 7% | 18 ± 7% | 8 ± 2% | 33 ± 8% |
| `memory` (MAPPO, 4.10) | 93 ± 4% | 72 ± 9% | 40 ± 8% | 58 ± 6% | 37 ± 8% | 19 ± 6% | 45 ± 8% |
| `memory_critic` (4.10) | 98 ± 2% | 84 ± 3% | 50 ± 12% | 69 ± 6% | 44 ± 7% | 24 ± 8% | 52 ± 9% |

Per-seed contained out of 100 (seeds 7/8/9/10/11): `ippo_memory` 41/96/26/81/31, 17/85/9/54/4, 5/41/3/32/1, 28/66/15/43/18 (trained scenarios in table order); `ippo_nearest` 84/80/95/51/63, 47/59/58/21/31, 7/37/38/6/14, 35/59/55/37/45.

Training-time evaluations (20 episodes, 1 fire/2/3/random at 50k/100k/150k/200k) show how `ippo_memory` fails: seeds 8 and 10 learn steadily (seed 8 ends at 100/85/55/50%); seeds 7 and 9 learn and then collapse late (seed 7: 85/50/10/15% at 100k, 35/5/10/25% at 200k); seed 11 never gets off the ground (20/0/0/10% at 100k).

Findings:

- **Without centralized training, memory clusters do not help.** `ippo_memory` − `ippo_nearest` is negative on every scenario (−1 to −20 points, 2 seeds better, 3 worse), within its very wide noise. The meta-map's benefit in 4.10 is therefore not a pure communication effect: it needs a critic that sees more than one agent's view.
- **The problem is training stability, not a ceiling.** The best `ippo_memory` seed (8) is as good as the MAPPO memory arms (96/85/41/66 of 100), but 3 of 5 seeds collapse or never learn, giving the largest seed spread of any arm (sd up to 35 points). A plausible reason, not tested: with memory targets, each extinguisher's coverage reward depends on remembered fires anywhere on the map, which its local critic cannot predict well, so advantage estimates are noisy; MAPPO's critics (concatenated observations, or the global state) see the reports of the whole team.
- **`memory_critic` beats `ippo_memory` in every scenario** (on 5 of 5 seeds for three trained scenarios, 4 of 5 elsewhere; +15 to +51 points), but IPPO's spread makes most CIs include 0; against the stable `ippo_nearest` the comparison is cleaner (4.10 `memory_critic` vs `nearest`, and `nearest` ≈ `ippo_nearest`).
- **IPPO and MAPPO stay tied on one-tile reports** (`nearest` − `ippo_nearest`: −6 to 0 points, mixed seeds), as in 4.9. Centralized training only pays off once the messages carry persistent, team-level information.

### 4.12 Messages vs targets: either half recovers most of the memory gain; random starts need the messages

Question: in 4.10, `report_source` set two things at once, what scouts broadcast (an observation) and which fires the extinguishers' coverage reward targets (reward shaping). Which one causes the memory gain? A new `target_source` option in `clustering.py` (default: same as `report_source`, so earlier runs are unchanged) separates them. 2x2 on the best 4.10 setup (MAPPO with the global-state critic), seeds 7-11, 200k steps, re-evaluated like 4.10. Script: `python -m fighting_fire_together.studies.meta_map --study source-study`; outputs `outputs/runs/200k/source-study/` and the combined `outputs/runs/200k/reevaluation/summary.md`. Training 49-62 min per run on Nibi.

| study (mean ± sd over 5 seeds, 100 episodes each) | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| view messages + view targets (`view_critic`, 4.10) | 91 ± 3% | 68 ± 7% | 41 ± 11% | 57 ± 8% | 33 ± 8% | 19 ± 5% | 47 ± 5% |
| view messages + memory targets (`msg_view_tgt_memory`) | 96 ± 5% | 82 ± 13% | 53 ± 10% | 61 ± 9% | 46 ± 13% | 25 ± 6% | 47 ± 7% |
| memory messages + view targets (`msg_memory_tgt_view`) | 98 ± 2% | 83 ± 10% | **57 ± 7%** | **72 ± 7%** | 45 ± 9% | **27 ± 7%** | **55 ± 8%** |
| memory messages + memory targets (`memory_critic`, 4.10) | 98 ± 2% | 84 ± 3% | 50 ± 12% | 69 ± 6% | 44 ± 7% | 24 ± 8% | 52 ± 9% |

Per-seed contained out of 100 (seeds 7/8/9/10/11): `msg_memory_tgt_view` 99/100/100/95/96, 91/91/87/69/76, 63/64/55/50/51, 79/79/71/63/70, 55/50/51/33/38, 35/31/26/29/16, 59/65/55/43/52; `msg_view_tgt_memory` 99/99/98/88/95, 81/90/90/59/89, 54/59/58/36/57, 53/73/69/54/57, 48/50/60/24/49, 28/29/31/18/21, 39/55/49/42/51 (scenarios in table order).

Paired differences (points, mean ± 95% CI; seeds better/worse; **bold** = CI excludes 0):

| comparison | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| memory messages only − `view_critic` | **+7 ± 6** (5/0) | +15 ± 22 (4/1) | +16 ± 20 (4/1) | +16 ± 19 (4/1) | +13 ± 24 (4/1) | +8 ± 15 (4/1) | +8 ± 14 (4/1) |
| memory targets only − `view_critic` | +5 ± 9 (4/1) | +14 ± 26 (4/1) | +12 ± 25 (4/1) | +5 ± 13 (4/1) | +13 ± 28 (4/1) | +6 ± 13 (3/1) | +0 ± 9 (3/2) |
| `memory_critic` − memory messages only | +0 ± 4 (1/2) | +2 ± 17 (2/3) | −6 ± 21 (1/4) | −3 ± 12 (2/3) | −2 ± 21 (2/3) | −3 ± 21 (2/3) | −2 ± 17 (2/3) |
| `memory_critic` − memory targets only | +2 ± 7 (3/1) | +3 ± 20 (2/3) | −2 ± 14 (2/3) | +8 ± 11 (4/0) | −3 ± 22 (2/3) | −1 ± 13 (1/4) | +5 ± 10 (4/1) |

Findings:

- **Memory messages alone are enough.** Adding memory targets on top changes nothing (`memory_critic` − memory messages only: −6 to +2 points, mixed seeds). Memory messages with view targets is numerically the best arm on four of seven scenarios (3 fires, random@0.08, and two of the three unseen ones; on 2 fires at 0.08 the targets-only arm is 1 point higher), so it is at least as good as the full `memory_critic`.
- **Memory targets alone also recover most of the gain on the fixed-ignition stages** (1-3 fires: 96/82/53% vs `memory_critic` 98/84/50%), so the two halves are not additive: each one alone captures most of the effect, and combining them adds nothing.
- **But on random ignitions, the targets-only arm falls behind**: 61% vs 72% (memory messages only) and 69% (`memory_critic`) at random@0.08, and no gain at all over `view_critic` at random@0.10 (+0 ± 9). `memory_critic` beats it on random@0.08 on 4 of 4 differing seeds. A consistent explanation: in stages 1-3 the fires always start on the same tiles, so a reward that points at remembered fires can teach extinguishers *where fires usually are* without telling them anything; when the fire can start anywhere, only messages carry where it is. The pattern is consistent across seeds but each difference is within the 95% CI, so this is the best-supported reading, not a significance result.
- **What it means for "why memory helps":** the gain comes from extinguishers *knowing* about fires the scouts saw earlier. The reward-only route works only where fire locations are predictable, which the curriculum stages are and real wildfires are not. For the report: persistence of information in the messages is the mechanism; the reward-shaping half is mostly redundant.
- **Division of labour is unchanged** in every corner (closest vs other extinguishers heading to a report: 61-71% vs 64-74%).
- **Spread:** both new arms have one weaker seed (seed 10), so most differences against `view_critic` stay within the CI despite 4 of 5 seeds agreeing.

### 4.13 Critic ablation: no single part of the global state carries the critic's gain

Question: 4.10 showed the global-state critic helps (`view_critic` − `view`: +11 to +21 points; `memory_critic` − `memory`: +5 to +12). Which part of the privileged state does the critic use: the true fire locations or every agent's position? `global_state_drop` (in `clustering.py`) zeroes named parts of the global state, keeping its size, so only the information changes. Arms on `memory_critic`: `critic_no_fires` (no true fire clusters, no burning fraction) and `critic_no_positions` (no agent positions); the rest of the state (building states, the broadcast reports, time) is kept. Seeds 7-11, 200k steps, re-evaluated like 4.10. Script: `python -m fighting_fire_together.studies.meta_map --study critic-ablation`. Training 48-53 min per run on Nibi.

| study (mean ± sd over 5 seeds, 100 episodes each) | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| `memory` (critic on concatenated observations) | 93 ± 4% | 72 ± 9% | 40 ± 8% | 58 ± 6% | 37 ± 8% | 19 ± 6% | 45 ± 8% |
| `critic_no_fires` | 93 ± 6% | 76 ± 12% | 50 ± 8% | 67 ± 7% | 42 ± 10% | 21 ± 7% | 52 ± 6% |
| `critic_no_positions` | 95 ± 4% | 86 ± 6% | 56 ± 14% | 72 ± 5% | 45 ± 10% | 28 ± 9% | 53 ± 6% |
| `memory_critic` (full global state) | 98 ± 2% | 84 ± 3% | 50 ± 12% | 69 ± 6% | 44 ± 7% | 24 ± 8% | 52 ± 9% |

Per-seed contained out of 100 (seeds 7/8/9/10/11, scenarios in table order): `critic_no_fires` 96/83/98/91/97, 83/67/88/60/81, 58/49/40/46/59, 65/63/73/58/74, 52/32/51/32/44, 18/22/17/15/33, 53/48/56/44/59; `critic_no_positions` 96/99/89/95/98, 88/79/81/94/86, 51/35/60/71/65, 76/63/75/72/73, 37/35/42/57/55, 25/14/32/35/35, 51/43/60/54/56.

Paired differences (points, mean ± 95% CI over seeds; seeds better/worse): `memory_critic` − `critic_no_fires` +5 ± 10 (3/1), +9 ± 19 (3/2), +0 ± 16, +3 ± 10, +1 ± 19, +3 ± 7 (3/0), +0 ± 9; `memory_critic` − `critic_no_positions` +3 ± 7, −1 ± 8, −6 ± 25, −2 ± 14, −2 ± 12, −4 ± 16, −0 ± 14. None excludes 0. Against the concatenated-observation critic: `critic_no_positions` − `memory` +2 to +16 (2 fires: +14 ± 12, significant, 4/0 seeds), `critic_no_fires` − `memory` 0 to +10 (none significant).

Findings:

- **Neither part is necessary on its own.** Removing the agent positions changes nothing (−6 to +3 points against the full state, mixed seeds). Removing the true fire locations costs at most a few points (0 to +9 in favour of the full state, never significant); `critic_no_fires` sits between `memory` and `memory_critic` on most scenarios.
- **The likely reason is redundancy, not that the critic ignores the state.** The ablated states still contain the broadcast reports, which with memory reports are clusters of the fires the team knows about, so removing the true fire clusters removes only what the team does not know yet. The critic can also infer where fire is from building states and time. So this ablation says the critic's value is not tied to any single input; it does not show the global state is useless (4.10: it helps by +5 to +21 points).
- **An early hint did not hold.** At 100k steps (training-time evaluation, 20 episodes), `critic_no_fires` was at the level of `memory` (2 fires: 54% vs 52%; `memory_critic` 77%), suggesting the true fire locations speed up learning; by 200k it had caught up on most scenarios. With 20-episode evaluations and 4 seeds at that point, this is a hint at most.
- **Division of labour unchanged** (closest vs other extinguishers heading to a report: 59-65% vs 64-72%).
- **For the report:** the global-state critic's benefit (4.10) does not come from one privileged input; the information it adds overlaps with what the memory reports already carry. A cleaner test would remove the reports from the global state as well (not run).

### 4.14 Intent messages: "I'm going to this fire, ETA N" does not make extinguishers split

Question (team idea, after dropping a dispatch approach because of its real-world weaknesses: a central coordinator is a single point of failure and needs global communication): if extinguishers announce which reported fire cluster they are heading for and how long it will take, can each one decide whether to support a fire or spread out? Implemented as separate code (`intent.py`, variant `"intent"`, on top of `memory_critic`; rewards unchanged). Each extinguisher observes, per reported cluster: how many teammates are heading there, the best teammate's ETA, its own ETA, and whether it is heading there itself. ETA = 2 x moves until the cluster is in its 3x3 square (extinguishers move every other step) + 2 x ceil(cluster size / 9). Two arms differ only in how the announcement is chosen: `intent_movement` (hand-coded: the cluster its last move approached most) and `intent_learned` (the policy chooses it; its action is move x announcement, 20 choices instead of 5, with unreported clusters masked out). Seeds 7-11, 200k steps, re-evaluated like 4.10, and the separation metric below. Script: `python -m fighting_fire_together.studies.meta_map --study intent-study`. Training 44-48 min (`intent_movement`) and 52-58 min (`intent_learned`) per run.

**Separation metric** (`studies/separation.py`): 50 episodes per multi-fire scenario (2@0.05, 3@0.06 trained; 2@0.08, 3@0.08 unseen) from seed 20000; at every step with at least two true fire clusters (radius 2), *attended* = share of clusters with an extinguisher within 2 moves of having it in its 3x3 square. Random movement scores 14-16%, the oracle 37-50%. A second measure, *spread* (distinct clusters that are some extinguisher's closest), turned out uninformative: random movement scores 86-90%, as high as any model, because scattered agents are automatically closest to different clusters; reported in `outputs/runs/200k/separation/summary.md` but not used. Measured on the true fire, not each arm's reports, so all arms are scored alike.

Containment (mean ± sd over 5 seeds, 100 episodes each):

| study | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| `memory_critic` (no intents) | 98 ± 2% | 84 ± 3% | 50 ± 12% | 69 ± 6% | 44 ± 7% | 24 ± 8% | 52 ± 9% |
| `intent_movement` | 96 ± 4% | 85 ± 10% | 56 ± 11% | 71 ± 9% | 47 ± 8% | 27 ± 6% | 54 ± 9% |
| `intent_learned` | 85 ± 9% | 57 ± 18% | 28 ± 14% | 49 ± 7% | 22 ± 12% | 10 ± 6% | 37 ± 8% |

Attended fires (mean ± sd over 5 seeds):

| study | 2 fires, 0.05 | 3 fires, 0.06 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) |
|---|---|---|---|---|
| random movement | 14% | 16% | 16% | 16% |
| `nearest` (one-tile reports, 4.10) | 26 ± 2% | 27 ± 2% | 26 ± 2% | 25 ± 2% |
| `memory_critic` | 37 ± 2% | 36 ± 3% | 33 ± 2% | 30 ± 2% |
| `intent_movement` | 39 ± 3% | 37 ± 3% | 33 ± 1% | 31 ± 2% |
| `intent_learned` | 39 ± 4% | 33 ± 3% | 32 ± 3% | 29 ± 3% |
| oracle | 37% | 46% | 44% | 50% |

Per-seed contained out of 100 (seeds 7/8/9/10/11, table order): `intent_movement` 96/96/99/89/98, 86/83/92/69/93, 55/43/69/47/66, 74/57/80/67/76, 51/38/54/39/55, 30/19/34/26/24, 56/41/65/49/57; `intent_learned` 85/83/88/73/97, 71/35/54/46/80, 33/16/16/27/49, 51/47/47/41/60, 26/8/19/17/41, 16/5/5/7/16, 43/32/32/30/49.

Paired differences (mean ± 95% CI over seeds; seeds better/worse; * = CI excludes 0):

- Contained, `intent_movement` − `memory_critic`: −2 ± 7, +0 ± 15, +6 ± 15, +1 ± 17, +4 ± 14, +3 ± 14, +1 ± 16 (none significant).
- Contained, `intent_learned` − `memory_critic`: −13 ± 14 (1/4), −27 ± 26* (0/5), −22 ± 17* (0/5), −20 ± 10* (0/5), −21 ± 14* (0/5), −14 ± 13* (0/5), −15 ± 11* (0/5).
- Attended, `intent_movement` − `memory_critic`: +1.6 ± 2.7, +0.9 ± 3.7, −0.1 ± 1.2, +1.5 ± 3.2 points (none significant).
- Attended, `intent_learned` − `memory_critic`: +1.5 ± 3.4, −3.0 ± 1.7* (0/5), −1.0 ± 3.8, −0.9 ± 2.9.
- For scale, attended `memory_critic` − `nearest`: +5 to +11 points, significant on all four scenarios, 5/5 seeds: the measure does detect real differences.

Findings:

- **Hand-coded intents change nothing.** `intent_movement` matches `memory_critic` on containment (−2 to +6 points, none significant) and on attended fires (−0.1 to +1.6 points). The extinguishers receive the information but do not act on it differently; the closest extinguisher still heads for a report no more often than the others (63/63/58% for ranks 0/1/2, vs 65/68/66% without intents).
- **Learned intents make things worse, consistently.** `intent_learned` is worse than `memory_critic` on every seed in six of seven scenarios (−13 to −27 points). Its training curves are still rising at 200k (e.g. seed 9: 35/5/0/15% at 100k, 100/55/5/50% at 200k, training-time evaluation): with the move and the announcement in one action, the extinguishers' action space grows from 5 to 20 choices, which slows learning, and nothing rewards an announcement for being honest, so the messages need not mean anything. At this budget it is undertrained, not shown to fail.
- **Splitting is closer to the oracle than it looked.** On two fires at the trained rate, `memory_critic` already attends as many clusters as the oracle (37% vs 37%). The gap is on three fires (30-36% vs 46-50%) and at faster spread, where three extinguishers cannot cover every cluster anyway. "All on one" (every extinguisher closest to the same cluster) is *higher* for the oracle (18-24%) than for any model (4-18%): converging is sometimes the right call.
- **What it means.** The earlier diagnostic (no rank-0 preference) undersold division of labour: measured on the true fire, the trained teams already attend about as many fires as the oracle on two fires, and the meta-map (`memory_critic` vs `nearest`) is what raised attendance (+5 to +11 points). Telling extinguishers about each other's intents adds nothing on top. The remaining gap is on three simultaneous fires (attended 30-36% vs the oracle's 46-50%; contained 50% vs 99%). It is not a capacity limit: the oracle has the same three extinguishers that move every other step. It knows every fire and acts on it, so the gap is in what the learners do with the information they have, not in the information itself (intents added none).
- **Not tested:** rewarding honest announcements, longer training for `intent_learned`, or more extinguishers than fires.

### 4.15 Work splitting on three fires: more training helps, rebalancing the curriculum does not

**Diagnostic first (existing 200k models, `studies/separation.py`, 50 episodes per multi-fire scenario).** Two new measures, on steps with at least one fire cluster that no extinguisher is within 2 moves of: *doubled* = share of steps on which two or more extinguishers work the same cluster; *away* = share of extinguishers within 2 moves of no cluster at all.

| steps with an unattended cluster | 2 fires, 0.05 | 3 fires, 0.06 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) |
|---|---|---|---|---|
| doubled, `memory_critic` | 8 ± 1% | 10 ± 1% | 11 ± 2% | 11 ± 1% |
| doubled, `nearest` | 6 ± 1% | 6 ± 2% | 7 ± 1% | 7 ± 1% |
| doubled, oracle | 10% | 16% | 18% | 18% |
| away, `memory_critic` | 64 ± 3% | 45 ± 4% | 33 ± 2% | 30 ± 1% |
| away, oracle | 78% | 60% | 53% | 48% |

The oracle, which contains 99% of three-fire episodes, doubles up *more* and is away from every cluster *more* often than the learners. So piling on is not the failure (finishing one fire quickly before moving on can beat splitting thinly), and these per-step measures cannot diagnose a policy on their own: each policy reaches different states (the oracle meets small, early fires; the learners meet fires that have already spread). Attended fires remains the one measure on which the oracle clearly leads on three fires (46-50% vs 30-36%). Consequence: the planned unique-suppression credit (`suppression_credit` in `env.py`, which rewards tiles only one extinguisher clears) was not trained, since it would push against doubling up; the option and its test are kept.

**Study.** Three fires get a quarter of the 200k curriculum, all on fixed ignition tiles. At 1.5x the budget (300k; a 200k comparison would confound budget and curriculum, so the control is retrained at 300k), two arms on `memory_critic`, seeds 7-11: `memory_critic` (control: the default curriculum scaled, 75k per stage) and `rebalanced` (1 fire 45k, 2 fires 60k, 3 fires on the fixed tiles 75k, 3 fires at random tiles 75k, random start 45k: half the budget on three fires, no scenario below 45k). New fire stages `random2`/`random3` (N fires at random tiles; `random` is unchanged). Re-evaluation adds three fires at random tiles at spread 0.06 (a layout no earlier arm trained on). Script: `python -m fighting_fire_together.studies.meta_map --study work-splitting`; outputs `outputs/runs/300k/work-splitting/`, `outputs/runs/300k/reevaluation/`, `outputs/runs/300k/separation/`. Training 67-73 min (control) and 74-77 min (`rebalanced`) per run on Nibi. Two further arms with the suppression credit were planned and dropped after the diagnostic.

Contained (mean ± sd over 5 seeds, 100 episodes per scenario from seed 20000):

| study | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random, 0.10 (unseen) | 3 fires at random tiles, 0.06 |
|---|---|---|---|---|---|---|---|---|
| `memory_critic`, 200k (4.10) | 98 ± 2% | 84 ± 3% | 50 ± 12% | 69 ± 6% | 44 ± 7% | 24 ± 8% | 52 ± 9% | - |
| `memory_critic`, 300k (control) | 98 ± 1% | 92 ± 2% | 67 ± 4% | 78 ± 3% | 60 ± 6% | 36 ± 6% | 61 ± 5% | 50 ± 4% |
| `rebalanced`, 300k | 98 ± 2% | 88 ± 9% | 64 ± 9% | 78 ± 9% | 51 ± 14% | 30 ± 7% | 61 ± 9% | 46 ± 6% |
| random movement | 30% | 3% | 1% | 14% | 2% | 0% | 10% | 0% |
| oracle | 100% | 100% | 99% | 100% | 95% | 95% | 97% | 100% |

The last column is a layout no earlier arm and not the control trained on; `rebalanced` trained on it for 75k steps. Per-seed contained out of 100 (seeds 7/8/9/10/11, table order): control 99/97/99/99/98, 92/90/95/93/89, 64/66/75/67/65, 73/77/80/82/77, 54/56/69/61/60, 29/31/43/36/40, 59/58/64/68/56, 50/47/53/56/46; `rebalanced` 99/99/95/100/96, 93/94/73/91/88, 67/76/53/64/58, 86/83/63/83/74, 61/66/32/55/43, 36/36/21/32/26, 72/65/52/64/50, 42/54/38/46/48.

Paired differences (points, mean ± 95% CI over seeds; seeds better/worse; * = CI excludes 0). Same seeds and test episodes across budgets, so the 300k-vs-200k pairs are paired too:

| comparison | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random, 0.08 | 2 fires, 0.08 | 3 fires, 0.08 | random, 0.10 | 3 fires, random tiles |
|---|---|---|---|---|---|---|---|---|
| `rebalanced` − control (300k) | −1 ± 3 (2/2) | −4 ± 15 (2/3) | −4 ± 17 (2/3) | −0 ± 16 (3/2) | −9 ± 27 (2/3) | −6 ± 18 (2/3) | −0 ± 14 (2/3) | −5 ± 13 (2/3) |
| control 300k − `memory_critic` 200k | +0 ± 3 (2/2) | +7 ± 6* (5/0) | +17 ± 16* (4/1) | +8 ± 8 (5/0) | +16 ± 12* (5/0) | +12 ± 8* (5/0) | +9 ± 15 (4/1) | - |

Attended fires (separation metric, mean ± sd over seeds; oracle in brackets): control 38/37/35/33/31% and `rebalanced` 38/38/34/32/31% on 2 fires 0.05 / 3 fires 0.06 / 2 fires 0.08 / 3 fires 0.08 / 3 fires at random tiles (oracle 37/46/44/50/42%); `memory_critic` at 200k 37/36/33/30%.

Training-time evaluations (20 episodes, mean over seeds, at the end of each stage): the control's three-fire containment rose 12% (75k) -> 52% (150k) -> 66% (225k) -> 74% (300k), still climbing; `rebalanced` reached 57% at 105k but levelled off from 180k (70%, 70%, 68%). Random-tile three fires, which only `rebalanced` trained on: 35% (105k), 45%, 52%, 52%.

Findings:

- **Spending more of the budget on three fires does not help.** `rebalanced` is within noise of the control everywhere (−9 to −0 points, never more than 3 of 5 seeds better), including on three fires at random tiles, the layout it trained on for 75k steps and the control never saw (46% vs 50%). It learns three fires sooner (57% at 105k) but levels off lower, plausibly because its other scenarios get fewer steps and its three-fire experience is split across two layouts; with 20-episode training-time evaluations this is a hint, not a result.
- **More training does help, a lot.** The same setup with 1.5x the budget (300k vs 200k, same curriculum proportions) gains on every multi-fire scenario: +17 points on three fires (50% -> 67%), +16 and +12 on two and three fires at the unseen faster spread, significant on four of seven scenarios and better on 4-5 of 5 seeds. Containment of three fires was still rising at 300k. 200k was undertrained for three fires; the best next lever is budget (or sample efficiency, e.g. a shared network per role), not the curriculum split.
- **Three fires at random tiles are harder than the fixed three-fire stage** (control: 50% vs 67% at the same spread), so part of the fixed-stage skill is tied to the fixed layout. Training on random tiles did not close that gap at this budget.
- **Splitting barely moves; containment does.** Across the memory-report MAPPO arms of 4.10-4.15 (every arm with the meta-map and a centralized critic), attended fires on three fires stay at 28-38% (oracle 46-50%), while three-fire containment ranges from 28% to 67%. More training raised three-fire containment by 17 points with attended fires up only 1-3 points. So the gains come from *how well* extinguishers fight the fires they reach (speed, sequencing, finishing a fire before moving on), not from spreading over more fires; the earlier diagnostic points the same way (the oracle piles on more, not less). The remaining gap to the oracle (67% vs 99% on three fires) is therefore not primarily a division-of-labour problem in the "split over more fires" sense.
- **For the report:** the meta-map setup is still undertrained at 200k; division of labour, measured as attending separate fires, saturates early and is not the bottleneck; more experience, not a different mix of experience, is what improves three-fire performance.

## 5. Open work

- **Division of labour between extinguishers (2.17).** Measured (4.14, attended fires on the true fire): `memory_critic` already attends as many fires as the oracle on two fires; intent messages (hand-coded or learned) add nothing; the remaining gap is on three fires, and the oracle (same team) shows it is learnable. Open: see the proposals in section 5.
- **Proposals to improve division of labour (from 4.13-4.14).** Status after 4.15: the diagnostic (5) showed piling on is not the failure, so the suppression credit (1) was not trained; the rebalanced curriculum (2) did not help; more training did. Remaining: (3) shared network per role for sample efficiency, and (4) if learned intents are revisited. The evidence: extra information does not help (intents, critic ablation), two fires are already at oracle attendance, and the three-fire gap is learnable (the oracle uses the same team). So the levers are credit assignment and training signal, not more messages.
  1. *Credit for unique suppression*: each extinguisher is rewarded for burning tiles that only its own 3x3 square clears; doubling up on one fire earns nothing extra while another burns. A difference reward on the task itself, beside the existing difference coverage reward (`agent_coverage`), whose weight (0.5) could also be raised.
  2. *Train on what is hard*: more curriculum steps on two and three fires, and multi-fire stages with random ignition tiles instead of fixed ones, so splitting cannot be memorised (this also removes the near-ignition starts that flatter evaluation).
  3. *One shared network per role* (with an agent-id input): three times the experience per update for the extinguisher policy, the proposal's "one network per role".
  4. *If learned intents are revisited*: a separate announcement output instead of 20 combined actions, and a small reward when the extinguisher moves toward what it announced, so announcements mean something.
  5. *Diagnose first (cheap)*: on existing models, measure how often two extinguishers clear the same fire while another cluster is unattended, to confirm doubling-up is the failure on three fires.
- **Third seed** for the mask and coordination arms before final claims; combine with recurrent actors (4.7).

- **Meta-map / global critic state (task 6).** Done (4.10, 4.11; 5 seeds, re-evaluated on 100 episodes and unseen spread rates): memory clusters plus the global-state critic is best, and the memory gain needs centralized training (IPPO with memory is unstable). Messages vs targets (4.12): memory messages are enough. Critic ablation (4.13): no single part of the global state carries the gain. Next: integrate memory messages into the core environment.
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
python -m fighting_fire_together.studies.jitter
python -m fighting_fire_together.studies.jitter --study repro-check --arms coord_cw0.5 --seeds 7
python -m fighting_fire_together.studies.diagnostics outputs/runs/100k/mappo-run3

# Meta-map studies (4.10-4.15): one Slurm array task per arm and seed, then the summaries
python -m fighting_fire_together.studies.meta_map --study cluster-study --arms memory_critic --seeds 7 --no-summary
python -m fighting_fire_together.studies.meta_map --study cluster-study --seeds 7,8,9,10,11 --summarize
#   other studies: --study ippo-cluster-study | source-study | critic-ablation | intent-study | work-splitting
python -m fighting_fire_together.studies.reevaluation --run outputs/runs/200k/cluster-study/memory_critic_seed7
python -m fighting_fire_together.studies.reevaluation --summarize cluster-study ippo-cluster-study source-study critic-ablation intent-study
python -m fighting_fire_together.studies.separation --run outputs/runs/200k/cluster-study/memory_critic_seed7
python -m fighting_fire_together.studies.separation --summarize cluster-study ippo-cluster-study source-study critic-ablation intent-study
python -m fighting_fire_together.studies.videos
#   other summaries: --summarize 300k/work-splitting (the 300k study)

# Table + training curves, references on the same seeds, videos
python -m fighting_fire_together report outputs/runs/40k/mappo-run2
python -m fighting_fire_together evaluate --checkpoint outputs/runs/40k/mappo-run2/model.pt --policy random
python -m fighting_fire_together evaluate --checkpoint outputs/runs/40k/mappo-run2/model.pt --policy oracle
python -m fighting_fire_together evaluate --checkpoint outputs/runs/40k/mappo-run2/model.pt \
    --scenarios 1@0.03,2@0.05 --episodes 2 --video outputs/runs/40k/mappo-run2/videos
```
