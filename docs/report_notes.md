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

**Meta-map studies (4.10-4.15; Alliance cluster, size-21 map, 5 seeds, re-evaluated on 100 fresh episodes per scenario plus unseen spread rates).** Scouts report fire clusters from the team's shared memory instead of one visible tile, and MAPPO's critics read a privileged global state. (Clusters are outdated: an ablation found they add nothing over reporting remembered fire tiles, and they were removed; see 4.20, "Clusters removed".) This is the largest gain since the wait-step fix: three-fire containment 19% -> 50% at 200k steps (one-tile reports -> `memory_critic`), better on every seed in every scenario, including spread rates never trained on (4.10). Why it works: the extinguishers gain from *knowing* about fires the scouts saw earlier, carried in the messages; a reward pointing at remembered fires only helps where fires start on fixed tiles (4.12). The memory reports need centralized training: with IPPO they make learning unstable (4.11), and with a centralized critic no single privileged input carries the gain, because the reports already hold most of it (4.13). Intent messages ("I'm going to this fire, ETA N", hand-coded or learned) do not make extinguishers split (4.14); measured on the true fire, the team already attends as many fires as the oracle on two fires, and on three fires attended fires barely move while containment varies widely. What does help three fires is more training: 1.5x the budget adds +17 points (50% -> 67%), while shifting the same budget toward three fires does not (4.15). Open: the 200k results are undertrained; the gap to the oracle on three fires (67% vs 99%) remains.

**Communication study (4.21; final environment, 350k steps, 5 seeds; IPPO, MAPPO with the global critic, QMIX x no messages, hand-coded reports, learned symbols).** Hand-coded reports of remembered fire tiles help every algorithm (+13 to +39 points on multi-fire scenarios; MAPPO three fires 57% -> 91%). Learned symbols (16 per scout, sent with every move) help none: every difference from no messages is within ±9 points and not significant. A probe explains why: the symbols say mostly where the scout is (16-17% of that information) and little about where the fire is (4-5%), and swapping them between episodes changes the extinguishers' moves but not containment. Holding the last symbol with the sender's position lifted MAPPO by +11 to +14 points, but ablations showed that the position, not the symbols, carried the whole gain (two symbols scored the same; without the position nothing was left). The position is information the environment supplies, so it was dropped and the final learned arm stays plain 16 symbols. Figures: `studies/figures.py`.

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
- **Memory did not fix it (4.7),** so we diagnosed run 3 directly: 80 evaluation episodes, each extinguisher movement turn classified by what the agent knew (`studies/diagnostics.py`, removed after commit 50d7ad3; `studies/behaviour.py` now measures back-and-forth).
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

**Where the early outputs are.** The runs of 4.1-4.9 (budgets 10k, 40k and 100k) were trained on a laptop; their outputs (checkpoints, `training.json`, GIFs, logs, summaries) are archived under `outputs/archive/old-local-saves/` with the same sub-paths, e.g. `outputs/runs/40k/mappo-run1/` here is `outputs/archive/old-local-saves/runs/40k/mappo-run1/`. Their checkpoints load only on the code of their time (see its README).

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

Same settings as the memory study's feedforward arm (MAPPO, 100k-step curriculum `1@0.03,2@0.05,3@0.06,random@0.08`, 25k each, replay 0.3, random spawn, discovery-only spotting), seeds 7 and 8, same 20-episode evaluation suite. Script: `studies/jitter.py`. Outputs: `outputs/runs/100k/jitter-study/<arm>_seed<seed>/` (`training.json`, and at the time `extinguisher-diagnostics.txt` from `studies/diagnostics.py`, removed after commit 50d7ad3), logs in `outputs/logs/100k/jitter-study/`.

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

Extinguisher behaviour on movement turns without a fire in own view (per-run diagnostics of the module removed after commit 50d7ad3):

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

**Later results (kept as reported above, for this setting: size 17, 100k steps, one-tile reports).** On the meta-map (4.11, size 21, 200k), IPPO and MAPPO stay tied with one-tile reports, while MAPPO with a global-state critic is clearly ahead once reports come from shared memory. On the final environment at 300k (4.20) the same holds: IPPO and MAPPO tie on one-tile reports, and MAPPO with the global-state critic is far ahead (+20 to +43 points over IPPO with memory reports).

### 4.10 Meta-map: clusters from shared memory help; the global-state critic adds more

> **Outdated: clusters (no longer used).** The runs in 4.10-4.20 up to commit 199bd7d used cluster reports, cluster coverage targets and clusters in the critic's state. A later ablation found clusters add nothing over reporting single remembered fire tiles, so clustering was removed; the conclusions about memory reports and the global-state critic stand. Reason and evidence: 4.20, "Clusters removed". Checkpoints trained with clusters load only from commit 199bd7d.

Idea (team sketch): scouts report fire *clusters* (centre and size) instead of one tile, the clusters become the extinguishers' coverage targets, and a fire stays reported after the scout has moved on.

- `clustering.py` (variant `"clusters"`; outdated, replaced by `reports.py` with variant `"meta_map"`, see 4.20 "Clusters removed"): scouts broadcast up to 3 clusters `[has, x, y, size]`, largest first, of the fires they see now (`report_source="view"`) or of the team's shared memory of known fires (`"memory"`, the meta-map). Coverage targets are the clusters the extinguishers know about, weighted by size.
- `global_critic_state` with `mappo_global.py`: MAPPO whose critics read a privileged global state (true fire clusters, agent positions, building states, current reports, time) instead of the concatenated observations (task 6). Actors never see it.

Setup (`--study cluster-study`): map size 21 with a 150-step limit (with 100 steps even the oracle contains only 80% of three-fire episodes), 200k steps (50k per stage), the best 4.8 settings, seeds 7-11, one Slurm task per run on the Alliance cluster Nibi (about 1 h each).

**How results are reported from here on.** Each final model plays 100 fresh episodes per scenario (seeds 20000+, never used before) on the four training scenarios, on three spread rates no stage trained on, and on three fires at random tiles (`studies/reevaluation.py`). The training scenarios are not new environments: stages 1-3 use fixed ignition tiles and all stages the same buildings, so test episodes differ only in start tiles, spread randomness, and the random stage's ignition tile. Differences are paired (same seeds and episodes); a difference counts as real when its 95% CI over seeds excludes 0 and most seeds agree. How the agents behave is measured on 50 episodes per multi-fire scenario (`studies/behaviour.py`, 4.20). Full tables and per-seed counts: `outputs/runs/<budget>/reevaluation/` and `outputs/runs/<budget>/behaviour/`.

**Old-fire result.** Three fires (0.06) contained: `nearest` 19%, `view` 20%, `memory` 40%, `view_critic` 41%, `memory_critic` 50% (oracle 99%). Memory reports beat one-tile reports on every seed and scenario (+11 to +28 points); clusters of what is in view do not (`view` ≈ `nearest`), so remembering fires, not clustering, is the useful part. The global-state critic added +9 to +21 over `view` and +5 to +12 over `memory` (significant on two of seven). `memory_critic` beat `nearest` on every scenario and seed (+16 to +41), including unseen spread rates and three fires at random tiles (38% vs 12%). **Final check: 4.20** (holds, more strongly).

### 4.11 IPPO on the meta-map

IPPO (local critics only): `ippo_nearest`, `ippo_memory` (`--study ippo-cluster-study`). **Old-fire result:** with one-tile reports IPPO and MAPPO tied (as in 4.9); with memory reports IPPO became unstable: two seeds learned as well as MAPPO, two collapsed late, one never learned (three fires 16 ± 19%). **Final check: 4.20**: IPPO no longer collapses but gains little from memory reports; the large gain needs the centralized global critic.

**GIFs (archived, old fire).** The best IPPO seed vs the best MAPPO seed (`studies/videos.py`) on the unseen scenarios: `outputs/archive/videos-200k-old-fire/` (README: models, outcome counts, what the clips show, caveats; on the cluster only, as `outputs/` is not in git). When only one of them contained the fire, it was MAPPO about three times as often (14 vs 5, 7 vs 1, 19 vs 7 episodes). They predate the realistic fire, the house clearance, the removal of clusters and the 350k budget, so they illustrate 4.10-4.11 only.

### 4.12-4.14 Analyses whose code was removed

Reproducible from commit 50d7ad3 (`--study source-study | critic-ablation | intent-study`); not re-run on the final environment.

- **4.12 Messages vs targets** (`target_source`): the report source set both what scouts broadcast and what the coverage reward targets. Memory *messages* alone matched the full setup; memory *targets* alone helped only where fires start on fixed tiles (three fires at random tiles: 43% vs 31%, 5/0 seeds). The gain comes from extinguishers knowing where earlier-seen fires are.
- **4.13 Critic ablation** (`global_state_drop`): zeroing the true fire clusters (outdated: no longer in the state, 4.20 "Clusters removed") or the agent positions in the critic's state left results within noise of the full state; the broadcast reports in the state already locate the known fires.
- **4.14 Intent messages** ("I'm going to this fire, ETA N", `intent.py`, after a dispatch approach was dropped for its real-world weaknesses): hand-coded announcements changed nothing; learned ones were worse (−13 to −27 points, still improving at 200k with four times the actions). This study introduced the division-of-labour measure now in `studies/behaviour.py`: *attended* = share of fire clusters some extinguisher is working (outdated definition: since 4.20 "Clusters removed" a fire is a connected burning region). Old fire, three fires: `nearest` 27%, `memory_critic` 36%, oracle 48%.

### 4.15 Work splitting on three fires: more training helps, rebalancing the curriculum does not

A diagnostic showed the oracle (99% contained) doubles up on one fire *more* than the learners, so piling on is not the failure (a planned per-extinguisher suppression credit was dropped). Study (`--study work-splitting`, 300k steps; the control is retrained at 300k): `memory_critic` with the curriculum scaled (75k per stage) vs `rebalanced` (half the budget on three fires, including three fires at random tiles). **Old-fire result:** rebalancing did not help (−9 to 0 points); the extra budget did (+7 to +17 on multi-fire scenarios; three fires 50% → 67%; still rising at 300k). Attended fires barely moved (32-38%) while containment ranged from 28% to 67% across the memory-report setups. All later studies use 300k steps.

### 4.16 Scout search: scouts sat still and hugged walls

Setup for 4.16-4.17: houses become rectangles (2x2, 2x3, 1x2; a house is lost when any of its tiles burns), 300k steps, `memory_critic`, old fire. The control contains fewer three-fire episodes than 4.15's (52% vs 67%). Not a reporting bug: burning house tiles are remembered and reported at least as often as forest tiles. Not a harder map either: cross-evaluated, the 1x1-trained control contains 64% on rectangles. Training with rectangles made the policy worse; a likely cause (untested) is the house-loss penalty firing more often.

**Diagnostic.** Scouts chose STILL on 15% of their steps (one 200k seed: 66%) while stale ground and unknown fires remained, and stood at the map edge 32% of the time (random walk 18-20%). Only 17-51% of those STILL steps had a (masked) wall move as top choice, so the wall mask was not the cause. Their stale map was correct (exact match on 49k checks; now `tests/test_scouts.py`): the information was there, the incentive to use it was not.

Arms (`--study scout-search`): no STILL (`scouts_always_move`), exploration reward 0.1 or 0.3 (default 0.02), scout coverage shaping, and no STILL plus exploration 0.1 / 0.2 / 0.3. **Old-fire result:** no STILL alone moved the idling to pacing along the wall; the exploration reward made scouts search. With both (exploration 0.3, no STILL; `SCOUT_BASE`, the chosen fix) scouts never idled, spent random-walk levels of time at the wall (23%), and re-scanned close to a scripted greedy scout (67 stale cells vs 62). Team gains were modest (+7 points on two fires, 5/0 seeds; +12 on three, 4/1) and barely separated the variants. A "stale compass" input did not help and was removed before committing. **Final check: 4.18 and 4.20**: the fix still changes scout behaviour, but not team results.

### 4.17 House protection (old fire)

Each fire cluster (outdated: each reported fire tile since 4.20 "Clusters removed") gets a threat value, 1 / (1 + Chebyshev distance to the nearest house tile). Arms (`--study house-protection`): `threat_reports` (the threat is in the reports), and on the scout fix: `scouts`, `scouts_threat`, `scouts_penalty` / `scouts_threat_penalty` (house loss penalty 50 instead of 20). A threat-weighted coverage reward (`threat_targets`) did nothing and was removed (reproducible from 50d7ad3). **Old-fire result:** houses saved (of 3) on three fires: control 2.09, `threat_reports` 2.27 (+0.18 ± 0.16, the only significant gain, 5/0 seeds), `scouts_threat` 2.34, oracle 2.91, random 0.10. A larger loss penalty alone made two of five seeds collapse. **Final check: 4.18-4.19**: no house-aware option helps under realistic fire.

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
- Division of labour (`studies/behaviour.py`): attended fires on three fires stay at 22-31% for every arm (oracle 36-48%).

### 4.19 House clearance: houses placed away from where fires start (the final environment)

**Why houses were lost.** Under realistic fire (4.18 control), houses are lost mostly when a fire *starts* next to them: on three fires (0.06), 17% of houses with a fire starting within one tile are lost, 11% at 2-3 tiles; at random tiles, 32% within one tile against 5% at four or more (`studies/behaviour.py`). The oracle saves almost all of them (0-8% lost), so they are savable, but a fire starting beside a house gives the team about 20 steps. The fixed layout placed all three houses within three tiles of an ignition tile, one of them a single tile away. The houses were not too close to each other: the rectangles grow from the same spread-out anchor tiles as the old 1x1 houses.

**Fix.** Environment option `building_clearance` c: every house tile at least c tiles (Chebyshev) from where fires start (fixed ignition tiles; random-stage fires are drawn away from houses), and at least c tiles between houses. The default 1 reproduces every earlier layout exactly; c = 3 is used (at c = 4 houses would almost never burn, and protecting them would stop mattering). This is the final environment, `FINAL_ENV` in `studies/meta_map.py`: realistic fire, rectangular houses, clearance 3.

**Study** (`--study house-clearance`, 300k steps, seeds 7-11): `memory_critic` (control), `threat_reports`, `scouts_threat` (scout fix + threat reports).

| arm | contained, 3 fires 0.06 | 3 fires 0.08 (unseen) | 3 fires, random tiles | houses saved, 3 fires 0.06 | 3 fires 0.08 | random tiles |
|---|---|---|---|---|---|---|
| control without clearance (4.18) | 92% | 70% | 90% | 2.61 | 2.10 | 2.69 |
| **`memory_critic`** | **91 ± 4%** | **72 ± 8%** | **90 ± 3%** | **2.72 ± 0.04** | **2.24 ± 0.16** | **2.79 ± 0.02** |
| `threat_reports` | 88 ± 6% | 63 ± 13% | 86 ± 7% | 2.68 | 2.07 | 2.73 |
| `scouts_threat` | 86 ± 7% | 64 ± 12% | 89 ± 5% | 2.64 | 2.14 | 2.73 |
| random movement | 15% | 6% | 25% | 1.41 | 0.54 | 2.01 |
| oracle | 100% | 100% | 100% | 2.98 | 2.93 | 2.97 |

- **Clearance saves about 0.1 more houses** on every three-fire scenario with unchanged containment and very stable training (sd 0.02-0.16 houses). It raises the oracle about as much, so the remaining gap (0.18-0.69 houses, largest at unseen spread) is a skill gap.
- **The house-aware options still do not help.** No difference is significant; threat reports contain slightly less on three fires (−3 ± 3, lower on all 5 seeds).
- The scout fix still changes how scouts behave (idle 16% → 4%, at the wall 23% → 12%, stale cells 107 → 60, burning cells missed 35% → 29%) without improving the team's results.

### 4.20 The core comparison on the final environment

The 4.10-4.11 arms retrained on `FINAL_ENV` at 300k steps (`--study core-realistic`, seeds 7-11): `nearest`, `memory` (MAPPO, concatenated-observation critic), `memory_critic` (global-state critic; the runs are 4.19's control), `ippo_nearest`, `ippo_memory`. These 300k runs, and the 450k runs below, used cluster reports (outdated; see "Clusters removed" below); the runs at 350k use tile reports.

| arm | contained, 2 fires 0.05 | 3 fires 0.06 | 3 fires 0.08 (unseen) | random tile 0.10 (unseen) | 3 fires, random tiles | houses saved, 3 fires 0.06 | 3 fires 0.08 |
|---|---|---|---|---|---|---|---|
| random movement | 46% | 15% | 6% | 26% | 25% | 1.41 | 0.54 |
| `ippo_nearest` | 68 ± 10% | 42 ± 19% | 22 ± 8% | 52 ± 9% | 47 ± 12% | 2.03 | 1.26 |
| `nearest` | 64 ± 10% | 41 ± 14% | 20 ± 10% | 51 ± 7% | 54 ± 13% | 1.93 | 1.15 |
| `ippo_memory` | 76 ± 9% | 53 ± 14% | 29 ± 15% | 52 ± 16% | 59 ± 13% | 2.24 | 1.47 |
| `memory` | 84 ± 4% | 61 ± 5% | 34 ± 9% | 62 ± 6% | 69 ± 7% | 2.32 | 1.58 |
| **`memory_critic`** | **96 ± 2%** | **91 ± 4%** | **72 ± 8%** | **85 ± 5%** | **90 ± 3%** | **2.72** | **2.24** |
| oracle | 100% | 100% | 100% | 100% | 100% | 2.98 | 2.93 |

Paired differences in containment (points; 95% CI over seeds; seeds better/worse; * = CI excludes 0):

| comparison | 2 fires, 0.05 | 3 fires, 0.06 | 3 fires, 0.08 | random tile, 0.10 | 3 fires, random tiles |
|---|---|---|---|---|---|
| `memory_critic` − `nearest` | +32 ± 14* (5/0) | +50 ± 20* (5/0) | +52 ± 17* (5/0) | +34 ± 10* (5/0) | +36 ± 15* (5/0) |
| `memory` − `nearest` | +20 ± 18* (5/0) | +19 ± 22 (5/0) | +14 ± 17 (4/1) | +12 ± 9* (5/0) | +15 ± 26 (3/2) |
| `memory_critic` − `memory` | +12 ± 7* (5/0) | +31 ± 2* (5/0) | +38 ± 19* (5/0) | +22 ± 5* (5/0) | +21 ± 12* (5/0) |
| `nearest` − `ippo_nearest` | −4 ± 12 (1/3) | −1 ± 21 (2/3) | −2 ± 13 (3/2) | −1 ± 14 (2/3) | +7 ± 8 (4/1) |
| `ippo_memory` − `ippo_nearest` | +8 ± 7* (5/0) | +10 ± 12 (5/0) | +8 ± 11 (4/0) | +0 ± 20 (3/2) | +12 ± 8* (5/0) |
| `memory_critic` − `ippo_memory` | +20 ± 11* (5/0) | +39 ± 18* (5/0) | +43 ± 21* (5/0) | +33 ± 22* (5/0) | +31 ± 15* (5/0) |

How the team behaves (`studies/behaviour.py`; three fires, 0.06; mean of 5 seeds):

| arm | scouts idle | scouts at the wall | stale cells | burning cells not in memory | fires attended | extinguisher back-and-forth | houses lost, fire started 2-3 tiles away |
|---|---|---|---|---|---|---|---|
| random movement | 21% | 17% | 128 | 47% | 12% | 16% | 64% |
| `ippo_nearest` | 36% | 66% | 170 | 61% | 16% | 27% | 38% |
| `nearest` | 52% | 42% | 157 | 51% | 16% | 33% | 43% |
| `ippo_memory` | 45% | 59% | 161 | 54% | 20% | 37% | 28% |
| `memory` | 39% | 58% | 161 | 55% | 23% | 26% | 32% |
| **`memory_critic`** | **16%** | **23%** | **107** | **35%** | **32%** | **15%** | **14%** |
| `memory_critic` + scout fix (4.19 `scouts_threat`) | 4% | 12% | 60 | 29% | 30% | 19% | 16% |
| greedy scout (oracle extinguishers) | 42% | 3% | 79 | 20% | 42% | 1% | 2% |
| oracle (scouts stay put) | 100% | 23% | 163 | 40% | 45% | 1% | 1% |

- **The main claim holds, and more strongly than on the old fire.** `memory_critic` beats one-tile reports on every scenario and every seed: +5 to +52 points of containment, +0.3 to +1.1 houses on the multi-fire scenarios. On three fires it contains 91% (one-tile reports 41%, old fire 50% vs 19%).
- **The global-state critic is now the larger part of the gain**: +12 to +38 points over memory reports with the concatenated-observation critic, significant on seven of eight scenarios (all but one fire, where both are near 100%; old fire: +5 to +12, significant on two of seven). Memory reports alone add +3 to +20 over one-tile reports (+14 to +20 on multi-fire scenarios; significant on four of eight).
- **IPPO vs MAPPO**: with one-tile reports they tie, as in 4.9 and 4.11. Unlike on the old fire, IPPO with memory reports no longer collapses; it gains 0 to +12 over IPPO with one-tile reports (significant on two of eight) and stays well below `memory_critic` (+20 to +43, every seed). The large gain needs centralized training on a real global state.
- **Behaviour explains the ranking.** Only with the global critic do scouts keep moving and away from walls (16% idle, 23% at the wall; other arms 36-52% and 42-66%), keep the map fresh (107 stale cells vs 157-170), and miss less fire (35% vs 51-61%); its extinguishers work twice as many fires at once as with one-tile reports (attended 32% vs 16%; oracle 45%) and no longer jitter (back-and-forth 15%, random level; other arms 26-37%). On the old fire attendance barely moved between setups (4.15); here it tracks containment. The stuck-at-walls problem of 4.16 is therefore largely solved by the critic, not by the scout fix, which further improves the scouts' search without improving the team.
- **Remaining gaps:** unseen spread (three fires at 0.08: 72% vs the oracle's 100%) and division of labour (attended 32% vs 45%). The meta-map's remembered fires are not forgotten when they go stale: 5-9% of reports point at fire that has already burnt out, a measured limitation that was not changed (it would require retraining every final-environment run).

**Clusters removed (ablation, then a check at 350k).** Up to commit 199bd7d the meta-map grouped known fire into clusters: scouts reported up to 3 clusters `[has, x, y, size]`, largest first; the clusters, weighted by size, were the coverage targets; and the true fire clusters were part of the critic's global state. Clustering added code and a design choice (the cluster radius) that had never been tested on its own, so it was ablated. `memory_tiles` (`--study core-realistic`, 300k, seeds 7-11) is `memory_critic` with the 3 remembered fire tiles nearest a scout as reports (ties broken by position) and every known fire tile as a coverage target; the critic was unchanged.

- **Clusters added nothing.** `memory_critic` − `memory_tiles`: −2 to +5 points, none significant, seeds split on every multi-fire scenario (three fires +2 ± 14, 3/2; three fires at unseen spread +5 ± 26, 2/3; houses saved 2.72 vs 2.70). Tile reports alone keep the whole gain over one-tile reports: `memory_tiles` − `nearest` +5 to +48 points, significant on all eight scenarios, 5/0 seeds. Behaviour (three fires, 0.06): with tile reports, scouts idle more (31% vs 16%) and the map is slightly staler (113 vs 107 stale cells), but the extinguishers attend as many fires (34% vs 32%).
- **Compute was not the reason.** Clustering cost about 0.1-0.3 ms of a 6 ms environment step (1-2 minutes of an hour-long run). It was removed because a part of the method with no measured effect should not be in it; tile reports are also closer to the one-tile reports the IPPO and `nearest` baselines use.
- **What changed** (`clustering.py` → `reports.py`, variant `"meta_map"`): reports are `[has, x, y]` of the remembered fire tiles nearest a scout; coverage targets are all known fire tiles; the critic's global state holds positions, building states, the reports, the share of trees burning and the time, with no clusters. The behaviour measures now define a fire as a connected (8-neighbour) burning region instead of a cluster, so attended / doubled-up numbers measured before the removal (4.14-4.15 and the 300k and 450k tables in this section) use the old definition and are not directly comparable with later ones. `make_env(variant="clusters")` raises an error that points to commit 199bd7d, where the cluster checkpoints still load.
- **Check after the removal** (`--study no-clusters`: `memory_critic` on the new code, 350k steps, the same seeds and test episodes as the clustered runs):

| run | contained, 2 fires 0.05 | 3 fires 0.06 | 3 fires 0.08 (unseen) | random tile 0.10 (unseen) | 3 fires, random tiles | houses saved, 3 fires 0.06 |
|---|---|---|---|---|---|---|
| `memory_critic`, clusters, 300k | 96 ± 2% | 91 ± 4% | 72 ± 8% | 85 ± 5% | 90 ± 3% | 2.72 |
| `memory_tiles`, 300k | 98 ± 2% | 89 ± 8% | 67 ± 14% | 86 ± 5% | 91 ± 8% | 2.70 |
| `memory_critic`, clusters, 450k | 97 ± 1% | 86 ± 6% | 65 ± 15% | 83 ± 8% | 88 ± 4% | 2.65 |
| **`memory_critic`, tiles (no clusters), 350k** | **98 ± 2%** | **91 ± 5%** | **65 ± 8%** | **84 ± 8%** | **89 ± 4%** | **2.73** |

  Against the clustered 300k runs every difference is within noise (three fires −1, three fires at unseen spread −7 with a 95% CI of −21 to +8, seeds split); against the clustered 450k runs the tile version is better on three fires (+4 ± 3, 5/0) and tied elsewhere. Removing clustering cost nothing measurable, and later runs (from `qmix-scouts` on) use tile reports. Training took about 1 h per 350k run.

**QMIX on the final environment.** QMIX (`qmix.py`, from the team's `qmix-integration` branch) learns one Q-network per agent and mixes their values monotonically into a team value; here its mixer is conditioned on the same global state as `memory_critic`'s critic, the agents get memory reports, and it learns from the shared task reward only (`--study core-realistic`, 300k steps, seeds 7-11). The first implementation (`qmix_clear`) used feed-forward agent networks and started a new replay buffer at every curriculum scenario change, which with curriculum replay skipped about half of all updates (37k of a possible 75k per run). Two changes helped, and are now the defaults: keeping the buffer (`keep_buffer`; `qmix_ff`) and recurrent (GRU) agent networks trained on whole episodes, as in the original QMIX (`recurrent`; `qmix`, 4 episodes per update, about 1.3 h per run).

| arm | contained, 2 fires 0.05 | 3 fires 0.06 | 3 fires 0.08 (unseen) | random tile 0.10 (unseen) | 3 fires, random tiles | houses saved, 3 fires 0.06 |
|---|---|---|---|---|---|---|
| `qmix_clear` (first implementation) | 73 ± 5% | 48 ± 5% | 26 ± 7% | 51 ± 6% | 54 ± 6% | 2.29 |
| `qmix_ff` (buffer kept) | 78 ± 5% | 61 ± 6% | 37 ± 7% | 62 ± 3% | 62 ± 7% | 2.46 |
| **`qmix`** (buffer kept, recurrent) | **86 ± 10%** | **71 ± 10%** | **49 ± 11%** | **70 ± 8%** | **72 ± 3%** | **2.59** |
| `ippo_memory` | 76 ± 9% | 53 ± 14% | 29 ± 15% | 52 ± 16% | 59 ± 13% | 2.24 |
| `memory` (MAPPO, concatenated-observation critic) | 84 ± 4% | 61 ± 5% | 34 ± 9% | 62 ± 6% | 69 ± 7% | 2.32 |
| `memory_critic` | 96 ± 2% | 91 ± 4% | 72 ± 8% | 85 ± 5% | 90 ± 3% | 2.72 |

- **Keeping the buffer helps**: `qmix_ff` − `qmix_clear` +13 ± 12 points on three fires (5/0 seeds), +5 to +13 elsewhere.
- **Recurrent networks help further**: `qmix` − `qmix_ff` +8 to +12 points (4 of 5 seeds on every scenario; significant on three fires at random tiles, +10 ± 9, 5/0). Training-time evaluations were still rising at 300k (three fires 73% → 78% over the last stage), with only 5k updates (one per episode).
- **QMIX is then the best setup without MAPPO's global-state critic**: +10 to +19 points over IPPO with memory reports and +1 to +15 over MAPPO with memory reports (4 of 5 seeds on three fires; not significant), and it saves significantly more houses than both on the three-fire scenarios (+0.35 to +0.61 over IPPO). It stays below `memory_critic` on every seed (+10 to +23 points, significant on four of five scenarios), though the difference in houses saved is not significant (2.59 vs 2.72 on three fires).
- **Behaviour** (three fires, 0.06): recurrence does not make the scouts search better (stale cells 171, burning cells not in memory 59%; `qmix_ff` 161, 54%; `memory_critic` 107, 35%); its extinguishers attend slightly more fires (21% vs 18%; `memory_critic` 32%). The gain plausibly comes from the extinguishers acting on what they saw earlier in the episode, under partial observability.
- **What did not help** (5 seeds each; code patches, results and READMEs archived in `outputs/archive/qmix-variants*/`):
  - on `qmix_clear`: a 20k replay buffer (−17 points on three fires), exploration decaying over 150k steps instead of 10k (−39), target sync every 200 updates instead of 50 (−12);
  - shaping in the team reward: all terms (−13), only the extinguishers' coverage term (−14), or all terms at 0.1x on `qmix_ff` (−16, 0/5 seeds);
  - on `qmix_ff`: n-step returns (n = 5: −29, n = 10: −43, 0/5 seeds), plausibly because returns over several exploratory steps from replay are biased toward old behaviour; double-Q targets (+2, no effect).

**Longer training (450k; `--study qmix-longer`, cluster reports).** Since recurrent QMIX was still improving at 300k, `qmix` and `memory_critic` were retrained at 450k (112.5k steps per stage, seeds 7-11; about 1.9 h per QMIX run and 1.4 h per MAPPO run).

| arm | contained, 2 fires 0.05 | 3 fires 0.06 | 3 fires 0.08 (unseen) | random tile 0.10 (unseen) | 3 fires, random tiles | houses saved, 3 fires 0.06 |
|---|---|---|---|---|---|---|
| `qmix`, 300k | 86 ± 10% | 71 ± 10% | 49 ± 11% | 70 ± 8% | 72 ± 3% | 2.59 |
| `qmix`, 450k | 86 ± 9% | 74 ± 9% | 61 ± 7% | 76 ± 2% | 78 ± 8% | 2.51 |
| `memory_critic`, 300k | 96 ± 2% | 91 ± 4% | 72 ± 8% | 85 ± 5% | 90 ± 3% | 2.72 |
| `memory_critic`, 450k | 97 ± 1% | 86 ± 6% | 65 ± 15% | 83 ± 8% | 88 ± 4% | 2.65 |

- **The extra budget helps QMIX a little and MAPPO not at all.** QMIX gains on the unseen and random-tile scenarios (+6 to +12) but little on the trained three-fire scenario (71% → 74%); `memory_critic` at 450k is no better than at 300k (three fires 86% vs 91%), so MAPPO is saturated by 300k on this task.
- **The ranking is unchanged.** `memory_critic` − `qmix` at 450k: +4 to +13 points, ahead on 3-5 of 5 seeds everywhere, significant on one fire (+4 ± 2, 5/0) and one fire at a random tile (+8 ± 6, 5/0); three fires +13 ± 19 (4/1, not significant).
- **Behaviour** (three fires, 0.06): QMIX's scouts search much worse (idle 37% vs 23%, at a wall 44% vs 18%, 164 vs 101 stale cells, 59% vs 38% of burning cells missing from memory) and its extinguishers attend fewer fires (22% vs 29%, cluster definition). Longer training does not fix QMIX's scouts; this motivated the scout fixes below.

**Helping QMIX's scouts (did not work).** QMIX's scouts search worse than `memory_critic`'s (above: 171 vs 107 stale cells). The cause is not the mixer ignoring them: QMIX learns from the task reward only, so its scouts never receive the search rewards PPO's scouts get (exploring stale cells, spotting fire), and the earlier shaping attempts put the extinguishers' coverage term into the same team reward, where it swamped the scout terms. Two targeted fixes were tried (`--study qmix-scouts`, 350k steps, seeds 7-11, on the current code where the meta-map reports fire tiles rather than clusters): `qmix_scout_reward` adds only the scouts' search terms (exploration 0.02 per stale cell seen, 0.5 per fire spotted) to the team reward, and `qmix_scouts_move` removes STILL from the scouts' actions (the PPO scout fix of 4.16). The control `qmix` is the plain recurrent QMIX at the same budget.

| arm | contained, 2 fires 0.05 | 3 fires 0.06 | 3 fires 0.08 (unseen) | 3 fires, random tiles | houses saved, 3 fires 0.06 | scouts idle | scouts at a wall | stale cells | burning cells not in memory | fires attended |
|---|---|---|---|---|---|---|---|---|---|---|
| **`qmix`** (control) | **93 ± 5%** | **83 ± 4%** | **62 ± 10%** | **79 ± 6%** | **2.67** | 29% | 21% | 143 | 53% | 35% |
| `qmix_scout_reward` | 90 ± 5% | 70 ± 9% | 42 ± 9% | 70 ± 9% | 2.51 | 35% | 9% | 131 | 47% | 33% |
| `qmix_scouts_move` | 87 ± 8% | 70 ± 13% | 54 ± 15% | 75 ± 12% | 2.53 | 7% | 38% | 150 | 51% | 31% |
| `memory_critic` (same code and budget, `--study no-clusters`) | 98 ± 2% | 91 ± 5% | 65 ± 8% | 89 ± 4% | 2.73 | 25% | 27% | 110 | 39% | 47% |

Behaviour columns: three fires, 0.06.

- **Both fixes make the team worse.** `qmix_scout_reward` − `qmix`: −13 ± 14 points on three fires (0/4 seeds better, one tie), −20 ± 17 on three fires at unseen spread (0/5, significant), −3 to −17 elsewhere. `qmix_scouts_move` − `qmix`: −13 ± 16 on three fires (0/5), −4 to −9 elsewhere (not significant). Both lose about 0.15 houses per three-fire episode.
- **The scout reward changes the scouts, but too little to help and at the extinguishers' expense.** Its scouts leave the walls (9% vs 21%) and keep the map somewhat fresher (131 vs 143 stale cells, 47% vs 53% of burning cells missing), still far from `memory_critic` (110, 39%). Meanwhile the team contains less. QMIX has a single team reward, so the scouts' search terms enter every agent's value target, extinguishers included. That plausibly adds noise to the extinguishers' learning signal and outweighs the slightly better map. MAPPO avoids this because scouts and extinguishers have separate critics and rewards.
- **Forcing scouts to move does not make them search.** Idling drops from 29% to 7%, but the scouts spend more time at walls (38%) and the map is no fresher (150 stale cells). Without a search incentive, moving is not searching: the same finding as 4.16, where removing STILL helped only together with an exploration reward.
- **Plain QMIX stays the QMIX configuration.** At 350k it is closer to `memory_critic` than at 300k (three fires 83% vs 91%; `memory_critic` − `qmix` +8 ± 11, 4/1 seeds, not significant), but behind on every scenario and significantly so on three fires at random tiles (+10 ± 10, 5/0). Its scouts' weaker search remains a limitation of learning from one team reward. Runs in `outputs/runs/350k/qmix-scouts/`; both arms stay in the study registry.

A caution about the training-time evaluations (20 episodes): at 262.5k steps one `qmix_scout_reward` seed contained 20% of three-fire episodes and looked collapsed, yet at 350k it was that arm's best seed (81% over 100 episodes). Conclusions rest on the 100-episode re-evaluation only.

### 4.21 Communication: no messages, hand-coded reports, learned symbols (the final comparison)

**Design** (`--study communication`, 350k steps, seeds 7-11, the same evaluation seeds as every study). Three algorithms, each with three message modes, on `FINAL_SETUP`:

- **Algorithms:** IPPO (local critics), MAPPO with the global-state critic (`mappo_global`), and recurrent QMIX (mixer on the same global state).
- **Message modes:**
  - **No messages** (`none`): no message actions, and each scout observes a private memory of what it saw itself.
  - **Hand-coded** (`hand`): the 3 remembered fire tiles nearest a scout, from the team's shared memory. This is the setup of 4.20.
  - **Learned** (`learned`): each step, each scout picks one of 16 symbols together with its move (one action, `move * 16 + symbol`). The extinguishers receive one one-hot row per scout on the next step. The symbols have no built-in meaning.
- **Only what the agents observe differs.** Shaping targets, the scouts' search rewards, the critic's or mixer's global state and the behaviour measures all come from the team's shared memory in every mode (`reports.py`).
- **Reused runs** (same configuration and code paths): `mappo_hand` is `no-clusters/memory_critic`, `qmix_hand` is `qmix-scouts/qmix`, and `mappo_learned` is `message-vocab/learned_16`.
- **Vocabulary** (`--study message-vocab`, MAPPO): 16 symbols against Adam's 5. `learned_16` − `learned_5` ranges from −6 to +8 points, none significant (three fires 54% vs 46%). 16 was kept because it leaves room to name a map region.

| arm | contained, 2 fires 0.05 | 3 fires 0.06 | 3 fires 0.08 (unseen) | random tile 0.10 (unseen) | 3 fires, random tiles | houses saved, 3 fires 0.06 |
|---|---|---|---|---|---|---|
| random movement | 46% | 15% | 6% | 26% | 25% | 1.41 |
| IPPO, none | 44 ± 6% | 18 ± 3% | 5 ± 2% | 30 ± 2% | 23 ± 4% | 1.54 |
| IPPO, hand-coded | 73 ± 14% | 53 ± 22% | 28 ± 14% | 56 ± 15% | 60 ± 19% | 2.19 |
| IPPO, learned | 46 ± 11% | 19 ± 8% | 7 ± 3% | 29 ± 3% | 21 ± 5% | 1.50 |
| MAPPO, none | 77 ± 8% | 57 ± 8% | 27 ± 8% | 59 ± 6% | 58 ± 3% | 2.28 |
| **MAPPO, hand-coded** | **98 ± 2%** | **91 ± 5%** | **65 ± 8%** | **84 ± 8%** | **89 ± 4%** | **2.73** |
| MAPPO, learned | 77 ± 4% | 54 ± 7% | 25 ± 8% | 50 ± 2% | 56 ± 6% | 2.30 |
| QMIX, none | 80 ± 8% | 62 ± 12% | 38 ± 14% | 61 ± 8% | 61 ± 12% | 2.50 |
| QMIX, hand-coded | 93 ± 5% | 83 ± 4% | 62 ± 10% | 78 ± 6% | 79 ± 6% | 2.67 |
| QMIX, learned | 81 ± 9% | 70 ± 6% | 45 ± 9% | 63 ± 4% | 66 ± 8% | 2.58 |
| oracle | 100% | 100% | 100% | 100% | 100% | 2.98 |

Paired differences in containment (points; 95% CI over seeds; seeds better/worse; * = CI excludes 0):

| comparison | 2 fires, 0.05 | 3 fires, 0.06 | 3 fires, 0.08 | random tile, 0.10 | 3 fires, random tiles |
|---|---|---|---|---|---|
| IPPO: hand-coded − none | +29 ± 20* (5/0) | +35 ± 28* (5/0) | +23 ± 21* (5/0) | +27 ± 22* (5/0) | +37 ± 26* (5/0) |
| IPPO: learned − none | +2 ± 19 (1/4) | +0 ± 13 (2/3) | +2 ± 3 (4/1) | −0 ± 4 (3/2) | −1 ± 8 (2/3) |
| MAPPO: hand-coded − none | +21 ± 13* (5/0) | +34 ± 15* (5/0) | +39 ± 18* (5/0) | +25 ± 18* (5/0) | +32 ± 9* (5/0) |
| MAPPO: learned − none | −0 ± 12 (3/2) | −3 ± 8 (1/4) | −1 ± 13 (2/2) | −9 ± 10 (1/4) | −2 ± 8 (1/2) |
| QMIX: hand-coded − none | +13 ± 15 (4/1) | +21 ± 17* (5/0) | +24 ± 18* (5/0) | +17 ± 6* (5/0) | +19 ± 16* (5/0) |
| QMIX: learned − none | +1 ± 17 (2/3) | +8 ± 12 (4/1) | +7 ± 17 (3/2) | +2 ± 14 (2/3) | +5 ± 12 (2/1) |

How the team behaves (`studies/behaviour.py`; three fires, 0.06; mean of 5 seeds):

| arm | scouts idle | scouts at the wall | stale cells | burning cells not in memory | fires attended | extinguisher back-and-forth | houses lost, fire started 2-3 tiles away |
|---|---|---|---|---|---|---|---|
| IPPO, none / hand-coded / learned | 51 / 56 / 55% | 52 / 41 / 67% | 193 / 161 / 182 | 62 / 55 / 60% | 19 / 28 / 20% | 34 / 35 / 37% | 57 / 32 / 56% |
| MAPPO, none / hand-coded / learned | 33 / 25 / 40% | 32 / 27 / 37% | 148 / 110 / 137 | 48 / 39 / 44% | 28 / 47 / 26% | 30 / 11 / 29% | 29 / 10 / 28% |
| QMIX, none / hand-coded / learned | 40 / 29 / 48% | 68 / 21 / 49% | 178 / 143 / 161 | 60 / 53 / 58% | 30 / 35 / 30% | 22 / 18 / 23% | 19 / 14 / 19% |

- **Hand-coded messages help every algorithm.**
  - The gain is +13 to +39 points on the multi-fire scenarios, with 4 or 5 of 5 seeds better everywhere.
  - It is significant on all 8 scenarios for IPPO, on 7 of 8 for MAPPO (all but one fire, where both are near 100%), and on 6 of 8 for QMIX.
  - On three fires (0.06) they save +0.18 (QMIX) to +0.65 (IPPO) more houses per episode.
  - The largest absolute gain is MAPPO's: 57% → 91% on three fires.
- **Learned messages help none of them.**
  - Every difference from no messages lies within ±9 points, and none is significant.
  - QMIX is numerically ahead (−0 to +8, 4 of 5 seeds on three fires); MAPPO is numerically behind (−0 to −9).
  - With MAPPO, hand-coded beats learned by +21 to +40 points on 7 of 8 scenarios, all significant (one fire: +3).
- **The algorithm ranking depends on the channel.**
  - Without messages, MAPPO and QMIX tie (−15 to +2, not significant), and both are far ahead of IPPO (+22 to +43 points on every scenario beyond one fire).
  - With hand-coded reports, MAPPO leads QMIX (+2 to +10, significant only on three fires at random tiles).
  - With learned symbols, QMIX leads MAPPO (+10 to +20, significant on 6 of 8 scenarios). This comes from QMIX gaining a little and MAPPO losing a little, neither significant on its own.
- **Behaviour.**
  - Hand-coded reports are what let MAPPO's extinguishers split and settle: fires attended 47% vs 28% without messages, back-and-forth 11% vs 30%, and houses lost to nearby fires 10% vs 29%.
  - Learned symbols leave the extinguishers as they are without messages (26%, 29%, 28%).
  - With learned symbols the scouts idle more than with no messages (MAPPO 40% vs 33%, QMIX 48% vs 40%) and IPPO's scouts spend more time at walls (67% vs 52%). A plausible cause, not measured, is the scout's action space growing 16-fold (5 moves × 16 symbols).
- **Training curves** (figure 1 below; training-time evaluation, 20 episodes per stage):
  - Hand-coded reports lead from the first stage for every algorithm.
  - Learned symbols track no messages throughout, so they are not a slower route to the same result within this budget.

**Training cost** (wall-clock minutes per run from `training.json`; 350k environment steps on one CPU core, including the training-time evaluations; mean ± sd over 5 seeds; figure 8):

| algorithm | no messages | hand-coded | learned | mean |
|---|---|---|---|---|
| IPPO | 76 ± 6 | 73 ± 9 | 67 ± 5 | 72 |
| MAPPO (global critic) | 67 ± 1 | 61 ± 0.4 | 69 ± 4 | 66 |
| QMIX (recurrent) | 95 ± 7 | 90 ± 3 | 81 ± 5 | 89 |

- **Every arm got the same experience**, so these differences are the algorithms' own compute.
- **QMIX costs about 1.3 times as much as the PPO methods.** It trains recurrent networks on whole episodes, with about 6,000 updates per run against PPO's 1,368 batched updates.
- **The best method is also the cheapest.** MAPPO's critic on the global state adds little compute.
- **Simulating the environment dominates** (about 6 ms per step, so 35-40 minutes of every run), which keeps the gaps modest.
- **Messages have no consistent effect on cost.**
- **Caveat:** runs landed on different nodes of a shared cluster, so differences under about 10% are within node-to-node variation.
- The number of training episodes differs by arm (about 4,500 to 8,200) only because an episode ends once its fire is contained.

**Why the learned symbols do not help (MAPPO; `studies/message_probe.py`, 100 episodes on three fires at fixed and at random tiles).**

- **Speaker:** a scout's symbol carries 4-5% of the information about the region of the nearest known fire (4 × 4 regions; mutual information over the feature's entropy; chance 0.2%), against 16-17% about the scout's own region. So the symbols mostly say where the scout is, not where the fire is.
- **Listener:** giving the extinguishers the inboxes of another episode of the same scenario changes 30% of their greedy moves, yet containment stays the same (54% → 54%, 56% → 55%). The same test costs hand-coded reports 24-26 points (91% → 67%, 89% → 63%).
- **Conclusion:** the extinguishers react to the symbols, but the symbols carry no fire location worth following.

**Trying to make learned messages carry location** (`--study message-held`, `--study message-held-variants`; MAPPO, 350k, seeds 7-11; all variants trained together):

- **Held messages** (`held_messages`):
  - Symbol 0 is silence.
  - Each extinguisher keeps every scout's last non-silent symbol, with its age and the offset to where the scout was when it sent it.
  - The aim was to let a symbol mean "fire near me" and outlast one step (the actors have no memory).
- **Variants**, each one change from held messages:
  - no sender position (`sender_positions=False`);
  - two symbols (speak or stay silent);
  - pointing: 10 symbols, and symbol k points at block k of the scout's 3 × 3-block view, with the message carrying that tile (after Mordatch & Abbeel, 2018, where agents point when they have no language).

| MAPPO arm | contained, 3 fires 0.06 | 3 fires 0.08 (unseen) | random tile 0.10 (unseen) | 3 fires, random tiles | symbol: nearest-fire region | symbol: own region | shuffled inboxes, containment change |
|---|---|---|---|---|---|---|---|
| no messages | 57 ± 8% | 27 ± 8% | 59 ± 6% | 58 ± 3% | - | - | - |
| **learned, 16 symbols (final)** | **54 ± 7%** | **25 ± 8%** | **50 ± 2%** | **56 ± 6%** | 4-5% | 16-17% | −1 to 0 |
| held, no sender position | 46 ± 13% | 25 ± 9% | 50 ± 5% | 51 ± 8% | 4-6% | 20-21% | +1 |
| held + sender position | 68 ± 4% | 37 ± 5% | 62 ± 8% | 69 ± 5% | 3-4% | 19-20% | −3 to −5 |
| held + position, 2 symbols | 62 ± 5% | 35 ± 8% | 61 ± 6% | 66 ± 4% | 1% | 3-4% | +2 to +4 |
| held + pointing | 64 ± 8% | 40 ± 10% | 62 ± 5% | 67 ± 6% | 3-4% | 16% | 0 to +1 |
| hand-coded | 91 ± 5% | 65 ± 8% | 84 ± 8% | 89 ± 4% | - | - | −24 to −26 |

- **Held messages with the sender position helped**: +11 to +14 points over plain learned symbols, significant on four scenarios (5/0 seeds), and +11 over no messages on three fires.
- **The whole gain is the sender position, not the symbols.**
  - **Without the position**, held messages fall back to plain learned symbols: −7 to +2 points against them, none significant. Against the held control they lose up to 21 points, significant on three of eight scenarios, including three fires (−21 ± 18, 0/5) and three fires at random tiles (−18 ± 16, 0/5).
  - **With two symbols** (one signal plus silence), the score equals 16 symbols on every scenario (−5 to +5, none significant).
  - **Pointing** adds nothing (−3 to +3), and hand-coded reports still beat it by +13 to +27 points (significant on 7 of 8 scenarios).
  - **No variant's symbols say where the fire is** (1-6% of the nearest-fire information).
- **The sender position was dropped; the final learned arm is plain 16 symbols.**
  - **Why:** in no other mode do the actors observe where the scouts are (position sharing covers only extinguishers). Attaching the scout's position to every message therefore hands the learned arm information that the environment supplies and the scouts did not learn to send. Its gain would measure that channel, not learned communication.
  - **The pattern matches known pitfalls.** Reward can rise while the learned messages stay ungrounded (Kottur et al., 2017), and better reward with a learned channel does not show that the messages carry meaning (Lowe et al., 2019). Hence the probe.
  - **Code:** the held-message options stay in the code as study arms (`held_messages`, `sender_positions`, `pointing`), off by default.
- **Caveat on the shuffle test:** donor inboxes come from the same scenario, where scouts follow similar routes, so swapped sender positions stay close to the real ones. The test may therefore understate how much the extinguishers rely on positions.
- **Not tried:** training objectives that reward informative messages and listeners that respond to them (positive signalling and listening; Eccles et al., 2019). They change the training loss, so every arm would have to be retrained for a fair comparison. Left as future work.

**Verification.** All 45 runs of `communication` were checked against the study registry at the current commit (algorithm, seed, steps, curriculum, environment and QMIX configuration; checkpoints load). An exact-match check then retrained short runs with the code each arm trained on (4336971) and with the current code. The no-message and learned modes match bit for bit (every tensor of the checkpoints, the training updates and the evaluations; IPPO, MAPPO and QMIX, `nibi/jobs/exact_match/check_modes.sbatch`); the hand-coded mode was checked the same way earlier. No run needed retraining.

**Figures** (`python -m fighting_fire_together.studies.figures`, written to `outputs/figures/communication/`; no training or evaluation, about 15 s):

1. `1_learning_curves.png`: containment at the end of each curriculum stage, per algorithm and message mode.
2. `2_containment.png`: the 100-episode re-evaluation on five scenarios, with seed dots and the random-movement level.
3. `3_message_effect.png`: hand-coded and learned minus no messages, with 95% CIs, on the three-fire scenarios.
4. `4_houses.png`: houses saved on the three-fire scenarios.
5. `5_behaviour.png`: scouts idle, stale cells, fires attended, and extinguisher back-and-forth.
6. `6_held_ablation.png`: the learned-message variants on MAPPO, between no messages and hand-coded.
7. `7_message_probe.png`: the listener (shuffle) and speaker (information) tests.
8. `8_training_time.png`: wall-clock training time per run, per algorithm and message mode.

**Report figures that need a model to play** (`python -m fighting_fire_together.studies.report_figures`, written to `outputs/figures/report/`; about 3 minutes on one core):

- `environment.png`: one step of the final environment (best hand-coded MAPPO seed, three fires, test episode 20013, step 12), with the scout, extinguisher, report, fire and house labelled.
- `episode_hand_vs_learned.png`: test episode 20004 (three fires, spread 0.06) played by the best hand-coded MAPPO seed (11) and the best learned one (8), at steps 0, 36, 72 and 108. The hand-coded team has every fire out at step 108; the learned team has 26 tiles burning then and does not contain the fire within 150 steps.

Report tables, captions and suggested edits built on these results: `docs/report_additions.md`, `docs/report_revisions.md`.

**Best and worst seeds** (`studies/seed_ranking.py`, `outputs/runs/350k/communication/seed_ranking.md`; score = containment averaged over all eight re-evaluation scenarios). The gap between an arm's best and worst seed is 4-30 points. It is largest for IPPO with hand-coded reports (seed 8: 73%, seed 7: 43%) and QMIX without messages (76% vs 52%), and small for MAPPO (6-13 points). The best seeds of the hand-coded arms (IPPO 8, MAPPO 11, QMIX 8) are the models in the side-by-side GIFs (`studies/side_by_side.py`, `outputs/videos/side-by-side-hand/`): for every re-evaluation scenario, the three play the same episodes, grouped by which algorithms contained the fire. With learned symbols the best seeds are IPPO 7, MAPPO 8 and QMIX 11; their side-by-side GIFs exist for three fires only (`outputs/videos/side-by-side-learned/3@0.06/`). In the one episode no team contained (20004), MAPPO's scouts sent the same two symbols (2 and 14) on every step from 41 to 67 while the fire burned (`outputs/videos/presentation-clips/`, the video's gag 9).

## 5. Open work

Done since the first version of this list: the meta-map and global-state critic (task 6; 4.10-4.13), IPPO vs MAPPO with 5 seeds and 100-episode evaluations (4.11, 4.20), division of labour measured on the true fire (4.14-4.15), scout search, house protection, realistic fire, fair house placement (4.16-4.19), the core comparison on the final environment (4.20), and the AI tool disclosure (`AI_USAGE.md`).

- **QMIX** (4.20): done. Longer training (450k) and two scout fixes (350k) did not close the gap to `memory_critic`; QMIX's scouts still search worse, a limitation of learning from one team reward.
- **Unseen spread** is the largest remaining gap on the final environment (three fires at 0.08: 72% vs the oracle's 100%), then division of labour (attended 32% vs 45%).
- **Stale remembered fire** (4.20): forgetting remembered fire once its cell goes stale would remove the 5-9% of reports that point at burnt-out fire; it changes the environment, so every final-environment run would need retraining.
- **One shared network per role** (with an agent-id input: three times the experience per update for the extinguisher policy; the proposal's "one network per role").
- **Learned messages** (4.21): done, with the message-shuffle test and a speaker probe. Learned symbols do not help any algorithm. Next steps would change the training objective and so need every arm retrained: rewarding informative messages and listeners that respond to them (positive signalling and listening, Eccles et al., 2019).
- **More seeds for 4.7-4.9** (2 seeds each, 20-episode evaluations): their smaller differences are not established.
- **Smaller items:** a partially observing greedy baseline (the proposal's "greedy policy", distinct from the oracle); threshold-based curriculum promotion (2.12); spawn tiles kept away from ignition tiles (in 20-49% of evaluation episodes an extinguisher starts within 2 tiles of a fire, which flatters every arm's absolute numbers equally).

## 6. Reproducing the numbers

```bash
# Oracle solvability sweep (one row; vary --alpha and --extinguishers)
python -m fighting_fire_together evaluate --policy oracle --alpha 0.1 --extinguishers 3 --eval-seed 0

# Run 2
python -m fighting_fire_together train --algorithm mappo \
    --curriculum 1@0.03:10000,2@0.05:10000,3@0.06:10000,random@0.08:10000 \
    --coverage-weight 0.1 --explore-weight 0.02 --spot-weight 0.5 --scout-coverage-weight 0.01 \
    --random-spawn --replay 0.3 --eval-episodes 20 --output outputs/runs/40k/mappo-run2

# Jitter study (4.8): all eight runs plus summary, or a subset
python -m fighting_fire_together.studies.jitter
python -m fighting_fire_together.studies.jitter --study repro-check --arms coord_cw0.5 --seeds 7

# Registry studies (4.10-4.20): one Slurm array task per arm and seed, then the summaries
python -m fighting_fire_together.studies.meta_map --study core-realistic --arms nearest --seeds 7 --no-summary
python -m fighting_fire_together.studies.meta_map --study core-realistic --seeds 7,8,9,10,11 --summarize
#   studies: cluster-study, ippo-cluster-study (200k); work-splitting, scout-search, house-protection,
#            realistic-fire, house-clearance, core-realistic (300k); no-clusters, qmix-scouts (350k);
#            qmix-longer (450k). 4.12-4.14: git checkout 50d7ad3. Studies run with cluster reports (all
#            but no-clusters and qmix-scouts) now train with tile reports; for the reported numbers
#            (and to load their checkpoints): git checkout 199bd7d
python -m fighting_fire_together.studies.reevaluation --run outputs/runs/300k/core-realistic/nearest_seed7
python -m fighting_fire_together.studies.behaviour --run outputs/runs/300k/core-realistic/nearest_seed7
python -m fighting_fire_together.studies.reevaluation --summarize 300k/core-realistic   # one study
python -m fighting_fire_together.studies.behaviour --summarize cluster-study ippo-cluster-study   # several
python -m fighting_fire_together.studies.videos   # 200k models; archived output: outputs/archive/videos-200k-old-fire/

# Communication (4.21): the 9-arm study, the learned-message design studies, the probe, the figures
python -m fighting_fire_together.studies.meta_map --study communication --arms mappo_learned --seeds 7 --no-summary
#   also: message-vocab, message-held, message-held-variants (350k)
python -m fighting_fire_together.studies.reevaluation --summarize 350k/communication
python -m fighting_fire_together.studies.message_probe --run outputs/runs/350k/message-vocab/learned_16_seed7
python -m fighting_fire_together.studies.message_probe --summarize outputs/runs/350k/message-probe RUN [RUN ...]
python -m fighting_fire_together.studies.figures   # -> outputs/figures/communication/
python -m fighting_fire_together.studies.seed_ranking 350k/communication
python -m fighting_fire_together.studies.side_by_side --mode hand   # -> outputs/videos/side-by-side-hand/
python -m fighting_fire_together.studies.side_by_side --mode learned --scenarios 3@0.06   # -> side-by-side-learned/
python -m fighting_fire_together.studies.report_figures   # -> outputs/figures/report/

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
