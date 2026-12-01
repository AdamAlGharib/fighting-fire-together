# Ablation studies

What each controlled study tested, found, and means, for the report's ablation section. Each study changes one thing against a control with everything else fixed. The evidence (full tables, paired differences, per-seed notes, caveats) is in `docs/report_notes.md` under the same section numbers; the code is in `src/fighting_fire_together/studies/`.

**Reading the numbers.** "Contained" is the share of test episodes in which every fire was out before the step limit. Comparisons are paired: every model plays the same test episodes. From 4.10 on, results are 5 training seeds x 100 fresh episodes per scenario, and a difference counts as real when its 95% confidence interval over seeds excludes 0 and most seeds agree; 4.7-4.9 used 2 seeds x 20 episodes, so only large differences there are established. The training scenarios use fixed ignition tiles and buildings, so they test the trained task on new episodes, not new environments; "unseen" scenarios use spread rates no stage trained on, and 4.15 adds three fires at random tiles.

| study | question | answer |
|---|---|---|
| 4.7 actor memory | Does memory stop extinguishers jittering? | No: recurrent actors score best, but jitter remains |
| 4.8 wait-step mask | Does masking the steps where extinguishers cannot move fix it? | Yes: the largest single gain (50% -> 98% on one fire) |
| 4.9 IPPO vs MAPPO | Does a critic on concatenated observations help? | No: roughly tied |
| 4.10 meta-map | Do cluster reports from shared memory and a global-state critic help? | Yes, both: three fires 19% -> 50%, also at unseen spread rates |
| 4.11 IPPO on the meta-map | Does the meta-map help without centralized training? | No: it makes IPPO unstable |
| 4.12 messages vs targets | Is the gain in the messages or in the reward targets? | The messages |
| 4.13 critic ablation | Which part of the global state does the critic need? | No single part |
| 4.14 intent messages | Does "I'm going to this fire, ETA N" make extinguishers split? | No |
| 4.15 work splitting | Does more training on three fires help? | More budget yes (+17 points), a rebalanced curriculum no |
| 4.16 scout search | Why do scouts sit still and hug walls, and what fixes it? | An exploration reward, with STILL removed: idling stops, the map stays nearly as fresh as a scripted scout's, team gain small |
| 4.17 house protection | Can extinguishers prioritize fires near houses? | A little, if reports carry each fire's threat to houses; not through reward targets |
| 4.18 realistic fire | Was the fire realistic, and do 4.16-4.17 still help under a realistic one? | No: it hardly burned out and re-lit behind extinguishers. Under a calibrated fire (burn-out 0.95, 15-step protection) the plain control is best |

**Headline numbers, meta-map studies** (contained %, mean of 5 seeds; attended = share of fire clusters an extinguisher is working, on the true fire):

| setup | study | 2 fires | 3 fires | 3 fires, unseen spread | 3 fires, random tiles | attended, 3 fires |
|---|---|---|---|---|---|---|
| random movement | - | 3 | 1 | 0 | 0 | 16 |
| one-tile reports (`nearest`) | 4.10 | 44 | 19 | 8 | 12 | 27 |
| clusters in view (`view`) | 4.10 | 50 | 20 | 10 | 15 | 28 |
| clusters from memory (`memory`) | 4.10 | 72 | 40 | 19 | 24 | 32 |
| view + global critic (`view_critic`) | 4.10 | 68 | 41 | 19 | 25 | 34 |
| **memory + global critic (`memory_critic`)** | 4.10 | **84** | **50** | **24** | **38** | **36** |
| IPPO, one-tile reports | 4.11 | 43 | 20 | 9 | 17 | 25 |
| IPPO, memory | 4.11 | 34 | 16 | 9 | 10 | 22 |
| memory messages, view targets | 4.12 | 83 | 57 | 27 | 43 | 37 |
| view messages, memory targets | 4.12 | 82 | 53 | 25 | 31 | 37 |
| critic without fire locations | 4.13 | 76 | 50 | 21 | 41 | 36 |
| critic without agent positions | 4.13 | 86 | 56 | 28 | 46 | 36 |
| + hand-coded intents | 4.14 | 85 | 56 | 27 | 44 | 37 |
| + learned intents | 4.14 | 57 | 28 | 10 | 20 | 33 |
| `memory_critic`, 300k steps | 4.15 | 92 | 67 | 36 | 50 | 37 |
| rebalanced curriculum, 300k | 4.15 | 88 | 64 | 30 | 46 | 38 |
| oracle | - | 100 | 99 | 95 | 100 | 46 |

All at 200k steps unless stated; 2 and 3 fires at spread 0.05 and 0.06, unseen at 0.08; random tiles: three fires at random tiles, spread 0.06, a layout only the rebalanced curriculum trained on.

**Headline numbers, houses and fire dynamics** (4.16-4.18: rectangular houses, 300k steps, all on `memory_critic`; contained % and houses saved of 3, mean of 5 seeds):

| setup | study | fire | 3 fires | 3 fires, unseen spread | 3 fires, random tiles | houses saved, 3 fires |
|---|---|---|---|---|---|---|
| control | 4.16-4.17 | old | 52 | 23 | 46 | 2.09 |
| + scout fix | 4.16 | old | 63 | 29 | 46 | 2.23 |
| + threat in reports | 4.17 | old | 61 | 28 | 48 | 2.27 |
| + scout fix + threat in reports | 4.17 | old | 64 | 31 | 51 | 2.34 |
| control | 4.18 | realistic | **92** | **70** | **90** | **2.61** |
| + scout fix | 4.18 | realistic | 85 | 60 | 85 | 2.58 |
| + scout fix + threat in reports | 4.18 | realistic | 87 | 65 | 87 | 2.54 |
| random movement | - | realistic | 16 | 3 | 21 | 1.12 |
| oracle | - | realistic | 100 | 100 | 100 | 2.94 |

Old fire: burning tiles burn out with probability 0.01 per step and extinguished tiles are protected for 3 steps; realistic fire: 0.05 and 15 steps (4.18). Results under the two fires are not comparable as methods, only as tasks.

## 4.7 Actor memory

Extinguishers jittered between two tiles; was the feed-forward actor forgetting what it was doing? Recurrent (GRU) actors scored highest (70/32/5/38% on 1/2/3 fires/random start vs 50/22/2/18%), but no memory option brought jitter down to random's rate. **Meaning:** jitter was not a memory problem, which led to 4.8. The memory options were later removed (reproducible from commit 52657ff).

## 4.8 Wait-step mask, coverage weight, coordination

Extinguishers move every other step but chose an action every step, and the ignored choices were trained on. Masking those steps (only STILL allowed) roughly doubles containment everywhere (98/100/55/70% vs 50/22/2/18%), on every run; coverage weight 0.5 beats 0.1; extinguisher coordination (position sharing + per-agent rewards) adds little. **Meaning:** the largest improvement in the project was fixing a training flaw (half the extinguishers' training samples were noise), not adding a feature. All later studies use these settings.

## 4.9 IPPO vs MAPPO

On the 4.8 settings IPPO and MAPPO are roughly tied, and IPPO trains 15-20% faster. **Meaning:** a critic that only concatenates local observations knows little more than the actors together; testing centralized training properly needs a real global state (4.10). Later results (4.11) keep this tie for one-tile reports.

## 4.10 Meta-map: cluster reports and a global-state critic

Following the team sketch, scouts report fire clusters, either of what they see now (`view`) or of the team's shared memory of known fires (`memory`, the meta-map), and MAPPO's critic can read a privileged global state. Memory reports beat one-tile reports on every seed and scenario (+11 to +28 points); clusters of what is in view do not. The global-state critic adds +9 to +21 over `view` and +5 to +12 over `memory`. `memory_critic` is the best setup on every scenario, including unseen spread rates and three fires at random tiles (38% vs 12% for one-tile reports). **Meaning:** remembering fires after the scout moves on is the useful part of the idea, and centralized training pays off once the critic sees real global information (the professor's task 6).

## 4.11 IPPO on the meta-map

With IPPO, memory reports make results worse and unstable (two seeds learn well, two collapse late, one never learns), while IPPO and MAPPO stay tied on one-tile reports. **Meaning:** the meta-map's benefit needs centralized training; this is where MAPPO clearly beats independent learners.

## 4.12 Messages vs targets

The report source set both what scouts broadcast and what the coverage reward targets. Memory messages alone match the full setup; memory targets alone help on fixed-tile fires but not when fires start at random (61% vs 72% on one random fire; on three fires at random tiles 31% vs 43%, significant on all 5 seeds). **Meaning:** the gain comes from extinguishers *knowing* where earlier-seen fires are; a reward can only stand in for that where fire locations are predictable.

## 4.13 Critic ablation

Removing either the true fire locations or the agent positions from the critic's state leaves results within noise of the full state. **Meaning:** the critic's benefit is not tied to one privileged input; the broadcast memory reports in its state already carry most of the fire information.

## 4.14 Intent messages

Without a central coordinator (a dispatch approach was dropped for its real-world weaknesses), extinguishers announce the cluster they head for and an ETA, and see teammates' announcements, so each can decide to support a fire or spread out. Hand-coded announcements change nothing; learned ones are worse (still improving at 200k with four times the actions). Measured on the true fire, the team already attends as many fires as the oracle on two fires; the gap is on three. **Meaning:** more information about teammates' plans does not improve splitting; the meta-map is what raised it.

## 4.15 Work splitting on three fires

A diagnostic showed the oracle piles onto one fire *more* than the learners, so piling on is not the failure (a planned reward against it was dropped). At 1.5x the budget, with the control retrained at the same budget, spending half the training on three fires (including random tiles) is within noise of the control, while the extra budget itself adds +7 to +17 points on multi-fire scenarios (three fires 50% -> 67%). **Meaning:** 200k steps was undertrained for three fires, and the gains come from fighting the fires reached better, not from covering more of them: across the memory-report MAPPO setups, attended fires on three fires barely move (32-38%) while three-fire containment ranges from 28% to 67%.

## 4.16 Scout search

Scouts idled on 15% of their steps and stood at the map edge a third of the time, although stale ground and unknown fires remained. Their stale map was verified correct, so the information was there; the incentive to use it was not. Removing STILL alone just moved the idling to pacing along the wall; a larger exploration reward made scouts search, and with both (exploration 0.3, no STILL) scouts never idle, spend random-walk levels of time at the wall, and keep the map about as fresh as a scripted greedy scout that reads it. Team results improved modestly (+7 points on two fires, 5 of 5 seeds; +12 on three fires, 4 of 5) and barely separate the fix variants. A "stale compass" input (stale share in each direction) did not help and was removed. The control here is weaker than 4.15's because training with rectangular houses hurt, not because burning houses go unreported (checked) or the map is harder (cross-evaluated). **Meaning:** the scout problem was a reward problem, not a perception or masking bug; better search is worth a few points, not a step change.

## 4.17 House protection

Each fire cluster gets a threat value (closeness to the nearest house tile). Putting it in the scouts' reports saves more houses on three fires (+0.18 of 3, all 5 seeds) and stacks with the scout fix; using it to weight the coverage reward does nothing; a larger house-loss penalty alone makes training unstable (two of five seeds collapse), though with threat reports it is stable and saves the most houses on random-tile fires. **Meaning:** as in 4.12, giving extinguishers the information works and reshaping the reward around it does not; the gains are real but small.

## 4.18 Realistic fire

Under the original rules a burning tile burned for about 100 steps (longer than an episode) and an extinguished tile could re-ignite after 3 steps, so a trained team re-lit about 100 tiles per three-fire episode and random movement saved almost no houses. A calibration grid (random, oracle, one trained model; no training) showed the burn-out rate sets the difficulty and the protection time sets re-ignition. A tile burning about 20 steps and staying protected 15 after being put out (like wetted fuel) gives a task that random movement rarely solves (7-43% contained) and the oracle always does. Retrained on that fire, the plain control contains 92% of three-fire episodes (52% under the old fire) and 90% at random tiles; the gap to the oracle remains on unseen spread (70% vs 100%). Neither the scout fix nor the house-aware options improve on it (none significantly), and combining threat reports with the larger penalty is worse on 4 of 5 seeds. **Meaning:** the old fire was harsher than real fire in a specific, unrealistic way, and the 4.16-4.17 gains were answers to it; with realistic fire the memory reports and global critic alone do the job, and the remaining weakness is generalization to faster spread.
