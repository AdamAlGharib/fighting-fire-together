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
