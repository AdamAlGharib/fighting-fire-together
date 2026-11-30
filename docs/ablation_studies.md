# Ablation studies: what each one tested, found, and means

One entry per controlled study, for the report's ablation section. Each study changes one thing against a control, with everything else fixed (same curriculum, budget, rewards, seeds, and test episodes). Full tables, per-seed values, and caveats are in `docs/report_notes.md` (section numbers below); the code for every study is kept in `src/fighting_fire_together/studies/` (one module per study, run with `python -m fighting_fire_together.studies.<module>`).

**How to read the numbers.** "Contained" is the share of test episodes in which every fire was out before the step limit. Each model plays the same fixed test episodes, so comparisons between arms are paired. Two sources of noise matter: the test set (20 episodes per scenario move a cell in steps of 5 points) and the training seed (identical settings can end 20+ points apart). A difference is treated as real only when it is larger than both and holds on most seeds.

**Trained vs unseen.** Unless stated otherwise, the test scenarios are the curriculum's own scenarios: the fire stages use fixed ignition tiles and a fixed building layout, so test episodes differ from training only in agent start tiles, spread randomness, and (random stage) where the single fire starts. They measure performance on the trained task, not generalization. The re-evaluation (4.10, second part) adds held-out spread rates never seen in training, and 4.15 adds three fires at random tiles, a layout no earlier arm trained on.

| study | question | outcome | status |
|---|---|---|---|
| 4.7 memory | Does actor memory reduce jitter? | Recurrent actors best, but no memory option fixed jitter | done (2 seeds); options removed |
| 4.8 jitter | Mask wait steps? Coverage weight? Coordination? | Wait-step mask is the main fix; coordination within noise | done (2 seeds) |
| 4.9 IPPO vs MAPPO | Does the centralized critic help (concatenated observations)? | Roughly tied | done (2 seeds) |
| 4.10 meta-map | Cluster reports, view vs memory, global-state critic? | Memory clusters + global-state critic best, also on unseen spread rates | done (5 seeds, re-evaluated on 100 episodes) |
| 4.11 IPPO on the meta-map | Does the meta-map help without centralized training? | No: IPPO with memory clusters is unstable (3 of 5 seeds collapse) | done (5 seeds, re-evaluated) |
| 4.12 messages vs targets | Messages or coverage targets: which causes the 4.10 gain? | Memory messages alone are enough; memory targets only help where fires start on fixed tiles | done (5 seeds, re-evaluated) |
| 4.13 critic ablation | Which part of the global state makes the critic help: true fire locations or agent positions? | Neither alone: removing either leaves results within noise of the full state (the reports in the state already carry most fire information) | done (5 seeds, re-evaluated) |
| 4.14 intent messages | Does "I'm going to this fire, ETA N" make extinguishers split? | No: hand-coded intents change nothing; learned intents are worse (undertrained, 4x larger action space). Teams already attend as many fires as the oracle on two fires | done (5 seeds, re-evaluated + separation metric) |
| 4.15 work splitting | Do more training steps on three fires (incl. random tiles) help? | No: rebalancing is within noise; 1.5x the budget helps a lot (+17 on three fires). Attended fires barely move; containment does | done (300k, 5 seeds, re-evaluated + separation) |

## 4.7 Actor memory (feed-forward vs previous move vs recurrent)

- **Question.** Extinguishers moved back and forth between two tiles. Is that because the feed-forward actor forgets what it was doing?
- **Arms.** Feed-forward (control); observe the previous move; GRU actors. MAPPO, 100k steps, map size 17, seeds 7 and 8.
- **Outcome.** Recurrent actors scored highest (70/32/5/38% contained on 1/2/3 fires/random vs 50/22/2/18% for the control), and the random-start gain held on both seeds; stages 1-2 overlapped across seeds. Previous move was inconclusive (one good seed, one poor). No arm brought extinguisher back-and-forth down to random's rate.
- **What it means.** The jitter was not mainly a memory problem, which led to 4.8. Because the best later setups are feed-forward, the memory options were removed to keep the code simple (reproducible from commit 52657ff).

## 4.8 Wait-step mask, coverage weight, and coordination

- **Question.** Extinguishers move only every other step but chose an action every step, and those ignored choices were trained on. Does masking them (STILL only) fix the jitter? Does the coverage weight matter? Does extinguisher coordination (position sharing + per-agent difference rewards) help?
- **Arms.** No mask (control), mask at coverage 0.1 and 0.5, mask + coordination at 0.1 and 0.5. MAPPO, 100k steps, size 17, seeds 7 and 8.
- **Outcome.** The mask roughly doubles containment everywhere: 98/100/55/70% (mask, coverage 0.5) vs 50/22/2/18% (control). Every masked run beats every unmasked run on every scenario. Coverage 0.5 beats 0.1. Coordination adds at most a few episodes on random starts (82% vs 70%), within noise, and produces no division of labour.
- **What it means.** The largest single improvement in the project was fixing a training flaw, not adding an algorithmic feature: half of the extinguishers' policy-gradient samples were noise. All later studies use the mask, coverage 0.5, and coordination.

## 4.9 IPPO vs MAPPO (concatenated-observation critic)

- **Question.** Does MAPPO's centralized critic beat independent learners on the 4.8 settings?
- **Arms.** IPPO and MAPPO on the two best 4.8 setups, seeds 7 and 8.
- **Outcome.** Roughly tied: MAPPO slightly ahead on stages 1-2, IPPO slightly ahead on three fires, trading places on random starts, all within noise. IPPO trains 15-20% faster. A teammate's 1M-step runs agree (both plateau near 93-96%).
- **What it means.** Consistent with the literature (IPPO is often competitive). The likely reason: a critic that only concatenates local observations knows little more than the actors together, so the test of centralized training needs a real global state (4.10).

## 4.10 Meta-map: cluster reports, report source, and a global-state critic

- **Question.** Following the team sketch: if scouts report fire *clusters* (centre and size) instead of one tile, and clusters become the extinguishers' targets, does the team do better? Does it matter whether clusters come from what scouts see now (`view`) or from their shared memory of known fires (`memory`, the meta-map: a fire stays reported after the scout moves on)? Does a MAPPO critic that reads the privileged global state help?
- **Arms.** `nearest` (one-tile reports, control), `view`, `memory`, `view_critic`, `memory_critic`. Harder map (size 21, 150-step limit), 200k steps, all with the 4.8 best settings, seeds 7-11.
- **Outcome (training-time evaluation, 20 episodes per scenario per seed).** Contained on 1/2/3 fires/random: `nearest` 67/44/22/38%, `view` 73/43/18/35%, `memory` 89/74/43/44%, `view_critic` 91/59/38/46%, `memory_critic` 97/80/56/60%. `memory` and `memory_critic` beat the control on 1-3 fires on all 5 seeds (+21 to +36 points). `view` is no better than the control. The global-state critic adds +11 to +20 over `view` (mostly 4 of 5 seeds) and +6 to +16 over `memory` (within noise on its own). Still no division of labour.
- **What it means.** (1) The useful part of the meta-map idea is persistence: reporting remembered fires lets scouts keep searching while extinguishers still know where to go; clustering what is in view right now does nothing by itself. (2) This is the first evidence in the project that centralized training pays off, once the critic sees real global information (the professor's task 6), unlike the concatenated-observation critic of 4.9. (3) `memory_critic` is the setup to carry forward.
- **Limits.** Cluster arms change both the messages and the extinguishers' coverage targets, so the study cannot say which causes the gain (next study). The test scenarios are the trained ones; see the re-evaluation below for fresh and held-out episodes.
- **Re-evaluation.** All 25 final models on 100 fresh episodes per trained scenario (seed 20000+, never used before) plus three unseen spread rates (`studies/reevaluation.py`). Contained, mean ± sd over 5 seeds:

| study | 1 fire, 0.03 (trained) | 2 fires, 0.05 (trained) | 3 fires, 0.06 (trained) | random tile, 0.08 (trained) | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random tile, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| One-tile reports (`nearest`) | 69 ± 8% | 44 ± 13% | 19 ± 7% | 42 ± 7% | 18 ± 7% | 8 ± 2% | 33 ± 8% |
| Clusters in view (`view`) | 75 ± 19% | 50 ± 12% | 20 ± 10% | 41 ± 11% | 22 ± 10% | 10 ± 5% | 35 ± 8% |
| Clusters from memory (`memory`) | 93 ± 4% | 72 ± 9% | 40 ± 8% | 58 ± 6% | 37 ± 8% | 19 ± 6% | 45 ± 8% |
| View + global critic (`view_critic`) | 91 ± 3% | 68 ± 7% | 41 ± 11% | 57 ± 8% | 33 ± 8% | 19 ± 5% | 47 ± 5% |
| Memory + global critic (`memory_critic`) | **98 ± 2%** | **84 ± 3%** | **50 ± 12%** | **69 ± 6%** | **44 ± 7%** | **24 ± 8%** | **52 ± 9%** |

  The ranking holds on the larger test set and on the unseen spread rates. `memory_critic` beats `nearest` everywhere on all 5 seeds (+16 to +41 points, 95% CI excluding 0). It beats `view_critic` significantly on three trained scenarios (1 fire, 2 fires, random start) and is ahead but within noise on 3 fires and the unseen scenarios. The global-state critic over `view` is the most consistent single effect (significant on six of seven scenarios).

## 4.11 IPPO on the meta-map

- **Question.** Is the 4.10 gain a communication effect that also helps independent learners, and does `memory_critic` (centralized, global state) now beat IPPO on the same setup?
- **Arms.** `ippo_nearest`, `ippo_memory` (IPPO, otherwise identical to 4.10), seeds 7-11, re-evaluated like 4.10. Script: `python -m fighting_fire_together.studies.meta_map --study ippo-cluster-study`.
- **Outcome.** Contained on the trained scenarios (1/2/3 fires/random): `ippo_nearest` 75/43/20/46%, `ippo_memory` 55/34/16/34%, against MAPPO `memory` 93/72/40/58% and `memory_critic` 98/84/50/69%. Memory clusters make IPPO worse on average and wildly seed-dependent: two seeds learn well (the best matches MAPPO), two learn and then collapse late in training, one never learns. On one-tile reports IPPO and MAPPO stay tied, as in 4.9.
- **What it means.** The meta-map's benefit is not a pure communication effect: it needs centralized training. Persistent team-level reports only pay off when the critic also sees team-level information; otherwise training is unstable. This strengthens the case for MAPPO with a global-state critic (`memory_critic`) and answers the professor's question of when centralized training beats independent learners: not with one-tile reports (4.9, `nearest` ≈ `ippo_nearest`), but clearly with the meta-map. The reason for IPPO's instability is a hypothesis (local critics cannot predict rewards tied to remembered fires elsewhere on the map), not tested.

## 4.12 Messages vs targets

- **Question.** In 4.10, the report source set two things at once: what scouts broadcast (an observation) and which fires the extinguishers' coverage reward targets (reward shaping). Which one causes the memory gain?
- **Arms.** A 2x2 on the `memory_critic` setup: messages from view or memory x targets from view or memory. The two corners are `view_critic` and `memory_critic` from 4.10; the new arms are `msg_memory_tgt_view` and `msg_view_tgt_memory` (new `target_source` option in `clustering.py`), seeds 7-11, re-evaluated like 4.10. Script: `python -m fighting_fire_together.studies.meta_map --study source-study`.
- **Outcome.** Contained on 1/2/3 fires/random start (trained) and 2 fires/3 fires/random start at faster spread (unseen):

| study | 1 fire, 0.03 | 2 fires, 0.05 | 3 fires, 0.06 | random tile, 0.08 | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) | random tile, 0.10 (unseen) |
|---|---|---|---|---|---|---|---|
| View messages + view targets (`view_critic`) | 91% | 68% | 41% | 57% | 33% | 19% | 47% |
| View messages + memory targets | 96% | 82% | 53% | 61% | 46% | 25% | 47% |
| Memory messages + view targets | 98% | 83% | **57%** | **72%** | 45% | **27%** | **55%** |
| Memory messages + memory targets (`memory_critic`) | 98% | 84% | 50% | 69% | 44% | 24% | 52% |

  Memory messages alone match the full `memory_critic` everywhere (differences −6 to +2 points). Memory targets alone also recover most of the gain on the fixed-ignition stages, but not on random ignitions (61% vs 72% at random@0.08; no gain over `view_critic` at random@0.10). The two halves are not additive.
- **What it means.** Why memory helps: extinguishers gain from *knowing* about fires the scouts saw earlier, carried in the messages. A reward pointing at remembered fires works only where fire locations are predictable: in stages 1-3 fires always start on the same tiles, so extinguishers can learn where fires usually are from the reward alone. When a fire can start anywhere, only the messages tell them where it is. For the report, persistent information in the messages is the mechanism, and the reward half is mostly redundant. This explanation fits every seed's direction, but each individual difference is within its 95% CI.

## 4.13 Critic ablation: which part of the global state matters

- **Question.** The global-state critic is one of the two big gains in 4.10. Does it come from knowing the true fire locations, or from knowing every agent's position?
- **Arms.** `memory_critic` with the true fire clusters removed from the critic's state (`critic_no_fires`), or the agent positions removed (`critic_no_positions`); the state keeps its size, so only the information changes. Seeds 7-11, re-evaluated like 4.10. Script: `python -m fighting_fire_together.studies.meta_map --study critic-ablation`.
- **Outcome.** Contained (1/2/3 fires/random start; then the three unseen scenarios): no fires 93/76/50/67%, 42/21/52%; no positions 95/86/56/72%, 45/28/53%; full state (`memory_critic`) 98/84/50/69%, 44/24/52%; no global state (`memory`) 93/72/40/58%, 37/19/45%. Neither removal makes a significant difference against the full state (no positions: −6 to +3 points; no fires: 0 to +9 in favour of the full state, mixed seeds).
- **What it means.** The critic's gain is not tied to one privileged input. The most likely reason is redundancy: the critic's state also contains the scouts' broadcast reports, which with memory reports are clusters of the fires the team already knows about, so removing the true fire locations only removes what nobody has seen yet. For the report: the global-state critic helps (4.10), and the information it adds overlaps with the memory reports. A cleaner test would also remove the reports from the critic's state (not run).

## 4.14 Intent messages: "I'm going to this fire, ETA N"

- **Question.** Can extinguishers split between fires without a central coordinator (a dispatch approach was dropped for its real-world weaknesses), if each announces which fire it is heading for and how long it will take? Each extinguisher then sees, per reported fire cluster, how many teammates are heading there, the best teammate's time estimate, and its own, so it can decide whether to support a fire or spread out.
- **Arms.** On `memory_critic`, rewards unchanged: `intent_movement` (the announcement is inferred from the extinguisher's moves, hand-coded) and `intent_learned` (the extinguisher chooses what to announce as part of its action). Seeds 7-11, re-evaluated like 4.10. Script: `python -m fighting_fire_together.studies.meta_map --study intent-study`; code `src/fighting_fire_together/intent.py`.
- **How separation is measured.** *Attended fires*: at every step with at least two separate fire clusters, the share of clusters with an extinguisher within 2 moves of putting it out; on the true fire, so every setup is scored alike (`studies/separation.py`, 50 episodes per multi-fire scenario). Random movement scores 14-16%, the oracle 37-50%.

| study | 2 fires, 0.05 (trained) | 3 fires, 0.06 (trained) | 2 fires, 0.08 (unseen) | 3 fires, 0.08 (unseen) |
|---|---|---|---|---|
| Random movement | 14% | 16% | 16% | 16% |
| One-tile reports (`nearest`) | 26% | 27% | 26% | 25% |
| Memory + global critic (`memory_critic`) | 37% | 36% | 33% | 30% |
| + hand-coded intents (`intent_movement`) | 39% | 37% | 33% | 31% |
| + learned intents (`intent_learned`) | 39% | 33% | 32% | 29% |
| Oracle | 37% | 46% | 44% | 50% |

- **Outcome.** Hand-coded intents change nothing: attended fires +0 to +2 points and containment −2 to +6 points against `memory_critic`, none significant. Learned intents are worse on containment on every seed in six of seven scenarios (−13 to −27 points; e.g. 57% vs 84% on two fires) and still improving at the end of training: combining the move and the announcement makes the action space 4x larger, and nothing rewards an honest announcement.
- **What it means.** Division of labour was underestimated by the earlier diagnostic: on two fires the trained team already attends as many fires as the oracle, and the meta-map is what raised it (+5 to +11 points over one-tile reports, all seeds). Intent messages add nothing on top. The remaining gap is on three simultaneous fires (contained 50% vs the oracle's 99%, with the same three slow extinguishers), so it is learnable; extra information (intents) did not close it.

## 4.15 Work splitting on three fires

- **Question.** Three fires are where the team falls furthest behind the oracle. Is it because extinguishers pile onto one fire, and would more training on three fires help them split?
- **Diagnostic first** (existing models): when some fire is unattended, how often are two extinguishers on the same fire? The oracle does this *more* than the learners (10-18% vs 8-11% of steps), so piling on is not the failure; a planned reward against it was dropped.
- **Arms.** At 300k steps (1.5x; the control is retrained at 300k so budget and curriculum are not confounded), on `memory_critic`: the default curriculum scaled (control), and `rebalanced`, which spends half the budget on three fires, half of that with the fires at random tiles; no other scenario gets fewer than 45k steps. Seeds 7-11; re-evaluated like 4.10 plus three fires at random tiles. Script: `python -m fighting_fire_together.studies.meta_map --study work-splitting`.

| study | 1 fire | 2 fires | 3 fires | random tile | 2 fires (unseen) | 3 fires (unseen) | random (unseen) | 3 fires at random tiles |
|---|---|---|---|---|---|---|---|---|
| `memory_critic`, 200k | 98% | 84% | 50% | 69% | 44% | 24% | 52% | - |
| `memory_critic`, 300k | 98% | 92% | 67% | 78% | 60% | 36% | 61% | 50% |
| `rebalanced`, 300k | 98% | 88% | 64% | 78% | 51% | 30% | 61% | 46% |
| Oracle | 100% | 100% | 99% | 100% | 95% | 95% | 97% | 100% |

- **Outcome.** Rebalancing is within noise of the control everywhere (−9 to −0 points), even on the random-tile layout it trained on. The extra budget is what helps: +7 to +17 points on the multi-fire scenarios (significant on four of seven, 4-5 of 5 seeds), and the control was still improving at 300k. Across all memory-report MAPPO arms, attended fires on three fires barely change (28-38%, oracle 46-50%), while three-fire containment ranges from 28% to 67%.
- **What it means.** The 200k setup was undertrained for three fires. Gains come from fighting the reached fires better, not from spreading over more of them, so division of labour in the "split over more fires" sense is not the bottleneck. Next lever: more experience (budget, or a shared network per role for sample efficiency), not a different mix of experience.

