# Ablation studies

What each controlled study tested, found, and means, for the report's ablation section, in the order the project developed: implement IPPO and MAPPO, make them learn, add communication, unstick the scouts, protect the houses, and finally make the fire realistic. Most studies first ran on the original ("old") fire; the ones the conclusions rest on were then re-run on the final environment, so every stage below ends with a final-environment result. The evidence (full tables, paired differences, per-seed notes, caveats) is in `docs/report_notes.md` under the section numbers given; the code is in `src/fighting_fire_together/studies/`.

**The final environment** (`FINAL_ENV`, 4.18-4.19): map 21, 150 steps, 2 scouts and 3 extinguishers; a burning tile burns out after about 20 steps and extinguished ground stays protected for 15 (old fire: about 100 and 3); three rectangular houses (2x2, 2x3, 1x2; lost when any tile burns) kept at least 3 tiles from where fires start and from each other; 300k training steps.

**Reading the numbers.** "Contained" is the share of test episodes in which every fire was out before the step limit; "houses saved" is out of 3. Comparisons are paired: every model plays the same test episodes. From 4.10 on, results are 5 training seeds x 100 fresh episodes per scenario, and a difference counts as real when its 95% confidence interval over seeds excludes 0 and most seeds agree; 4.7-4.9 used 2 seeds x 20 episodes, so only large differences there are established. Training scenarios use fixed ignition tiles, so they test the trained task on new episodes; "unseen" scenarios use spread rates no stage trained on, plus three fires at random tiles. Behaviour (idling, fires attended, ...) is measured on 50 episodes per multi-fire scenario (`studies/behaviour.py`).

| stage | question | old fire | final environment |
|---|---|---|---|
| 1. IPPO, MAPPO and QMIX (4.9, 4.11, 4.20) | Does centralized training help? | Not with a critic on concatenated observations: tied | Tied on one-tile reports; with a critic on the true global state, far ahead (+20 to +43 points over IPPO); recurrent QMIX is the best setup without that critic |
| 2. Making them learn (4.7-4.8) | Why did extinguishers jitter instead of fighting fire? | Half their training samples were noise; masking the steps they cannot move: 50% -> 98% on one fire | Back-and-forth at random-walk level (15%) with the final setup |
| 3. Communication (4.10, 4.12-4.15) | Does a shared memory of fires (meta-map) plus a global critic help? | Yes: three fires 19% -> 50% | Yes, more: three fires 41% -> 91%; fires attended at once 16% -> 32% |
| 4. Scouts stuck at walls (4.16) | Why do scouts sit still and hug walls? | Missing incentive, not perception: an exploration reward with no STILL stops it; team gain small | The global critic largely solves it; the scout fix improves search further but not the team |
| 5. Houses (4.17, 4.19) | Can the team protect houses? | Reports that carry a fire's threat to houses: +0.18 houses | Fair placement (no fire starting beside a house): +0.1 houses; house-aware options no gain |
| 6. Fire revamp (4.18) | Was the fire realistic? | No: it hardly burned out and re-lit behind extinguishers | Calibrated: random movement contains 7-43%, the oracle 100% |
| 7. Message types (4.21) | Do messages help, and can agents learn their own? | - | Hand-coded reports help IPPO, MAPPO and QMIX (+13 to +39 points); learned symbols help none (within ±9, none significant) |

**Headline numbers, final environment** (4.20; 300k steps, mean of 5 seeds):

| setup | contained: 2 fires | 3 fires | 3 fires, unseen spread | 3 fires, random tiles | houses saved, 3 fires | fires attended, 3 fires |
|---|---|---|---|---|---|---|
| random movement | 46 | 15 | 6 | 25 | 1.41 | 12 |
| IPPO, one-tile reports | 68 | 42 | 22 | 47 | 2.03 | 16 |
| MAPPO, one-tile reports | 64 | 41 | 20 | 54 | 1.93 | 16 |
| IPPO, memory reports | 76 | 53 | 29 | 59 | 2.24 | 20 |
| MAPPO, memory reports | 84 | 61 | 34 | 69 | 2.32 | 23 |
| QMIX, memory reports (recurrent, mixer on the global state) | 86 | 71 | 49 | 72 | 2.59 | 21 |
| **MAPPO, memory reports + global critic** | **96** | **91** | **72** | **90** | **2.72** | **32** |
| oracle | 100 | 100 | 100 | 100 | 2.98 | 45 |

2 and 3 fires at spread 0.05 and 0.06, unseen at 0.08, random tiles at 0.06. On the old fire (4.10-4.11, 200k steps) the same setups contained 19-20% (one-tile reports), 16% (IPPO, memory), 40% (memory), and 50% (with the global critic) of three-fire episodes.

## 1. IPPO, MAPPO and QMIX

On the early setup IPPO and MAPPO were roughly tied, IPPO training 15-20% faster (4.9): a critic that only concatenates local observations knows little more than the actors together. On the meta-map, IPPO with memory reports was unstable on the old fire (two seeds learned, two collapsed late, one never learned; 4.11). On the final environment (4.20) IPPO no longer collapses, but memory reports add only 0 to +12 points to it, while MAPPO with a critic on the true global state is ahead of IPPO with the same reports on every scenario and seed (+20 to +43). QMIX, whose mixer is conditioned on the same global state, improved with two changes to the first implementation: keeping its replay buffer across curriculum scenarios (three fires 48% -> 61%) and recurrent agent networks trained on whole episodes (61% -> 71%). It is then ahead of IPPO and MAPPO with memory reports (not significantly against MAPPO) and 10 to 23 points below MAPPO with the global critic; reward shaping, n-step returns, double-Q targets and larger training settings did not help. Training QMIX longer (450k) helped it only on the unseen and random-tile scenarios (three fires 71% -> 74%) while MAPPO with the global critic did not improve past 300k, so the ranking held. Two fixes for QMIX's weak scout search at 350k also failed: putting the scouts' search rewards into the team reward (three fires 83% -> 70%) or stopping scouts from staying still (83% -> 70%). With one team reward, the scout terms also enter the extinguishers' learning signal, and scouts forced to move do not search. **Meaning:** centralized training pays off once the critic sees real global information, not merely more of the same local views; this is where MAPPO clearly beats independent learners, and a value-mixing method with the same global state comes closer but does not reach it.

## 2. Making them learn

Extinguishers jittered between two tiles. Recurrent actors scored highest but did not stop it (4.7): it was not a memory problem. Extinguishers move every other step but chose an action every step, and the ignored choices were trained on; masking those steps (only STILL allowed) roughly doubled containment everywhere (98/100/55/70% vs 50/22/2/18%), the largest single improvement in the project (4.8). On the final environment the best setup's extinguishers return to the tile they just left on 15% of moves, the level of random movement (other setups 26-37%). **Meaning:** the decisive fix was a training flaw (half of the extinguishers' samples were noise), not a new feature.

## 3. Communication: the meta-map and the global-state critic

Scouts report fire *clusters* (outdated: since the clustering ablation of 4.20 they report remembered fire tiles) from the team's shared memory of where fire was seen (the meta-map), so a fire stays reported after the scout moves on; MAPPO's critic can read a privileged global state. On the old fire, memory reports beat one-tile reports on every seed (+11 to +28 points), clusters of only what is in view did not, and the global critic added +5 to +12 (4.10). Follow-ups there: the gain came from the messages, not from the reward targets (4.12); no single part of the critic's state carried it (4.13); announcing "I'm going to this fire, ETA N" did not improve splitting (4.14); a larger budget helped and rebalancing the curriculum did not (4.15). On the final environment the effect is larger: three fires 41% -> 91%, every scenario and seed better, and the global critic is now the larger part (+12 to +38 over memory reports alone). The extinguishers also attend twice as many fires at once (16% -> 32%; oracle 45%), which on the old fire barely moved. Clustering itself was then ablated (4.20, "Clusters removed"): reporting the three remembered fire tiles nearest a scout instead of clusters changed nothing (−2 to +5 points, none significant), so clustering was removed; retrained without it at 350k, the setup again contains 91% of three-fire episodes. **Meaning:** remembering fires after the scout moves on, combined with centralized training on the true state, is the method's main contribution, and it holds on both fires; grouping the remembered fire into clusters was not needed.

## 4. Scouts stuck at walls

Scouts idled on 15% of their steps and stood at the map edge a third of the time although stale ground and unknown fires remained; their stale map was verified correct, so the information was there and the incentive was not (4.16). On the old fire, an exploration reward with STILL removed stopped the idling and brought the map close to a scripted greedy scout's, for a modest team gain (+7 to +12 points). On the final environment, the global critic alone keeps scouts mostly moving (16% idle, 23% at the wall; one-tile and memory-only setups 36-52% and 42-66%); the scout fix improves search further (4% idle, fresher map than the greedy scout) without improving containment or houses (4.18-4.19). **Meaning:** the scouts' failure was a credit-assignment problem that the centralized critic mostly fixes; extra search beyond that does not translate into fighting fire better.

## 5. Houses

On the old fire, putting each fire's closeness to the nearest house into the scouts' reports saved +0.18 houses (of 3) on three fires, every seed, while weighting the reward toward fires near houses did nothing, as in 4.12 (4.17). Under realistic fire, houses were lost mostly when a fire *started* beside them: the fixed layout put all three within three tiles of an ignition tile. Keeping houses at least three tiles from fire starts and from each other saved about 0.1 more houses with unchanged containment; the house-aware options gave no further gain (4.19). **Meaning:** much of the house loss was unfair placement rather than poor protection; with fair placement the plain setup is best and the remaining gap to the oracle (0.2-0.7 houses) is skill, largest at unseen spread rates.

## 6. The fire revamp

Under the original rules a burning tile burned for about 100 steps (longer than an episode) and extinguished tiles could re-ignite after 3 steps, so a trained team re-lit about 100 tiles per three-fire episode and random movement saved almost no houses. A calibration grid (random, oracle, one trained model; no training) showed the burn-out rate sets the difficulty and the protection time sets re-ignition; a tile burning about 20 steps and staying protected 15 after being put out (like wetted fuel) gives a task random movement rarely solves and the oracle always does (4.18). Retrained on it, the scout fix and house-aware options that helped on the old fire did not help. **Meaning:** the old fire was harsh in an unrealistic way, and fixes tuned to it did not carry over; the conclusions that matter (stages 1-3) were re-run on the realistic fire and hold.

## 7. Message types: none, hand-coded, learned

The final comparison (4.21; 350k steps) trains IPPO, MAPPO with the global critic and QMIX with each message type, changing only what the agents observe: no messages (each scout keeps a private memory), hand-coded reports (the 3 remembered fire tiles nearest a scout), or learned symbols (each scout picks one of 16 meaningless symbols with every move).

- **Hand-coded reports help all three algorithms.** The gain is +13 to +39 points on multi-fire scenarios, significant on 6 to 8 of 8 scenarios. MAPPO gains most: three fires 57% -> 91%, and its extinguishers attend 47% of fires at once instead of 28%.
- **Learned symbols help none.** They stay within ±9 points of no messages for every algorithm and scenario, none significant.
- **The ranking depends on the channel.** Without messages MAPPO and QMIX tie, and both beat IPPO by 22 to 43 points. With hand-coded reports MAPPO leads. With learned symbols QMIX leads.
- **Why learned symbols fail.** A probe of the trained scouts finds that a symbol says mostly where its scout is (16-17% of that information) and little about where the nearest fire is (4-5%). Feeding the extinguishers another episode's symbols changes their moves but not their results, while the same swap costs hand-coded reports 24-26 points.
- **Attempts on MAPPO.**
  - Keeping each scout's last symbol, with its age and the scout's position when sent, raised containment by +11 to +14 points.
  - Ablations traced the whole gain to the position. With two symbols the score was the same; without the position, the score fell back to plain learned symbols. Letting a symbol point at part of the scout's view added nothing.
  - The position is given by the environment, not learned, and no other arm's actors see scout positions, so it was dropped. The final learned arm is plain 16 symbols.

**Meaning:** the value of communication here lies in *what* is said. Remembered fire locations are worth up to 39 points to MAPPO. Agents trained only on the team reward did not invent a code for them within this budget, matching known pitfalls of emergent communication: reward can improve without grounded messages (Kottur et al., 2017), so use has to be measured directly (Lowe et al., 2019).

## What did not work

Recurrent actors against jitter (4.7); a rebalanced curriculum (4.15); learned intent messages (4.14); a "stale compass" input for scouts (4.16); reward weighting toward fires near houses (4.17); a larger house-loss penalty (4.17-4.18: unstable alone, no gain with threat reports). Removed from the code; reproducible from commit 50d7ad3 where noted in the report notes. Also for QMIX (4.20), still in the code as study arms: scout search rewards in the team reward, and scouts that cannot stay still (−13 points on three fires each). For learned messages (4.21), still in the code as options: 5 instead of 16 symbols (no difference), held messages without the sender's position (no gain), two symbols and pointing (no gain over held messages with the position).
