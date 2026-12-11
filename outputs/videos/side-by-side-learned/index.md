# Side by side: IPPO, MAPPO and QMIX (learned messages)

Panels, left to right: IPPO, MAPPO, QMIX. Each model is the best seed of its arm (`seed_ranking.md`): contained, averaged over every re-evaluation scenario.

- **IPPO**: `outputs/runs/350k/communication/ippo_learned_seed7` (41%)
- **MAPPO**: `outputs/runs/350k/communication/mappo_learned_seed8` (60%)
- **QMIX**: `outputs/runs/350k/communication/qmix_learned_seed11` (77%)

Every model plays the same 100 episodes per scenario (seeds 20000-20099), each on its own as in the re-evaluation; the panels are aligned step by step, and a finished episode holds its last frame. Trivial starts are dropped; the rest are grouped by which algorithms contained the fire, and the first episode of each group is filmed.

### 3@0.06

48 trivial starts dropped; of the other 52, contained by: qmix 14, none 11, mappo+qmix 10, all 10, ippo 2, ippo+qmix 2, mappo 2, ippo+mappo 1.

- qmix: episode 20006 -> `3@0.06/qmix_seed20006.gif`
- none: episode 20004 -> `3@0.06/none_seed20004.gif`
- mappo+qmix: episode 20007 -> `3@0.06/mappo+qmix_seed20007.gif`
- all: episode 20027 -> `3@0.06/all_seed20027.gif`
- ippo: episode 20032 -> `3@0.06/ippo_seed20032.gif`
- ippo+qmix: episode 20038 -> `3@0.06/ippo+qmix_seed20038.gif`
- mappo: episode 20057 -> `3@0.06/mappo_seed20057.gif`
- ippo+mappo: episode 20095 -> `3@0.06/ippo+mappo_seed20095.gif`
