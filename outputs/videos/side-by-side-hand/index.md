# Side by side: IPPO, MAPPO and QMIX (hand messages)

Panels, left to right: IPPO, MAPPO, QMIX. Each model is the best seed of its arm (`seed_ranking.md`): contained, averaged over every re-evaluation scenario.

- **IPPO**: `outputs/runs/350k/communication/ippo_hand_seed8` (73%)
- **MAPPO**: `outputs/runs/350k/communication/mappo_hand_seed11` (92%)
- **QMIX**: `outputs/runs/350k/communication/qmix_hand_seed8` (86%)

Every model plays the same 100 episodes per scenario (seeds 20000-20099), each on its own as in the re-evaluation; the panels are aligned step by step, and a finished episode holds its last frame. Trivial starts are dropped; the rest are grouped by which algorithms contained the fire, and the first episode of each group is filmed.

### 1@0.03

16 trivial starts dropped; of the other 84, contained by: all 82, mappo 1, mappo+qmix 1.

- all: episode 20001 -> `1@0.03/all_seed20001.gif`
- mappo: episode 20010 -> `1@0.03/mappo_seed20010.gif`
- mappo+qmix: episode 20047 -> `1@0.03/mappo+qmix_seed20047.gif`

### 2@0.05

32 trivial starts dropped; of the other 68, contained by: all 58, mappo+qmix 10.

- all: episode 20004 -> `2@0.05/all_seed20004.gif`
- mappo+qmix: episode 20002 -> `2@0.05/mappo+qmix_seed20002.gif`

### 3@0.06

48 trivial starts dropped; of the other 52, contained by: all 27, mappo+qmix 14, ippo+mappo 7, mappo 2, ippo+qmix 1, qmix 1.

- all: episode 20004 -> `3@0.06/all_seed20004.gif`
- mappo+qmix: episode 20010 -> `3@0.06/mappo+qmix_seed20010.gif`
- ippo+mappo: episode 20006 -> `3@0.06/ippo+mappo_seed20006.gif`
- mappo: episode 20013 -> `3@0.06/mappo_seed20013.gif`
- ippo+qmix: episode 20016 -> `3@0.06/ippo+qmix_seed20016.gif`
- qmix: episode 20038 -> `3@0.06/qmix_seed20038.gif`

### random@0.08

21 trivial starts dropped; of the other 79, contained by: all 49, mappo+qmix 19, mappo 4, ippo+mappo 4, ippo+qmix 3.

- all: episode 20006 -> `random@0.08/all_seed20006.gif`
- mappo+qmix: episode 20003 -> `random@0.08/mappo+qmix_seed20003.gif`
- mappo: episode 20000 -> `random@0.08/mappo_seed20000.gif`
- ippo+mappo: episode 20026 -> `random@0.08/ippo+mappo_seed20026.gif`
- ippo+qmix: episode 20055 -> `random@0.08/ippo+qmix_seed20055.gif`

### 2@0.08

32 trivial starts dropped; of the other 68, contained by: mappo+qmix 22, all 21, ippo+mappo 7, qmix 6, mappo 5, ippo+qmix 4, none 3.

- mappo+qmix: episode 20004 -> `2@0.08/mappo+qmix_seed20004.gif`
- all: episode 20006 -> `2@0.08/all_seed20006.gif`
- ippo+mappo: episode 20014 -> `2@0.08/ippo+mappo_seed20014.gif`
- qmix: episode 20029 -> `2@0.08/qmix_seed20029.gif`
- mappo: episode 20005 -> `2@0.08/mappo_seed20005.gif`
- ippo+qmix: episode 20002 -> `2@0.08/ippo+qmix_seed20002.gif`
- none: episode 20034 -> `2@0.08/none_seed20034.gif`

### 3@0.08

48 trivial starts dropped; of the other 52, contained by: mappo+qmix 15, all 13, mappo 9, none 7, qmix 5, ippo+qmix 2, ippo+mappo 1.

- mappo+qmix: episode 20010 -> `3@0.08/mappo+qmix_seed20010.gif`
- all: episode 20007 -> `3@0.08/all_seed20007.gif`
- mappo: episode 20004 -> `3@0.08/mappo_seed20004.gif`
- none: episode 20013 -> `3@0.08/none_seed20013.gif`
- qmix: episode 20006 -> `3@0.08/qmix_seed20006.gif`
- ippo+qmix: episode 20040 -> `3@0.08/ippo+qmix_seed20040.gif`
- ippo+mappo: episode 20052 -> `3@0.08/ippo+mappo_seed20052.gif`

### random@0.1

21 trivial starts dropped; of the other 79, contained by: all 39, mappo+qmix 20, ippo+mappo 9, mappo 3, none 3, ippo+qmix 3, qmix 2.

- all: episode 20000 -> `random@0.1/all_seed20000.gif`
- mappo+qmix: episode 20003 -> `random@0.1/mappo+qmix_seed20003.gif`
- ippo+mappo: episode 20018 -> `random@0.1/ippo+mappo_seed20018.gif`
- mappo: episode 20021 -> `random@0.1/mappo_seed20021.gif`
- none: episode 20023 -> `random@0.1/none_seed20023.gif`
- ippo+qmix: episode 20026 -> `random@0.1/ippo+qmix_seed20026.gif`
- qmix: episode 20007 -> `random@0.1/qmix_seed20007.gif`

### random3@0.06

44 trivial starts dropped; of the other 56, contained by: all 29, mappo+qmix 11, ippo+mappo 6, mappo 4, ippo 3, none 1, qmix 1, ippo+qmix 1.

- all: episode 20003 -> `random3@0.06/all_seed20003.gif`
- mappo+qmix: episode 20010 -> `random3@0.06/mappo+qmix_seed20010.gif`
- ippo+mappo: episode 20006 -> `random3@0.06/ippo+mappo_seed20006.gif`
- mappo: episode 20000 -> `random3@0.06/mappo_seed20000.gif`
- ippo: episode 20035 -> `random3@0.06/ippo_seed20035.gif`
- none: episode 20013 -> `random3@0.06/none_seed20013.gif`
- qmix: episode 20022 -> `random3@0.06/qmix_seed20022.gif`
- ippo+qmix: episode 20050 -> `random3@0.06/ippo+qmix_seed20050.gif`
