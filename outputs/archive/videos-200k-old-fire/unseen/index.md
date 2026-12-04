# GIFs: best IPPO vs best MAPPO on the unseen scenarios

Unseen scenarios: 2@0.08, 3@0.08, random@0.1 (spread rates never trained on).

## Models

Best = the single model (any arm and seed) with the highest mean contained fraction over the unseen scenarios in the 100-episode re-evaluation. Its arm's mean over seeds is shown too, since one seed can be far from typical.

- **IPPO**: `outputs/runs/200k/ippo-cluster-study/ippo_memory_seed8`: 42% unseen contained; arm `ippo_memory` averages 18% over 5 seeds.
- **MAPPO**: `outputs/runs/200k/cluster-study/memory_critic_seed11`: 53% unseen contained; arm `memory_critic` averages 40% over 5 seeds.

## Episodes

Both models play the same 100 episodes per scenario (seeds 20000-20099). Trivial starts (an extinguisher within 2 tiles of a fire) are dropped; the rest are grouped by outcome, and the first episode of each group is filmed with both models. Counts show how common each outcome is.

### 2@0.08
32 trivial starts dropped; of the other 68: both 16, mappo only 14, ippo only 5, neither 33.
- both: episode 20001 -> `2@0.08/both_seed20001_*.gif`
- mappo only: episode 20003 -> `2@0.08/mappo_only_seed20003_*.gif`
- ippo only: episode 20002 -> `2@0.08/ippo_only_seed20002_*.gif`
- neither: episode 20004 -> `2@0.08/neither_seed20004_*.gif`

### 3@0.08
49 trivial starts dropped; of the other 51: both 2, mappo only 7, ippo only 1, neither 41.
- both: episode 20041 -> `3@0.08/both_seed20041_*.gif`
- mappo only: episode 20025 -> `3@0.08/mappo_only_seed20025_*.gif`
- ippo only: episode 20076 -> `3@0.08/ippo_only_seed20076_*.gif`
- neither: episode 20003 -> `3@0.08/neither_seed20003_*.gif`

### random@0.1
20 trivial starts dropped; of the other 80: both 28, mappo only 19, ippo only 7, neither 26.
- both: episode 20001 -> `random@0.1/both_seed20001_*.gif`
- mappo only: episode 20003 -> `random@0.1/mappo_only_seed20003_*.gif`
- ippo only: episode 20010 -> `random@0.1/ippo_only_seed20010_*.gif`
- neither: episode 20007 -> `random@0.1/neither_seed20007_*.gif`

