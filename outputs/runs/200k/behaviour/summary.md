# Behaviour: 50 episodes per scenario from seed 20000

Studies: cluster-study, ippo-cluster-study. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.

## Scouts

### Idle

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 37 ± 19% | 37 ± 22% | 36 ± 19% | 34 ± 18% | 37 ± 20% |
| memory (n=5) | 36 ± 11% | 35 ± 7% | 37 ± 12% | 35 ± 12% | 37 ± 13% |
| nearest (n=5) | 28 ± 12% | 27 ± 12% | 26 ± 12% | 24 ± 14% | 29 ± 13% |
| view_critic (n=5) | 38 ± 17% | 38 ± 18% | 41 ± 19% | 42 ± 20% | 39 ± 21% |
| view (n=5) | 32 ± 14% | 31 ± 14% | 29 ± 15% | 30 ± 17% | 31 ± 14% |
| ippo_memory (n=5) | 43 ± 22% | 43 ± 19% | 43 ± 17% | 46 ± 14% | 44 ± 21% |
| ippo_nearest (n=5) | 32 ± 19% | 36 ± 17% | 37 ± 19% | 37 ± 19% | 34 ± 19% |
| random (reference) (n=1) | 21% | 21% | 21% | 21% | 21% |
| oracle (reference) (n=1) | 100% | 100% | 100% | 100% | 100% |
| greedy scout (reference) (n=1) | 37% | 46% | 47% | 50% | 45% |

### Next to the wall

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 40 ± 10% | 46 ± 5% | 50 ± 3% | 52 ± 3% | 48 ± 6% |
| memory (n=5) | 47 ± 19% | 47 ± 19% | 52 ± 19% | 53 ± 16% | 47 ± 22% |
| nearest (n=5) | 63 ± 6% | 63 ± 6% | 62 ± 9% | 63 ± 8% | 66 ± 3% |
| view_critic (n=5) | 34 ± 13% | 37 ± 13% | 42 ± 11% | 44 ± 12% | 37 ± 16% |
| view (n=5) | 48 ± 14% | 55 ± 14% | 57 ± 16% | 62 ± 15% | 52 ± 13% |
| ippo_memory (n=5) | 63 ± 14% | 64 ± 11% | 62 ± 11% | 67 ± 8% | 62 ± 13% |
| ippo_nearest (n=5) | 72 ± 15% | 71 ± 14% | 72 ± 16% | 72 ± 16% | 71 ± 15% |
| random (reference) (n=1) | 17% | 17% | 17% | 17% | 18% |
| oracle (reference) (n=1) | 26% | 25% | 27% | 25% | 24% |
| greedy scout (reference) (n=1) | 4% | 3% | 3% | 1% | 2% |

### Stale cells re-scanned per scout step

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 1.2 ± 0.3 | 1.0 ± 0.3 | 0.9 ± 0.2 | 0.9 ± 0.3 | 0.9 ± 0.3 |
| memory (n=5) | 0.9 ± 0.3 | 0.8 ± 0.2 | 0.9 ± 0.2 | 0.8 ± 0.1 | 0.7 ± 0.2 |
| nearest (n=5) | 1.0 ± 0.3 | 0.9 ± 0.1 | 0.9 ± 0.1 | 0.9 ± 0.1 | 0.9 ± 0.1 |
| view_critic (n=5) | 1.0 ± 0.2 | 0.9 ± 0.2 | 0.9 ± 0.2 | 0.9 ± 0.2 | 0.9 ± 0.2 |
| view (n=5) | 0.9 ± 0.1 | 0.8 ± 0.1 | 0.8 ± 0.1 | 0.8 ± 0.1 | 0.8 ± 0.1 |
| ippo_memory (n=5) | 0.8 ± 0.4 | 0.8 ± 0.3 | 0.8 ± 0.3 | 0.8 ± 0.2 | 0.8 ± 0.2 |
| ippo_nearest (n=5) | 0.7 ± 0.3 | 0.7 ± 0.3 | 0.7 ± 0.3 | 0.7 ± 0.3 | 0.6 ± 0.3 |
| random (reference) (n=1) | 0.7 | 0.7 | 0.7 | 0.7 | 0.7 |
| oracle (reference) (n=1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| greedy scout (reference) (n=1) | 3.6 | 3.0 | 2.8 | 2.6 | 2.9 |

### Stale cells

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 124 ± 14 | 123 ± 21 | 121 ± 20 | 119 ± 16 | 123 ± 19 |
| memory (n=5) | 141 ± 17 | 132 ± 20 | 131 ± 16 | 129 ± 14 | 137 ± 24 |
| nearest (n=5) | 141 ± 11 | 132 ± 7 | 128 ± 6 | 125 ± 6 | 139 ± 8 |
| view_critic (n=5) | 127 ± 12 | 121 ± 10 | 119 ± 11 | 121 ± 9 | 121 ± 14 |
| view (n=5) | 135 ± 12 | 134 ± 4 | 129 ± 6 | 133 ± 4 | 136 ± 8 |
| ippo_memory (n=5) | 155 ± 29 | 149 ± 25 | 147 ± 26 | 149 ± 24 | 153 ± 29 |
| ippo_nearest (n=5) | 155 ± 18 | 151 ± 18 | 146 ± 15 | 143 ± 16 | 155 ± 17 |
| random (reference) (n=1) | 126 | 125 | 125 | 125 | 125 |
| oracle (reference) (n=1) | 165 | 163 | 166 | 161 | 162 |
| greedy scout (reference) (n=1) | 83 | 75 | 70 | 65 | 71 |

### Burning cells not in memory

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 37 ± 3% | 38 ± 2% | 39 ± 2% | 40 ± 3% | 43 ± 2% |
| memory (n=5) | 41 ± 6% | 45 ± 5% | 42 ± 5% | 43 ± 5% | 49 ± 7% |
| nearest (n=5) | 48 ± 5% | 46 ± 3% | 45 ± 4% | 43 ± 2% | 50 ± 4% |
| view_critic (n=5) | 38 ± 5% | 39 ± 3% | 41 ± 4% | 41 ± 3% | 44 ± 2% |
| view (n=5) | 44 ± 6% | 45 ± 2% | 44 ± 4% | 44 ± 4% | 49 ± 2% |
| ippo_memory (n=5) | 47 ± 15% | 48 ± 8% | 44 ± 10% | 45 ± 7% | 51 ± 9% |
| ippo_nearest (n=5) | 51 ± 7% | 51 ± 7% | 50 ± 7% | 50 ± 7% | 51 ± 6% |
| random (reference) (n=1) | 34% | 34% | 35% | 34% | 38% |
| oracle (reference) (n=1) | 34% | 35% | 33% | 38% | 38% |
| greedy scout (reference) (n=1) | 14% | 19% | 20% | 19% | 24% |

### Reports of burnt-out fire

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 1 ± 1% |
| memory (n=5) | 0 ± 1% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| view_critic (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| view (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| ippo_memory (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |

## Extinguishers

### Fire clusters attended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 38 ± 2% | 36 ± 3% | 34 ± 2% | 30 ± 2% | 31 ± 1% |
| memory (n=5) | 34 ± 3% | 32 ± 2% | 31 ± 3% | 28 ± 1% | 29 ± 2% |
| nearest (n=5) | 27 ± 2% | 27 ± 2% | 26 ± 2% | 25 ± 2% | 23 ± 2% |
| view_critic (n=5) | 36 ± 2% | 34 ± 2% | 32 ± 2% | 29 ± 2% | 30 ± 1% |
| view (n=5) | 31 ± 5% | 28 ± 4% | 28 ± 3% | 25 ± 2% | 25 ± 3% |
| ippo_memory (n=5) | 23 ± 12% | 22 ± 8% | 21 ± 8% | 21 ± 6% | 20 ± 7% |
| ippo_nearest (n=5) | 24 ± 5% | 25 ± 5% | 23 ± 4% | 23 ± 4% | 23 ± 4% |
| random (reference) (n=1) | 14% | 16% | 15% | 16% | 15% |
| oracle (reference) (n=1) | 41% | 48% | 46% | 51% | 44% |
| greedy scout (reference) (n=1) | 40% | 49% | 47% | 50% | 46% |

### Doubled up while a cluster is unattended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 9 ± 1% | 10 ± 1% | 11 ± 2% | 11 ± 1% | 8 ± 1% |
| memory (n=5) | 9 ± 1% | 10 ± 3% | 10 ± 3% | 10 ± 2% | 9 ± 2% |
| nearest (n=5) | 6 ± 1% | 6 ± 2% | 7 ± 1% | 7 ± 1% | 5 ± 1% |
| view_critic (n=5) | 7 ± 2% | 9 ± 1% | 10 ± 1% | 10 ± 1% | 8 ± 1% |
| view (n=5) | 7 ± 1% | 7 ± 1% | 8 ± 1% | 8 ± 1% | 6 ± 1% |
| ippo_memory (n=5) | 5 ± 3% | 6 ± 3% | 5 ± 3% | 6 ± 3% | 6 ± 2% |
| ippo_nearest (n=5) | 4 ± 2% | 6 ± 2% | 5 ± 2% | 7 ± 2% | 5 ± 1% |
| random (reference) (n=1) | 5% | 7% | 6% | 7% | 6% |
| oracle (reference) (n=1) | 11% | 17% | 19% | 18% | 12% |
| greedy scout (reference) (n=1) | 13% | 20% | 16% | 17% | 11% |

### Away from every cluster (unattended steps)

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 62 ± 3% | 44 ± 4% | 32 ± 2% | 29 ± 1% | 51 ± 3% |
| memory (n=5) | 60 ± 2% | 46 ± 1% | 34 ± 1% | 31 ± 2% | 53 ± 2% |
| nearest (n=5) | 61 ± 1% | 47 ± 3% | 38 ± 2% | 34 ± 2% | 56 ± 2% |
| view_critic (n=5) | 63 ± 4% | 46 ± 3% | 34 ± 2% | 30 ± 1% | 52 ± 3% |
| view (n=5) | 61 ± 2% | 48 ± 1% | 36 ± 2% | 34 ± 2% | 54 ± 3% |
| ippo_memory (n=5) | 62 ± 3% | 48 ± 1% | 42 ± 6% | 36 ± 3% | 54 ± 2% |
| ippo_nearest (n=5) | 65 ± 4% | 53 ± 2% | 43 ± 4% | 40 ± 3% | 59 ± 3% |
| random (reference) (n=1) | 60% | 45% | 42% | 36% | 53% |
| oracle (reference) (n=1) | 76% | 59% | 50% | 47% | 69% |
| greedy scout (reference) (n=1) | 75% | 59% | 48% | 47% | 69% |

### Back-and-forth

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 17 ± 6% | 16 ± 3% | 13 ± 3% | 13 ± 2% | 19 ± 3% |
| memory (n=5) | 18 ± 7% | 19 ± 5% | 14 ± 3% | 15 ± 3% | 23 ± 5% |
| nearest (n=5) | 22 ± 4% | 21 ± 3% | 16 ± 3% | 16 ± 4% | 27 ± 4% |
| view_critic (n=5) | 15 ± 6% | 12 ± 3% | 10 ± 3% | 9 ± 3% | 15 ± 5% |
| view (n=5) | 22 ± 6% | 20 ± 5% | 17 ± 7% | 17 ± 7% | 23 ± 7% |
| ippo_memory (n=5) | 33 ± 11% | 31 ± 11% | 29 ± 11% | 29 ± 13% | 33 ± 11% |
| ippo_nearest (n=5) | 27 ± 9% | 25 ± 6% | 18 ± 7% | 18 ± 6% | 29 ± 6% |
| random (reference) (n=1) | 16% | 16% | 16% | 16% | 16% |
| oracle (reference) (n=1) | 1% | 1% | 1% | 2% | 2% |
| greedy scout (reference) (n=1) | 1% | 1% | 1% | 1% | 2% |

## Houses

### Houses lost, fire started within 1 tile

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 8 ± 3% | 26 ± 14% | 38 ± 7% | 50 ± 8% | 20 ± 15% |
| memory (n=5) | 12 ± 4% | 31 ± 11% | 46 ± 15% | 60 ± 13% | 36 ± 22% |
| nearest (n=5) | 27 ± 7% | 54 ± 12% | 69 ± 9% | 80 ± 6% | 44 ± 31% |
| view_critic (n=5) | 10 ± 10% | 32 ± 13% | 51 ± 16% | 62 ± 7% | 36 ± 27% |
| view (n=5) | 25 ± 10% | 46 ± 13% | 64 ± 8% | 72 ± 13% | 42 ± 18% |
| ippo_memory (n=5) | 50 ± 39% | 68 ± 34% | 76 ± 25% | 78 ± 24% | 65 ± 40% |
| ippo_nearest (n=5) | 40 ± 22% | 62 ± 23% | 70 ± 17% | 76 ± 20% | 56 ± 24% |
| random (reference) (n=1) | 82% | 86% | 90% | 90% | 100% |
| oracle (reference) (n=1) | 0% | 0% | 4% | 4% | 0% |
| greedy scout (reference) (n=1) | 0% | 0% | 2% | 8% | 0% |

### Houses lost, fire started 2-3 tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 6 ± 2% | 32 ± 9% | 39 ± 6% | 55 ± 8% | 26 ± 11% |
| memory (n=5) | 17 ± 15% | 37 ± 12% | 56 ± 16% | 65 ± 11% | 35 ± 15% |
| nearest (n=5) | 19 ± 3% | 47 ± 11% | 64 ± 9% | 72 ± 3% | 49 ± 16% |
| view_critic (n=5) | 12 ± 10% | 28 ± 14% | 52 ± 21% | 61 ± 14% | 38 ± 16% |
| view (n=5) | 18 ± 10% | 41 ± 14% | 55 ± 15% | 71 ± 6% | 42 ± 9% |
| ippo_memory (n=5) | 47 ± 39% | 65 ± 33% | 72 ± 30% | 82 ± 20% | 70 ± 27% |
| ippo_nearest (n=5) | 36 ± 15% | 53 ± 21% | 61 ± 11% | 69 ± 19% | 53 ± 18% |
| random (reference) (n=1) | 86% | 85% | 98% | 94% | 78% |
| oracle (reference) (n=1) | 0% | 1% | 6% | 8% | 0% |
| greedy scout (reference) (n=1) | 0% | 1% | 0% | 7% | 0% |

### Houses lost, fire started 4+ tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 6 ± 4% | - | 46 ± 12% | - | 24 ± 8% |
| memory (n=5) | 10 ± 6% | - | 49 ± 11% | - | 35 ± 9% |
| nearest (n=5) | 20 ± 9% | - | 63 ± 16% | - | 48 ± 14% |
| view_critic (n=5) | 11 ± 10% | - | 48 ± 14% | - | 30 ± 14% |
| view (n=5) | 16 ± 10% | - | 60 ± 11% | - | 45 ± 11% |
| ippo_memory (n=5) | 44 ± 36% | - | 78 ± 22% | - | 65 ± 29% |
| ippo_nearest (n=5) | 31 ± 24% | - | 61 ± 20% | - | 49 ± 14% |
| random (reference) (n=1) | 74% | - | 82% | - | 83% |
| oracle (reference) (n=1) | 0% | - | 2% | - | 0% |
| greedy scout (reference) (n=1) | 0% | - | 6% | - | 0% |
