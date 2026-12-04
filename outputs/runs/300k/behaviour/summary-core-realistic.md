# Behaviour: 50 episodes per scenario from seed 20000

Studies: 300k/core-realistic. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.

## Scouts

### Idle

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 44 ± 18% | 45 ± 21% | 44 ± 19% | 43 ± 21% | 45 ± 20% |
| ippo_nearest (n=5) | 35 ± 12% | 36 ± 15% | 33 ± 14% | 33 ± 15% | 36 ± 15% |
| memory_critic (n=5) | 14 ± 9% | 16 ± 11% | 16 ± 12% | 17 ± 10% | 15 ± 10% |
| memory (n=5) | 40 ± 21% | 39 ± 24% | 39 ± 24% | 40 ± 24% | 39 ± 24% |
| memory_tiles (n=5) | 26 ± 10% | 31 ± 13% | 33 ± 9% | 34 ± 11% | 31 ± 10% |
| nearest (n=5) | 50 ± 32% | 52 ± 31% | 53 ± 32% | 54 ± 32% | 50 ± 34% |
| qmix_buffer (n=5) | 25 ± 10% | 24 ± 9% | 30 ± 14% | 29 ± 14% | 27 ± 11% |
| qmix_clear (n=5) | 29 ± 16% | 32 ± 18% | 30 ± 18% | 32 ± 17% | 30 ± 18% |
| qmix_epsilon (n=5) | 28 ± 11% | 28 ± 13% | 27 ± 13% | 27 ± 14% | 27 ± 13% |
| qmix_ff (n=5) | 43 ± 18% | 43 ± 19% | 45 ± 19% | 44 ± 17% | 46 ± 19% |
| qmix (n=5) | 28 ± 21% | 30 ± 22% | 33 ± 19% | 32 ± 21% | 29 ± 23% |
| qmix_target (n=5) | 41 ± 21% | 42 ± 22% | 40 ± 23% | 42 ± 23% | 42 ± 18% |
| random (reference) (n=1) | 21% | 21% | 21% | 21% | 21% |
| oracle (reference) (n=1) | 100% | 100% | 100% | 100% | 100% |
| greedy scout (reference) (n=1) | 36% | 42% | 44% | 46% | 40% |

### Next to the wall

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 59 ± 17% | 59 ± 18% | 57 ± 16% | 60 ± 19% | 58 ± 19% |
| ippo_nearest (n=5) | 66 ± 2% | 66 ± 3% | 67 ± 6% | 69 ± 7% | 68 ± 5% |
| memory_critic (n=5) | 23 ± 5% | 23 ± 5% | 25 ± 3% | 25 ± 2% | 22 ± 3% |
| memory (n=5) | 58 ± 16% | 58 ± 15% | 59 ± 18% | 59 ± 16% | 56 ± 13% |
| memory_tiles (n=5) | 21 ± 7% | 21 ± 6% | 21 ± 8% | 22 ± 10% | 19 ± 8% |
| nearest (n=5) | 43 ± 14% | 42 ± 13% | 42 ± 11% | 41 ± 11% | 43 ± 14% |
| qmix_buffer (n=5) | 65 ± 11% | 66 ± 11% | 67 ± 15% | 68 ± 14% | 64 ± 12% |
| qmix_clear (n=5) | 46 ± 16% | 46 ± 19% | 46 ± 16% | 49 ± 15% | 45 ± 14% |
| qmix_epsilon (n=5) | 74 ± 9% | 74 ± 10% | 74 ± 11% | 75 ± 9% | 72 ± 11% |
| qmix_ff (n=5) | 38 ± 10% | 40 ± 8% | 43 ± 14% | 44 ± 13% | 39 ± 13% |
| qmix (n=5) | 54 ± 16% | 58 ± 16% | 61 ± 15% | 58 ± 15% | 57 ± 15% |
| qmix_target (n=5) | 61 ± 18% | 61 ± 18% | 62 ± 18% | 62 ± 19% | 61 ± 16% |
| random (reference) (n=1) | 17% | 17% | 17% | 17% | 17% |
| oracle (reference) (n=1) | 28% | 23% | 25% | 24% | 27% |
| greedy scout (reference) (n=1) | 4% | 3% | 3% | 2% | 2% |

### Stale cells re-scanned per scout step

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 0.7 ± 0.1 | 0.6 ± 0.1 | 0.6 ± 0.1 | 0.6 ± 0.1 | 0.6 ± 0.1 |
| ippo_nearest (n=5) | 0.7 ± 0.1 | 0.7 ± 0.2 | 0.7 ± 0.2 | 0.7 ± 0.2 | 0.7 ± 0.2 |
| memory_critic (n=5) | 1.8 ± 0.3 | 1.4 ± 0.3 | 1.4 ± 0.2 | 1.2 ± 0.2 | 1.4 ± 0.2 |
| memory (n=5) | 0.8 ± 0.2 | 0.7 ± 0.2 | 0.7 ± 0.1 | 0.6 ± 0.2 | 0.7 ± 0.1 |
| memory_tiles (n=5) | 1.8 ± 0.3 | 1.4 ± 0.2 | 1.2 ± 0.1 | 1.1 ± 0.1 | 1.3 ± 0.1 |
| nearest (n=5) | 0.7 ± 0.2 | 0.7 ± 0.2 | 0.7 ± 0.1 | 0.7 ± 0.2 | 0.7 ± 0.1 |
| qmix_buffer (n=5) | 0.5 ± 0.2 | 0.5 ± 0.1 | 0.5 ± 0.1 | 0.5 ± 0.1 | 0.5 ± 0.2 |
| qmix_clear (n=5) | 0.7 ± 0.0 | 0.6 ± 0.1 | 0.7 ± 0.1 | 0.6 ± 0.1 | 0.7 ± 0.1 |
| qmix_epsilon (n=5) | 0.4 ± 0.1 | 0.3 ± 0.1 | 0.4 ± 0.1 | 0.4 ± 0.1 | 0.3 ± 0.1 |
| qmix_ff (n=5) | 0.7 ± 0.1 | 0.6 ± 0.1 | 0.6 ± 0.1 | 0.6 ± 0.1 | 0.6 ± 0.1 |
| qmix (n=5) | 0.8 ± 0.3 | 0.6 ± 0.2 | 0.6 ± 0.2 | 0.5 ± 0.2 | 0.6 ± 0.2 |
| qmix_target (n=5) | 0.5 ± 0.2 | 0.5 ± 0.1 | 0.5 ± 0.1 | 0.5 ± 0.1 | 0.5 ± 0.1 |
| random (reference) (n=1) | 0.8 | 0.7 | 0.7 | 0.7 | 0.7 |
| oracle (reference) (n=1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| greedy scout (reference) (n=1) | 3.8 | 3.2 | 3.1 | 3.0 | 3.3 |

### Stale cells

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 162 ± 14 | 161 ± 14 | 158 ± 16 | 159 ± 16 | 160 ± 13 |
| ippo_nearest (n=5) | 171 ± 2 | 170 ± 6 | 166 ± 7 | 166 ± 12 | 172 ± 5 |
| memory_critic (n=5) | 108 ± 8 | 107 ± 14 | 106 ± 11 | 105 ± 14 | 104 ± 12 |
| memory (n=5) | 161 ± 10 | 161 ± 11 | 158 ± 14 | 161 ± 16 | 157 ± 11 |
| memory_tiles (n=5) | 112 ± 6 | 113 ± 6 | 114 ± 7 | 112 ± 5 | 113 ± 9 |
| nearest (n=5) | 159 ± 24 | 157 ± 17 | 154 ± 15 | 153 ± 14 | 153 ± 20 |
| qmix_buffer (n=5) | 197 ± 15 | 194 ± 15 | 191 ± 16 | 190 ± 15 | 193 ± 14 |
| qmix_clear (n=5) | 171 ± 10 | 168 ± 11 | 165 ± 10 | 166 ± 8 | 170 ± 10 |
| qmix_epsilon (n=5) | 220 ± 10 | 221 ± 12 | 219 ± 11 | 219 ± 9 | 219 ± 12 |
| qmix_ff (n=5) | 161 ± 14 | 161 ± 9 | 159 ± 15 | 161 ± 10 | 161 ± 16 |
| qmix (n=5) | 166 ± 21 | 171 ± 19 | 168 ± 18 | 169 ± 18 | 168 ± 17 |
| qmix_target (n=5) | 192 ± 26 | 190 ± 27 | 186 ± 29 | 189 ± 28 | 191 ± 23 |
| random (reference) (n=1) | 128 | 128 | 127 | 126 | 128 |
| oracle (reference) (n=1) | 167 | 163 | 161 | 159 | 164 |
| greedy scout (reference) (n=1) | 87 | 79 | 80 | 77 | 76 |

### Burning cells not in memory

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 52 ± 8% | 54 ± 9% | 53 ± 7% | 54 ± 7% | 57 ± 5% |
| ippo_nearest (n=5) | 60 ± 9% | 61 ± 2% | 57 ± 5% | 58 ± 4% | 57 ± 4% |
| memory_critic (n=5) | 28 ± 5% | 35 ± 4% | 38 ± 2% | 40 ± 4% | 44 ± 5% |
| memory (n=5) | 52 ± 4% | 55 ± 4% | 53 ± 6% | 56 ± 6% | 55 ± 3% |
| memory_tiles (n=5) | 34 ± 8% | 37 ± 6% | 42 ± 6% | 44 ± 3% | 50 ± 3% |
| nearest (n=5) | 49 ± 11% | 51 ± 6% | 52 ± 6% | 52 ± 7% | 52 ± 5% |
| qmix_buffer (n=5) | 65 ± 11% | 65 ± 6% | 64 ± 7% | 64 ± 4% | 65 ± 10% |
| qmix_clear (n=5) | 52 ± 9% | 54 ± 6% | 54 ± 6% | 56 ± 4% | 62 ± 5% |
| qmix_epsilon (n=5) | 74 ± 6% | 71 ± 6% | 69 ± 3% | 68 ± 3% | 70 ± 4% |
| qmix_ff (n=5) | 56 ± 12% | 54 ± 6% | 54 ± 8% | 54 ± 5% | 59 ± 12% |
| qmix (n=5) | 59 ± 10% | 59 ± 6% | 59 ± 12% | 62 ± 9% | 65 ± 6% |
| qmix_target (n=5) | 66 ± 9% | 63 ± 8% | 63 ± 9% | 64 ± 9% | 62 ± 6% |
| random (reference) (n=1) | 41% | 47% | 44% | 45% | 41% |
| oracle (reference) (n=1) | 42% | 40% | 34% | 36% | 42% |
| greedy scout (reference) (n=1) | 17% | 20% | 20% | 23% | 26% |

### Reports of burnt-out fire

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 8 ± 4% | 9 ± 3% | 9 ± 2% | 9 ± 3% | 11 ± 1% |
| memory_critic (n=5) | 1 ± 1% | 5 ± 1% | 5 ± 1% | 6 ± 1% | 8 ± 3% |
| memory (n=5) | 10 ± 4% | 9 ± 2% | 9 ± 2% | 9 ± 2% | 10 ± 1% |
| memory_tiles (n=5) | 1 ± 1% | 2 ± 2% | 3 ± 2% | 4 ± 1% | 5 ± 1% |
| qmix_buffer (n=5) | 13 ± 4% | 14 ± 3% | 12 ± 3% | 14 ± 3% | 14 ± 5% |
| qmix_clear (n=5) | 10 ± 4% | 11 ± 2% | 9 ± 2% | 11 ± 2% | 14 ± 3% |
| qmix_epsilon (n=5) | 18 ± 3% | 16 ± 2% | 13 ± 2% | 15 ± 3% | 17 ± 3% |
| qmix_ff (n=5) | 9 ± 3% | 10 ± 3% | 10 ± 2% | 11 ± 2% | 11 ± 2% |
| qmix (n=5) | 8 ± 4% | 10 ± 5% | 11 ± 3% | 10 ± 2% | 11 ± 3% |
| qmix_target (n=5) | 14 ± 5% | 13 ± 4% | 11 ± 3% | 12 ± 3% | 14 ± 2% |

## Extinguishers

### Fire clusters attended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 20 ± 6% | 20 ± 4% | 20 ± 3% | 20 ± 3% | 18 ± 4% |
| ippo_nearest (n=5) | 16 ± 5% | 16 ± 5% | 19 ± 5% | 17 ± 4% | 15 ± 2% |
| memory_critic (n=5) | 31 ± 6% | 32 ± 2% | 32 ± 3% | 30 ± 2% | 28 ± 2% |
| memory (n=5) | 22 ± 3% | 23 ± 3% | 23 ± 3% | 21 ± 1% | 23 ± 3% |
| memory_tiles (n=5) | 31 ± 2% | 34 ± 3% | 33 ± 8% | 29 ± 4% | 28 ± 3% |
| nearest (n=5) | 14 ± 5% | 16 ± 3% | 16 ± 4% | 16 ± 3% | 15 ± 3% |
| qmix_buffer (n=5) | 11 ± 6% | 13 ± 4% | 15 ± 4% | 15 ± 4% | 14 ± 4% |
| qmix_clear (n=5) | 16 ± 3% | 18 ± 2% | 19 ± 0% | 17 ± 2% | 15 ± 2% |
| qmix_epsilon (n=5) | 11 ± 3% | 12 ± 3% | 13 ± 3% | 15 ± 3% | 14 ± 3% |
| qmix_ff (n=5) | 16 ± 5% | 18 ± 2% | 19 ± 3% | 20 ± 2% | 16 ± 4% |
| qmix (n=5) | 20 ± 7% | 21 ± 6% | 23 ± 7% | 22 ± 5% | 17 ± 5% |
| qmix_target (n=5) | 14 ± 4% | 16 ± 2% | 18 ± 3% | 17 ± 3% | 15 ± 2% |
| random (reference) (n=1) | 11% | 12% | 13% | 13% | 13% |
| oracle (reference) (n=1) | 36% | 45% | 47% | 50% | 42% |
| greedy scout (reference) (n=1) | 36% | 42% | 47% | 50% | 41% |

### Doubled up while a cluster is unattended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 2 ± 1% | 3 ± 1% | 4 ± 1% | 4 ± 1% | 3 ± 2% |
| ippo_nearest (n=5) | 2 ± 1% | 2 ± 1% | 4 ± 1% | 4 ± 1% | 2 ± 1% |
| memory_critic (n=5) | 4 ± 1% | 7 ± 1% | 7 ± 1% | 6 ± 2% | 4 ± 1% |
| memory (n=5) | 3 ± 1% | 5 ± 1% | 4 ± 0% | 5 ± 1% | 4 ± 1% |
| memory_tiles (n=5) | 4 ± 1% | 7 ± 1% | 7 ± 3% | 8 ± 3% | 6 ± 2% |
| nearest (n=5) | 1 ± 1% | 1 ± 1% | 3 ± 1% | 3 ± 0% | 2 ± 1% |
| qmix_buffer (n=5) | 1 ± 2% | 2 ± 1% | 3 ± 2% | 4 ± 2% | 1 ± 0% |
| qmix_clear (n=5) | 2 ± 1% | 2 ± 1% | 3 ± 1% | 4 ± 1% | 2 ± 1% |
| qmix_epsilon (n=5) | 2 ± 1% | 4 ± 1% | 5 ± 1% | 5 ± 2% | 4 ± 2% |
| qmix_ff (n=5) | 2 ± 1% | 2 ± 0% | 4 ± 1% | 4 ± 1% | 2 ± 0% |
| qmix (n=5) | 2 ± 1% | 3 ± 1% | 5 ± 4% | 5 ± 1% | 3 ± 1% |
| qmix_target (n=5) | 2 ± 1% | 3 ± 1% | 4 ± 1% | 4 ± 1% | 2 ± 1% |
| random (reference) (n=1) | 2% | 2% | 4% | 4% | 2% |
| oracle (reference) (n=1) | 10% | 12% | 10% | 12% | 10% |
| greedy scout (reference) (n=1) | 10% | 12% | 14% | 13% | 9% |

### Away from every cluster (unattended steps)

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 84 ± 4% | 79 ± 2% | 73 ± 3% | 71 ± 3% | 81 ± 3% |
| ippo_nearest (n=5) | 88 ± 3% | 84 ± 2% | 76 ± 2% | 75 ± 2% | 85 ± 1% |
| memory_critic (n=5) | 82 ± 3% | 74 ± 2% | 72 ± 2% | 70 ± 1% | 79 ± 1% |
| memory (n=5) | 84 ± 2% | 79 ± 3% | 74 ± 2% | 72 ± 2% | 81 ± 3% |
| memory_tiles (n=5) | 81 ± 1% | 74 ± 2% | 70 ± 3% | 67 ± 2% | 77 ± 1% |
| nearest (n=5) | 89 ± 3% | 83 ± 3% | 78 ± 2% | 75 ± 2% | 85 ± 2% |
| qmix_buffer (n=5) | 89 ± 5% | 83 ± 4% | 75 ± 4% | 72 ± 5% | 85 ± 4% |
| qmix_clear (n=5) | 87 ± 1% | 83 ± 2% | 77 ± 3% | 74 ± 4% | 85 ± 2% |
| qmix_epsilon (n=5) | 86 ± 4% | 79 ± 6% | 68 ± 5% | 65 ± 7% | 78 ± 4% |
| qmix_ff (n=5) | 87 ± 3% | 84 ± 1% | 77 ± 3% | 74 ± 2% | 85 ± 2% |
| qmix (n=5) | 86 ± 4% | 82 ± 4% | 78 ± 6% | 76 ± 5% | 85 ± 4% |
| qmix_target (n=5) | 88 ± 4% | 81 ± 3% | 73 ± 5% | 72 ± 6% | 84 ± 3% |
| random (reference) (n=1) | 87% | 81% | 73% | 71% | 82% |
| oracle (reference) (n=1) | 76% | 69% | 70% | 64% | 71% |
| greedy scout (reference) (n=1) | 76% | 69% | 68% | 63% | 72% |

### Back-and-forth

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 31 ± 4% | 37 ± 4% | 33 ± 4% | 36 ± 4% | 37 ± 5% |
| ippo_nearest (n=5) | 20 ± 7% | 27 ± 10% | 24 ± 9% | 27 ± 12% | 27 ± 9% |
| memory_critic (n=5) | 10 ± 2% | 15 ± 2% | 13 ± 2% | 18 ± 1% | 16 ± 3% |
| memory (n=5) | 21 ± 7% | 26 ± 7% | 25 ± 6% | 27 ± 7% | 27 ± 8% |
| memory_tiles (n=5) | 9 ± 2% | 14 ± 4% | 14 ± 4% | 18 ± 5% | 16 ± 5% |
| nearest (n=5) | 29 ± 13% | 33 ± 13% | 30 ± 8% | 32 ± 8% | 34 ± 11% |
| qmix_buffer (n=5) | 18 ± 13% | 18 ± 13% | 15 ± 12% | 14 ± 11% | 17 ± 12% |
| qmix_clear (n=5) | 13 ± 10% | 14 ± 8% | 12 ± 9% | 13 ± 8% | 13 ± 9% |
| qmix_epsilon (n=5) | 3 ± 5% | 4 ± 7% | 6 ± 8% | 7 ± 11% | 5 ± 7% |
| qmix_ff (n=5) | 16 ± 9% | 19 ± 13% | 17 ± 12% | 19 ± 13% | 21 ± 14% |
| qmix (n=5) | 19 ± 6% | 23 ± 7% | 22 ± 7% | 24 ± 7% | 25 ± 5% |
| qmix_target (n=5) | 11 ± 14% | 15 ± 19% | 13 ± 17% | 15 ± 18% | 13 ± 16% |
| random (reference) (n=1) | 16% | 16% | 16% | 16% | 16% |
| oracle (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |
| greedy scout (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |

## Houses

### Houses lost, fire started 2-3 tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 13 ± 7% | 28 ± 9% | 45 ± 7% | 52 ± 13% | 38 ± 5% |
| ippo_nearest (n=5) | 19 ± 6% | 38 ± 17% | 46 ± 20% | 65 ± 15% | 49 ± 19% |
| memory_critic (n=5) | 7 ± 2% | 14 ± 4% | 21 ± 7% | 33 ± 9% | 19 ± 5% |
| memory (n=5) | 15 ± 8% | 32 ± 6% | 44 ± 10% | 59 ± 9% | 30 ± 10% |
| memory_tiles (n=5) | 4 ± 1% | 13 ± 5% | 26 ± 4% | 37 ± 5% | 26 ± 9% |
| nearest (n=5) | 23 ± 8% | 43 ± 9% | 59 ± 8% | 65 ± 11% | 38 ± 8% |
| qmix_buffer (n=5) | 28 ± 10% | 49 ± 18% | 66 ± 16% | 78 ± 12% | 44 ± 10% |
| qmix_clear (n=5) | 17 ± 7% | 31 ± 4% | 44 ± 10% | 55 ± 9% | 34 ± 6% |
| qmix_epsilon (n=5) | 43 ± 2% | 69 ± 4% | 80 ± 7% | 93 ± 3% | 70 ± 9% |
| qmix_ff (n=5) | 12 ± 9% | 20 ± 9% | 30 ± 9% | 45 ± 10% | 22 ± 5% |
| qmix (n=5) | 8 ± 7% | 17 ± 5% | 20 ± 6% | 31 ± 6% | 21 ± 3% |
| qmix_target (n=5) | 27 ± 13% | 43 ± 12% | 56 ± 11% | 70 ± 12% | 42 ± 11% |
| random (reference) (n=1) | 38% | 64% | 82% | 89% | 48% |
| oracle (reference) (n=1) | 0% | 1% | 4% | 5% | 4% |
| greedy scout (reference) (n=1) | 0% | 2% | 6% | 5% | 4% |

### Houses lost, fire started 4+ tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_memory (n=5) | 10 ± 5% | 26 ± 10% | 43 ± 10% | 51 ± 8% | 17 ± 7% |
| ippo_nearest (n=5) | 7 ± 5% | 28 ± 16% | 45 ± 17% | 49 ± 11% | 21 ± 6% |
| memory_critic (n=5) | 2 ± 2% | 6 ± 6% | 16 ± 3% | 19 ± 6% | 5 ± 1% |
| memory (n=5) | 4 ± 2% | 13 ± 9% | 34 ± 4% | 31 ± 18% | 11 ± 4% |
| memory_tiles (n=5) | 1 ± 2% | 8 ± 6% | 18 ± 12% | 28 ± 15% | 5 ± 3% |
| nearest (n=5) | 11 ± 6% | 30 ± 6% | 52 ± 10% | 55 ± 15% | 17 ± 7% |
| qmix_buffer (n=5) | 18 ± 8% | 40 ± 17% | 60 ± 12% | 62 ± 10% | 28 ± 7% |
| qmix_clear (n=5) | 6 ± 4% | 23 ± 11% | 36 ± 11% | 39 ± 18% | 12 ± 6% |
| qmix_epsilon (n=5) | 30 ± 3% | 60 ± 3% | 82 ± 3% | 82 ± 3% | 45 ± 4% |
| qmix_ff (n=5) | 6 ± 1% | 19 ± 9% | 32 ± 7% | 44 ± 7% | 9 ± 1% |
| qmix (n=5) | 5 ± 4% | 16 ± 14% | 20 ± 8% | 34 ± 19% | 9 ± 5% |
| qmix_target (n=5) | 12 ± 4% | 29 ± 11% | 52 ± 10% | 48 ± 17% | 23 ± 6% |
| random (reference) (n=1) | 27% | 54% | 73% | 76% | 33% |
| oracle (reference) (n=1) | 0% | 2% | 1% | 0% | 0% |
| greedy scout (reference) (n=1) | 0% | 2% | 1% | 0% | 0% |
