# Behaviour: 50 episodes per scenario from seed 20000

Studies: 300k/work-splitting. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.

## Scouts

### Idle

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 38 ± 18% | 40 ± 19% | 40 ± 18% | 39 ± 19% | 41 ± 18% |
| rebalanced (n=5) | 19 ± 10% | 21 ± 10% | 24 ± 8% | 25 ± 8% | 22 ± 9% |
| random (reference) (n=1) | 21% | 21% | 21% | 21% | 21% |
| oracle (reference) (n=1) | 100% | 100% | 100% | 100% | 100% |
| greedy scout (reference) (n=1) | 37% | 46% | 47% | 50% | 45% |

### Next to the wall

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 29 ± 12% | 32 ± 12% | 31 ± 11% | 33 ± 12% | 31 ± 13% |
| rebalanced (n=5) | 33 ± 8% | 35 ± 10% | 37 ± 9% | 38 ± 12% | 36 ± 9% |
| random (reference) (n=1) | 17% | 17% | 17% | 17% | 18% |
| oracle (reference) (n=1) | 26% | 25% | 27% | 25% | 24% |
| greedy scout (reference) (n=1) | 4% | 3% | 3% | 1% | 2% |

### Stale cells re-scanned per scout step

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 1.4 ± 0.4 | 1.1 ± 0.3 | 1.1 ± 0.3 | 1.0 ± 0.3 | 1.0 ± 0.2 |
| rebalanced (n=5) | 1.5 ± 0.3 | 1.3 ± 0.3 | 1.2 ± 0.2 | 1.2 ± 0.2 | 1.2 ± 0.2 |
| random (reference) (n=1) | 0.7 | 0.7 | 0.7 | 0.7 | 0.7 |
| oracle (reference) (n=1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| greedy scout (reference) (n=1) | 3.6 | 3.0 | 2.8 | 2.6 | 2.9 |

### Stale cells

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 116 ± 16 | 111 ± 16 | 109 ± 17 | 108 ± 16 | 114 ± 18 |
| rebalanced (n=5) | 105 ± 13 | 101 ± 15 | 100 ± 15 | 100 ± 16 | 102 ± 16 |
| random (reference) (n=1) | 126 | 125 | 125 | 125 | 125 |
| oracle (reference) (n=1) | 165 | 163 | 166 | 161 | 162 |
| greedy scout (reference) (n=1) | 83 | 75 | 70 | 65 | 71 |

### Burning cells not in memory

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 34 ± 4% | 36 ± 3% | 35 ± 2% | 36 ± 2% | 42 ± 4% |
| rebalanced (n=5) | 32 ± 5% | 35 ± 5% | 36 ± 5% | 36 ± 5% | 41 ± 5% |
| random (reference) (n=1) | 34% | 34% | 35% | 34% | 38% |
| oracle (reference) (n=1) | 34% | 35% | 33% | 38% | 38% |
| greedy scout (reference) (n=1) | 14% | 19% | 20% | 19% | 24% |

### Reports of burnt-out fire

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 0 ± 1% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| rebalanced (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |

## Extinguishers

### Fire clusters attended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 39 ± 3% | 37 ± 1% | 35 ± 1% | 33 ± 1% | 32 ± 1% |
| rebalanced (n=5) | 39 ± 2% | 38 ± 2% | 34 ± 2% | 32 ± 1% | 31 ± 2% |
| random (reference) (n=1) | 14% | 16% | 15% | 16% | 15% |
| oracle (reference) (n=1) | 41% | 48% | 46% | 51% | 44% |
| greedy scout (reference) (n=1) | 40% | 49% | 47% | 50% | 46% |

### Doubled up while a cluster is unattended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 10 ± 1% | 12 ± 1% | 12 ± 1% | 12 ± 1% | 10 ± 1% |
| rebalanced (n=5) | 9 ± 0% | 12 ± 1% | 12 ± 2% | 13 ± 0% | 9 ± 1% |
| random (reference) (n=1) | 5% | 7% | 6% | 7% | 6% |
| oracle (reference) (n=1) | 11% | 17% | 19% | 18% | 12% |
| greedy scout (reference) (n=1) | 13% | 20% | 16% | 17% | 11% |

### Away from every cluster (unattended steps)

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 63 ± 2% | 47 ± 2% | 33 ± 1% | 30 ± 2% | 53 ± 1% |
| rebalanced (n=5) | 62 ± 4% | 45 ± 3% | 32 ± 2% | 29 ± 1% | 52 ± 2% |
| random (reference) (n=1) | 60% | 45% | 42% | 36% | 53% |
| oracle (reference) (n=1) | 76% | 59% | 50% | 47% | 69% |
| greedy scout (reference) (n=1) | 75% | 59% | 48% | 47% | 69% |

### Back-and-forth

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 11 ± 1% | 12 ± 1% | 10 ± 1% | 9 ± 1% | 15 ± 1% |
| rebalanced (n=5) | 11 ± 2% | 12 ± 2% | 9 ± 1% | 9 ± 1% | 14 ± 3% |
| random (reference) (n=1) | 16% | 16% | 16% | 16% | 16% |
| oracle (reference) (n=1) | 1% | 1% | 1% | 2% | 2% |
| greedy scout (reference) (n=1) | 1% | 1% | 1% | 1% | 2% |

## Houses

### Houses lost, fire started within 1 tile

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 2 ± 0% | 13 ± 3% | 27 ± 7% | 40 ± 6% | 5 ± 5% |
| rebalanced (n=5) | 2 ± 2% | 14 ± 3% | 32 ± 6% | 41 ± 9% | 25 ± 13% |
| random (reference) (n=1) | 82% | 86% | 90% | 90% | 100% |
| oracle (reference) (n=1) | 0% | 0% | 4% | 4% | 0% |
| greedy scout (reference) (n=1) | 0% | 0% | 2% | 8% | 0% |

### Houses lost, fire started 2-3 tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 5 ± 3% | 16 ± 3% | 36 ± 3% | 48 ± 6% | 19 ± 6% |
| rebalanced (n=5) | 7 ± 5% | 19 ± 5% | 41 ± 12% | 54 ± 5% | 22 ± 6% |
| random (reference) (n=1) | 86% | 85% | 98% | 94% | 78% |
| oracle (reference) (n=1) | 0% | 1% | 6% | 8% | 0% |
| greedy scout (reference) (n=1) | 0% | 1% | 0% | 7% | 0% |

### Houses lost, fire started 4+ tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 2 ± 1% | - | 30 ± 3% | - | 16 ± 2% |
| rebalanced (n=5) | 3 ± 3% | - | 33 ± 9% | - | 21 ± 3% |
| random (reference) (n=1) | 74% | - | 82% | - | 83% |
| oracle (reference) (n=1) | 0% | - | 2% | - | 0% |
| greedy scout (reference) (n=1) | 0% | - | 6% | - | 0% |
