# Behaviour: 50 episodes per scenario from seed 20000

Studies: 450k/qmix-longer. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.

## Scouts

### Idle

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 18 ± 6% | 23 ± 8% | 22 ± 9% | 24 ± 9% | 23 ± 8% |
| qmix (n=5) | 35 ± 15% | 37 ± 12% | 39 ± 10% | 39 ± 11% | 37 ± 15% |
| random (reference) (n=1) | 21% | 21% | 21% | 21% | 21% |
| oracle (reference) (n=1) | 100% | 100% | 100% | 100% | 100% |
| greedy scout (reference) (n=1) | 36% | 42% | 44% | 46% | 40% |

### Next to the wall

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 16 ± 8% | 18 ± 10% | 21 ± 13% | 21 ± 10% | 18 ± 9% |
| qmix (n=5) | 42 ± 20% | 44 ± 19% | 45 ± 20% | 47 ± 19% | 44 ± 19% |
| random (reference) (n=1) | 17% | 17% | 17% | 17% | 17% |
| oracle (reference) (n=1) | 28% | 23% | 25% | 24% | 27% |
| greedy scout (reference) (n=1) | 4% | 3% | 3% | 2% | 2% |

### Stale cells re-scanned per scout step

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 1.9 ± 0.3 | 1.5 ± 0.2 | 1.4 ± 0.2 | 1.3 ± 0.1 | 1.5 ± 0.1 |
| qmix (n=5) | 0.6 ± 0.1 | 0.5 ± 0.1 | 0.5 ± 0.0 | 0.5 ± 0.1 | 0.5 ± 0.1 |
| random (reference) (n=1) | 0.8 | 0.7 | 0.7 | 0.7 | 0.7 |
| oracle (reference) (n=1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| greedy scout (reference) (n=1) | 3.8 | 3.2 | 3.1 | 3.0 | 3.3 |

### Stale cells

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 105 ± 7 | 101 ± 12 | 98 ± 15 | 99 ± 13 | 102 ± 9 |
| qmix (n=5) | 163 ± 17 | 164 ± 13 | 159 ± 13 | 162 ± 9 | 165 ± 12 |
| random (reference) (n=1) | 128 | 128 | 127 | 126 | 128 |
| oracle (reference) (n=1) | 167 | 163 | 161 | 159 | 164 |
| greedy scout (reference) (n=1) | 87 | 79 | 80 | 77 | 76 |

### Burning cells not in memory

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 33 ± 2% | 38 ± 5% | 39 ± 6% | 41 ± 3% | 44 ± 2% |
| qmix (n=5) | 59 ± 17% | 59 ± 11% | 55 ± 14% | 58 ± 11% | 60 ± 8% |
| random (reference) (n=1) | 41% | 47% | 44% | 45% | 41% |
| oracle (reference) (n=1) | 42% | 40% | 34% | 36% | 42% |
| greedy scout (reference) (n=1) | 17% | 20% | 20% | 23% | 26% |

### Reports of burnt-out fire

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 4 ± 5% | 4 ± 2% | 4 ± 1% | 6 ± 1% | 8 ± 4% |
| qmix (n=5) | 7 ± 4% | 7 ± 3% | 8 ± 2% | 9 ± 3% | 8 ± 2% |

## Extinguishers

### Fire clusters attended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 30 ± 3% | 29 ± 3% | 31 ± 5% | 29 ± 4% | 28 ± 3% |
| qmix (n=5) | 18 ± 5% | 22 ± 5% | 25 ± 5% | 24 ± 4% | 18 ± 3% |
| random (reference) (n=1) | 11% | 12% | 13% | 13% | 13% |
| oracle (reference) (n=1) | 36% | 45% | 47% | 50% | 42% |
| greedy scout (reference) (n=1) | 36% | 42% | 47% | 50% | 41% |

### Doubled up while a cluster is unattended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 5 ± 2% | 6 ± 1% | 6 ± 1% | 7 ± 1% | 6 ± 1% |
| qmix (n=5) | 2 ± 1% | 3 ± 1% | 4 ± 1% | 5 ± 1% | 2 ± 1% |
| random (reference) (n=1) | 2% | 2% | 4% | 4% | 2% |
| oracle (reference) (n=1) | 10% | 12% | 10% | 12% | 10% |
| greedy scout (reference) (n=1) | 10% | 12% | 14% | 13% | 9% |

### Away from every cluster (unattended steps)

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 81 ± 2% | 76 ± 2% | 70 ± 2% | 68 ± 3% | 77 ± 2% |
| qmix (n=5) | 88 ± 2% | 83 ± 3% | 77 ± 3% | 76 ± 2% | 85 ± 2% |
| random (reference) (n=1) | 87% | 81% | 73% | 71% | 82% |
| oracle (reference) (n=1) | 76% | 69% | 70% | 64% | 71% |
| greedy scout (reference) (n=1) | 76% | 69% | 68% | 63% | 72% |

### Back-and-forth

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 12 ± 6% | 17 ± 7% | 16 ± 6% | 20 ± 6% | 16 ± 6% |
| qmix (n=5) | 22 ± 5% | 26 ± 6% | 22 ± 6% | 26 ± 4% | 26 ± 4% |
| random (reference) (n=1) | 16% | 16% | 16% | 16% | 16% |
| oracle (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |
| greedy scout (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |

## Houses

### Houses lost, fire started 2-3 tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 6 ± 2% | 16 ± 4% | 27 ± 6% | 39 ± 8% | 19 ± 10% |
| qmix (n=5) | 15 ± 9% | 20 ± 13% | 28 ± 13% | 32 ± 19% | 22 ± 5% |
| random (reference) (n=1) | 38% | 64% | 82% | 89% | 48% |
| oracle (reference) (n=1) | 0% | 1% | 4% | 5% | 4% |
| greedy scout (reference) (n=1) | 0% | 2% | 6% | 5% | 4% |

### Houses lost, fire started 4+ tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 1 ± 0% | 10 ± 5% | 17 ± 9% | 25 ± 8% | 5 ± 2% |
| qmix (n=5) | 5 ± 4% | 13 ± 10% | 21 ± 13% | 25 ± 16% | 10 ± 6% |
| random (reference) (n=1) | 27% | 54% | 73% | 76% | 33% |
| oracle (reference) (n=1) | 0% | 2% | 1% | 0% | 0% |
| greedy scout (reference) (n=1) | 0% | 2% | 1% | 0% | 0% |
