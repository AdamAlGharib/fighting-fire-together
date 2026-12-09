# Behaviour: 50 episodes per scenario from seed 20000

Studies: 300k/realistic-fire. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.

## Scouts

### Idle

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 27 ± 15% | 30 ± 15% | 31 ± 12% | 31 ± 14% | 28 ± 14% |
| scouts_penalty (n=5) | 5 ± 2% | 4 ± 3% | 5 ± 2% | 6 ± 2% | 4 ± 1% |
| scouts (n=5) | 5 ± 2% | 4 ± 1% | 4 ± 1% | 5 ± 1% | 5 ± 2% |
| scouts_threat_penalty (n=5) | 7 ± 3% | 6 ± 3% | 6 ± 2% | 5 ± 3% | 5 ± 2% |
| scouts_threat (n=5) | 5 ± 1% | 6 ± 2% | 5 ± 2% | 4 ± 1% | 4 ± 2% |
| random (reference) (n=1) | 21% | 21% | 21% | 21% | 21% |
| oracle (reference) (n=1) | 100% | 100% | 100% | 100% | 100% |
| greedy scout (reference) (n=1) | 31% | 40% | 42% | 43% | 43% |

### Next to the wall

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 26 ± 9% | 27 ± 11% | 24 ± 9% | 25 ± 10% | 25 ± 11% |
| scouts_penalty (n=5) | 14 ± 2% | 15 ± 4% | 15 ± 3% | 16 ± 3% | 15 ± 3% |
| scouts (n=5) | 21 ± 5% | 19 ± 4% | 18 ± 5% | 18 ± 6% | 19 ± 4% |
| scouts_threat_penalty (n=5) | 17 ± 5% | 16 ± 3% | 16 ± 5% | 15 ± 4% | 15 ± 6% |
| scouts_threat (n=5) | 11 ± 4% | 11 ± 4% | 12 ± 4% | 13 ± 5% | 10 ± 3% |
| random (reference) (n=1) | 17% | 17% | 18% | 17% | 17% |
| oracle (reference) (n=1) | 26% | 21% | 24% | 21% | 20% |
| greedy scout (reference) (n=1) | 5% | 3% | 3% | 2% | 2% |

### Stale cells re-scanned per scout step

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 1.8 ± 0.2 | 1.5 ± 0.2 | 1.3 ± 0.2 | 1.3 ± 0.2 | 1.3 ± 0.1 |
| scouts_penalty (n=5) | 2.4 ± 0.2 | 2.1 ± 0.2 | 2.0 ± 0.2 | 1.9 ± 0.2 | 2.0 ± 0.2 |
| scouts (n=5) | 2.5 ± 0.4 | 2.2 ± 0.4 | 2.2 ± 0.3 | 2.0 ± 0.2 | 2.1 ± 0.2 |
| scouts_threat_penalty (n=5) | 2.2 ± 0.2 | 2.0 ± 0.1 | 1.9 ± 0.1 | 1.9 ± 0.2 | 2.0 ± 0.1 |
| scouts_threat (n=5) | 2.5 ± 0.2 | 2.1 ± 0.2 | 1.9 ± 0.2 | 1.8 ± 0.1 | 2.0 ± 0.2 |
| random (reference) (n=1) | 0.8 | 0.7 | 0.7 | 0.7 | 0.7 |
| oracle (reference) (n=1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| greedy scout (reference) (n=1) | 4.0 | 3.4 | 3.3 | 3.0 | 3.2 |

### Stale cells

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 111 ± 9 | 111 ± 13 | 107 ± 11 | 106 ± 13 | 107 ± 9 |
| scouts_penalty (n=5) | 75 ± 10 | 64 ± 6 | 64 ± 9 | 63 ± 7 | 61 ± 6 |
| scouts (n=5) | 85 ± 8 | 69 ± 4 | 65 ± 5 | 62 ± 3 | 67 ± 4 |
| scouts_threat_penalty (n=5) | 77 ± 3 | 71 ± 5 | 67 ± 5 | 65 ± 6 | 67 ± 5 |
| scouts_threat (n=5) | 76 ± 6 | 66 ± 7 | 62 ± 9 | 60 ± 6 | 62 ± 5 |
| random (reference) (n=1) | 131 | 131 | 130 | 130 | 128 |
| oracle (reference) (n=1) | 166 | 161 | 160 | 159 | 163 |
| greedy scout (reference) (n=1) | 89 | 80 | 81 | 75 | 75 |

### Burning cells not in memory

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 34 ± 4% | 37 ± 7% | 41 ± 5% | 42 ± 5% | 45 ± 2% |
| scouts_penalty (n=5) | 26 ± 3% | 28 ± 3% | 30 ± 1% | 32 ± 1% | 32 ± 2% |
| scouts (n=5) | 32 ± 3% | 31 ± 2% | 31 ± 2% | 31 ± 1% | 33 ± 1% |
| scouts_threat_penalty (n=5) | 30 ± 3% | 32 ± 3% | 34 ± 1% | 33 ± 4% | 34 ± 3% |
| scouts_threat (n=5) | 26 ± 4% | 29 ± 5% | 31 ± 4% | 30 ± 3% | 32 ± 2% |
| random (reference) (n=1) | 45% | 46% | 45% | 44% | 39% |
| oracle (reference) (n=1) | 45% | 40% | 39% | 38% | 42% |
| greedy scout (reference) (n=1) | 17% | 19% | 19% | 21% | 28% |

### Reports of burnt-out fire

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 3 ± 2% | 6 ± 4% | 4 ± 1% | 6 ± 1% | 8 ± 2% |
| scouts_penalty (n=5) | 2 ± 1% | 3 ± 1% | 3 ± 1% | 3 ± 1% | 5 ± 1% |
| scouts (n=5) | 2 ± 2% | 2 ± 1% | 3 ± 1% | 3 ± 1% | 5 ± 1% |
| scouts_threat_penalty (n=5) | 2 ± 1% | 3 ± 1% | 4 ± 1% | 4 ± 1% | 5 ± 1% |
| scouts_threat (n=5) | 1 ± 1% | 4 ± 2% | 3 ± 1% | 3 ± 1% | 5 ± 2% |

## Extinguishers

### Fire clusters attended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 31 ± 1% | 31 ± 3% | 32 ± 4% | 31 ± 2% | 25 ± 3% |
| scouts_penalty (n=5) | 30 ± 3% | 30 ± 2% | 33 ± 3% | 28 ± 2% | 24 ± 1% |
| scouts (n=5) | 29 ± 6% | 30 ± 6% | 31 ± 7% | 28 ± 6% | 23 ± 3% |
| scouts_threat_penalty (n=5) | 26 ± 5% | 27 ± 4% | 26 ± 3% | 24 ± 3% | 22 ± 2% |
| scouts_threat (n=5) | 31 ± 4% | 30 ± 3% | 31 ± 2% | 30 ± 2% | 25 ± 4% |
| random (reference) (n=1) | 10% | 12% | 13% | 13% | 14% |
| oracle (reference) (n=1) | 38% | 43% | 48% | 48% | 36% |
| greedy scout (reference) (n=1) | 39% | 44% | 47% | 49% | 38% |

### Doubled up while a cluster is unattended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 4 ± 1% | 6 ± 2% | 7 ± 1% | 6 ± 1% | 4 ± 1% |
| scouts_penalty (n=5) | 4 ± 3% | 5 ± 1% | 6 ± 1% | 5 ± 1% | 4 ± 1% |
| scouts (n=5) | 4 ± 3% | 5 ± 2% | 6 ± 2% | 6 ± 2% | 4 ± 1% |
| scouts_threat_penalty (n=5) | 3 ± 2% | 4 ± 1% | 4 ± 1% | 5 ± 1% | 4 ± 1% |
| scouts_threat (n=5) | 3 ± 1% | 5 ± 2% | 5 ± 2% | 6 ± 2% | 4 ± 1% |
| random (reference) (n=1) | 1% | 1% | 4% | 3% | 1% |
| oracle (reference) (n=1) | 7% | 11% | 11% | 13% | 8% |
| greedy scout (reference) (n=1) | 8% | 12% | 15% | 13% | 11% |

### Away from every cluster (unattended steps)

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 82 ± 2% | 76 ± 1% | 71 ± 2% | 68 ± 2% | 80 ± 2% |
| scouts_penalty (n=5) | 81 ± 1% | 75 ± 1% | 69 ± 2% | 69 ± 1% | 80 ± 1% |
| scouts (n=5) | 82 ± 3% | 76 ± 3% | 71 ± 3% | 68 ± 1% | 80 ± 2% |
| scouts_threat_penalty (n=5) | 83 ± 3% | 77 ± 3% | 72 ± 2% | 69 ± 1% | 80 ± 2% |
| scouts_threat (n=5) | 82 ± 1% | 75 ± 1% | 71 ± 2% | 68 ± 2% | 79 ± 3% |
| random (reference) (n=1) | 88% | 83% | 74% | 72% | 82% |
| oracle (reference) (n=1) | 79% | 70% | 72% | 62% | 76% |
| greedy scout (reference) (n=1) | 78% | 68% | 69% | 62% | 74% |

### Back-and-forth

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 11 ± 3% | 15 ± 5% | 15 ± 4% | 17 ± 2% | 17 ± 4% |
| scouts_penalty (n=5) | 18 ± 6% | 22 ± 6% | 20 ± 6% | 24 ± 7% | 24 ± 7% |
| scouts (n=5) | 13 ± 6% | 18 ± 6% | 17 ± 7% | 21 ± 7% | 21 ± 7% |
| scouts_threat_penalty (n=5) | 18 ± 14% | 23 ± 14% | 20 ± 13% | 24 ± 12% | 22 ± 14% |
| scouts_threat (n=5) | 13 ± 3% | 18 ± 4% | 18 ± 2% | 21 ± 3% | 20 ± 5% |
| random (reference) (n=1) | 16% | 16% | 16% | 16% | 16% |
| oracle (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |
| greedy scout (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |

## Houses

### Houses lost, fire started within 1 tile

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 7 ± 3% | 17 ± 7% | 29 ± 1% | 28 ± 3% | 32 ± 9% |
| scouts_penalty (n=5) | 13 ± 3% | 20 ± 5% | 31 ± 10% | 36 ± 3% | 33 ± 5% |
| scouts (n=5) | 12 ± 6% | 23 ± 11% | 34 ± 12% | 40 ± 13% | 27 ± 8% |
| scouts_threat_penalty (n=5) | 13 ± 5% | 28 ± 5% | 38 ± 7% | 44 ± 12% | 25 ± 11% |
| scouts_threat (n=5) | 10 ± 4% | 24 ± 5% | 33 ± 5% | 34 ± 8% | 24 ± 8% |
| random (reference) (n=1) | 58% | 76% | 88% | 88% | 33% |
| oracle (reference) (n=1) | 2% | 8% | 14% | 6% | 0% |
| greedy scout (reference) (n=1) | 2% | 6% | 14% | 6% | 7% |

### Houses lost, fire started 2-3 tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 5 ± 4% | 11 ± 1% | 26 ± 5% | 28 ± 3% | 12 ± 6% |
| scouts_penalty (n=5) | 6 ± 4% | 13 ± 2% | 25 ± 7% | 31 ± 8% | 18 ± 4% |
| scouts (n=5) | 6 ± 3% | 12 ± 6% | 23 ± 10% | 35 ± 12% | 18 ± 6% |
| scouts_threat_penalty (n=5) | 11 ± 8% | 17 ± 6% | 36 ± 11% | 40 ± 11% | 17 ± 4% |
| scouts_threat (n=5) | 4 ± 1% | 17 ± 9% | 28 ± 8% | 35 ± 9% | 13 ± 7% |
| random (reference) (n=1) | 44% | 66% | 88% | 85% | 53% |
| oracle (reference) (n=1) | 0% | 0% | 4% | 7% | 4% |
| greedy scout (reference) (n=1) | 0% | 0% | 6% | 6% | 4% |

### Houses lost, fire started 4+ tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 1 ± 1% | - | 18 ± 6% | - | 5 ± 2% |
| scouts_penalty (n=5) | 1 ± 2% | - | 15 ± 11% | - | 7 ± 2% |
| scouts (n=5) | 2 ± 3% | - | 18 ± 13% | - | 6 ± 4% |
| scouts_threat_penalty (n=5) | 3 ± 4% | - | 26 ± 10% | - | 6 ± 2% |
| scouts_threat (n=5) | 1 ± 2% | - | 21 ± 7% | - | 5 ± 2% |
| random (reference) (n=1) | 22% | - | 84% | - | 34% |
| oracle (reference) (n=1) | 0% | - | 0% | - | 0% |
| greedy scout (reference) (n=1) | 0% | - | 0% | - | 0% |
