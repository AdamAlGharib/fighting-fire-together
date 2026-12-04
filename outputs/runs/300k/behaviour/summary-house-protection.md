# Behaviour: 50 episodes per scenario from seed 20000

Studies: 300k/house-protection. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.

## Scouts

### Idle

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 11 ± 5% | 14 ± 5% | 21 ± 11% | 24 ± 10% | 15 ± 6% |
| scouts_penalty (n=5) | 5 ± 1% | 4 ± 2% | 4 ± 2% | 4 ± 1% | 4 ± 1% |
| scouts (n=5) | 4 ± 1% | 4 ± 1% | 4 ± 1% | 4 ± 1% | 4 ± 1% |
| scouts_threat_penalty (n=5) | 4 ± 2% | 4 ± 1% | 4 ± 1% | 4 ± 1% | 4 ± 1% |
| scouts_threat (n=5) | 4 ± 1% | 4 ± 1% | 4 ± 1% | 3 ± 1% | 5 ± 1% |
| threat_reports (n=5) | 25 ± 20% | 27 ± 18% | 27 ± 17% | 27 ± 19% | 26 ± 18% |
| random (reference) (n=1) | 21% | 21% | 21% | 21% | 21% |
| oracle (reference) (n=1) | 100% | 100% | 100% | 100% | 100% |
| greedy scout (reference) (n=1) | 36% | 45% | 47% | 50% | 45% |

### Next to the wall

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 31 ± 9% | 33 ± 9% | 35 ± 9% | 36 ± 7% | 31 ± 10% |
| scouts_penalty (n=5) | 23 ± 5% | 26 ± 4% | 29 ± 4% | 33 ± 6% | 26 ± 3% |
| scouts (n=5) | 19 ± 8% | 22 ± 8% | 23 ± 8% | 24 ± 8% | 21 ± 9% |
| scouts_threat_penalty (n=5) | 19 ± 4% | 21 ± 5% | 23 ± 6% | 25 ± 7% | 21 ± 5% |
| scouts_threat (n=5) | 18 ± 5% | 21 ± 5% | 23 ± 5% | 26 ± 5% | 22 ± 7% |
| threat_reports (n=5) | 30 ± 10% | 36 ± 12% | 41 ± 12% | 43 ± 15% | 36 ± 13% |
| random (reference) (n=1) | 17% | 17% | 17% | 17% | 17% |
| oracle (reference) (n=1) | 25% | 21% | 20% | 21% | 21% |
| greedy scout (reference) (n=1) | 4% | 2% | 2% | 1% | 2% |

### Stale cells re-scanned per scout step

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 1.4 ± 0.2 | 1.3 ± 0.2 | 1.3 ± 0.2 | 1.2 ± 0.2 | 1.2 ± 0.2 |
| scouts_penalty (n=5) | 2.0 ± 0.2 | 1.7 ± 0.2 | 1.7 ± 0.1 | 1.6 ± 0.2 | 1.7 ± 0.1 |
| scouts (n=5) | 2.3 ± 0.1 | 2.0 ± 0.0 | 1.9 ± 0.0 | 1.8 ± 0.1 | 1.8 ± 0.0 |
| scouts_threat_penalty (n=5) | 2.1 ± 0.1 | 1.8 ± 0.1 | 1.7 ± 0.2 | 1.6 ± 0.2 | 1.7 ± 0.1 |
| scouts_threat (n=5) | 2.3 ± 0.2 | 2.0 ± 0.0 | 1.8 ± 0.0 | 1.7 ± 0.0 | 1.8 ± 0.0 |
| threat_reports (n=5) | 1.5 ± 0.3 | 1.2 ± 0.2 | 1.1 ± 0.2 | 1.0 ± 0.2 | 1.2 ± 0.2 |
| random (reference) (n=1) | 0.7 | 0.7 | 0.7 | 0.7 | 0.7 |
| oracle (reference) (n=1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| greedy scout (reference) (n=1) | 3.6 | 3.0 | 2.8 | 2.6 | 2.8 |

### Stale cells

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 107 ± 9 | 102 ± 10 | 100 ± 12 | 102 ± 10 | 103 ± 12 |
| scouts_penalty (n=5) | 79 ± 10 | 72 ± 11 | 72 ± 10 | 75 ± 11 | 69 ± 11 |
| scouts (n=5) | 71 ± 8 | 63 ± 4 | 60 ± 4 | 61 ± 5 | 59 ± 8 |
| scouts_threat_penalty (n=5) | 77 ± 6 | 70 ± 10 | 69 ± 8 | 70 ± 10 | 68 ± 7 |
| scouts_threat (n=5) | 72 ± 7 | 64 ± 4 | 66 ± 3 | 64 ± 5 | 64 ± 6 |
| threat_reports (n=5) | 109 ± 12 | 108 ± 11 | 107 ± 11 | 108 ± 15 | 105 ± 14 |
| random (reference) (n=1) | 130 | 130 | 130 | 130 | 129 |
| oracle (reference) (n=1) | 162 | 162 | 157 | 158 | 159 |
| greedy scout (reference) (n=1) | 82 | 75 | 66 | 66 | 69 |

### Burning cells not in memory

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 34 ± 4% | 35 ± 3% | 36 ± 4% | 35 ± 3% | 39 ± 4% |
| scouts_penalty (n=5) | 28 ± 3% | 29 ± 3% | 28 ± 2% | 28 ± 2% | 31 ± 3% |
| scouts (n=5) | 26 ± 4% | 26 ± 2% | 27 ± 1% | 27 ± 2% | 29 ± 2% |
| scouts_threat_penalty (n=5) | 27 ± 1% | 28 ± 2% | 29 ± 2% | 29 ± 2% | 31 ± 2% |
| scouts_threat (n=5) | 26 ± 4% | 27 ± 1% | 27 ± 2% | 27 ± 1% | 31 ± 2% |
| threat_reports (n=5) | 31 ± 3% | 36 ± 4% | 37 ± 5% | 38 ± 5% | 40 ± 4% |
| random (reference) (n=1) | 39% | 37% | 38% | 36% | 38% |
| oracle (reference) (n=1) | 40% | 38% | 37% | 39% | 41% |
| greedy scout (reference) (n=1) | 15% | 18% | 17% | 20% | 25% |

### Reports of burnt-out fire

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts_penalty (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts (n=5) | 1 ± 1% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts_threat_penalty (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts_threat (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| threat_reports (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 1% |

## Extinguishers

### Fire clusters attended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 40 ± 2% | 37 ± 2% | 36 ± 2% | 32 ± 1% | 32 ± 1% |
| scouts_penalty (n=5) | 41 ± 5% | 36 ± 4% | 33 ± 4% | 30 ± 3% | 29 ± 2% |
| scouts (n=5) | 43 ± 2% | 39 ± 3% | 36 ± 1% | 33 ± 2% | 32 ± 2% |
| scouts_threat_penalty (n=5) | 39 ± 1% | 36 ± 3% | 36 ± 1% | 31 ± 2% | 32 ± 3% |
| scouts_threat (n=5) | 44 ± 3% | 41 ± 2% | 39 ± 3% | 34 ± 1% | 33 ± 2% |
| threat_reports (n=5) | 40 ± 3% | 36 ± 3% | 35 ± 3% | 32 ± 3% | 32 ± 2% |
| random (reference) (n=1) | 13% | 15% | 15% | 16% | 15% |
| oracle (reference) (n=1) | 43% | 46% | 47% | 49% | 45% |
| greedy scout (reference) (n=1) | 43% | 49% | 49% | 48% | 44% |

### Doubled up while a cluster is unattended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 8 ± 1% | 10 ± 1% | 11 ± 2% | 11 ± 1% | 9 ± 1% |
| scouts_penalty (n=5) | 9 ± 2% | 11 ± 1% | 11 ± 1% | 11 ± 1% | 8 ± 1% |
| scouts (n=5) | 10 ± 2% | 10 ± 1% | 10 ± 2% | 11 ± 1% | 8 ± 1% |
| scouts_threat_penalty (n=5) | 9 ± 2% | 10 ± 1% | 11 ± 1% | 11 ± 1% | 8 ± 1% |
| scouts_threat (n=5) | 8 ± 1% | 10 ± 1% | 10 ± 2% | 10 ± 1% | 9 ± 1% |
| threat_reports (n=5) | 8 ± 2% | 10 ± 1% | 10 ± 1% | 11 ± 2% | 8 ± 1% |
| random (reference) (n=1) | 5% | 6% | 6% | 6% | 7% |
| oracle (reference) (n=1) | 8% | 12% | 18% | 17% | 11% |
| greedy scout (reference) (n=1) | 9% | 13% | 16% | 19% | 12% |

### Away from every cluster (unattended steps)

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 61 ± 2% | 47 ± 3% | 33 ± 3% | 30 ± 1% | 51 ± 2% |
| scouts_penalty (n=5) | 66 ± 6% | 46 ± 4% | 34 ± 2% | 29 ± 2% | 52 ± 4% |
| scouts (n=5) | 64 ± 2% | 44 ± 2% | 32 ± 2% | 29 ± 2% | 52 ± 2% |
| scouts_threat_penalty (n=5) | 63 ± 4% | 47 ± 4% | 36 ± 2% | 30 ± 2% | 53 ± 4% |
| scouts_threat (n=5) | 66 ± 4% | 46 ± 3% | 33 ± 3% | 29 ± 1% | 52 ± 1% |
| threat_reports (n=5) | 64 ± 3% | 48 ± 2% | 36 ± 3% | 30 ± 1% | 55 ± 2% |
| random (reference) (n=1) | 61% | 46% | 44% | 38% | 51% |
| oracle (reference) (n=1) | 77% | 60% | 51% | 50% | 67% |
| greedy scout (reference) (n=1) | 77% | 61% | 52% | 47% | 65% |

### Back-and-forth

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 13 ± 4% | 13 ± 4% | 11 ± 3% | 11 ± 2% | 16 ± 4% |
| scouts_penalty (n=5) | 10 ± 3% | 13 ± 3% | 10 ± 2% | 11 ± 2% | 15 ± 4% |
| scouts (n=5) | 12 ± 3% | 13 ± 2% | 10 ± 2% | 11 ± 2% | 14 ± 2% |
| scouts_threat_penalty (n=5) | 10 ± 4% | 12 ± 4% | 10 ± 4% | 10 ± 3% | 13 ± 4% |
| scouts_threat (n=5) | 10 ± 2% | 11 ± 3% | 10 ± 2% | 10 ± 2% | 13 ± 2% |
| threat_reports (n=5) | 12 ± 4% | 12 ± 2% | 10 ± 2% | 10 ± 2% | 15 ± 3% |
| random (reference) (n=1) | 16% | 16% | 16% | 16% | 16% |
| oracle (reference) (n=1) | 1% | 1% | 1% | 2% | 2% |
| greedy scout (reference) (n=1) | 1% | 1% | 1% | 2% | 2% |

## Houses

### Houses lost, fire started within 1 tile

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 12 ± 4% | 24 ± 8% | 43 ± 6% | 56 ± 6% | 45 ± 11% |
| scouts_penalty (n=5) | 10 ± 6% | 34 ± 17% | 47 ± 11% | 61 ± 13% | 48 ± 26% |
| scouts (n=5) | 9 ± 3% | 25 ± 9% | 42 ± 7% | 52 ± 8% | 43 ± 10% |
| scouts_threat_penalty (n=5) | 8 ± 4% | 18 ± 7% | 32 ± 6% | 56 ± 6% | 27 ± 7% |
| scouts_threat (n=5) | 8 ± 4% | 19 ± 5% | 36 ± 6% | 51 ± 7% | 21 ± 12% |
| threat_reports (n=5) | 12 ± 5% | 25 ± 9% | 40 ± 8% | 63 ± 4% | 32 ± 13% |
| random (reference) (n=1) | 90% | 96% | 100% | 98% | 87% |
| oracle (reference) (n=1) | 2% | 6% | 12% | 10% | 0% |
| greedy scout (reference) (n=1) | 2% | 2% | 12% | 6% | 0% |

### Houses lost, fire started 2-3 tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 10 ± 8% | 34 ± 10% | 54 ± 11% | 73 ± 9% | 31 ± 7% |
| scouts_penalty (n=5) | 8 ± 7% | 40 ± 15% | 48 ± 9% | 72 ± 9% | 40 ± 13% |
| scouts (n=5) | 9 ± 4% | 30 ± 5% | 47 ± 4% | 69 ± 8% | 38 ± 8% |
| scouts_threat_penalty (n=5) | 4 ± 4% | 28 ± 7% | 41 ± 5% | 69 ± 5% | 27 ± 3% |
| scouts_threat (n=5) | 5 ± 4% | 22 ± 8% | 39 ± 11% | 63 ± 5% | 34 ± 10% |
| threat_reports (n=5) | 10 ± 7% | 31 ± 10% | 46 ± 7% | 70 ± 6% | 36 ± 7% |
| random (reference) (n=1) | 88% | 97% | 96% | 100% | 94% |
| oracle (reference) (n=1) | 0% | 4% | 12% | 20% | 0% |
| greedy scout (reference) (n=1) | 0% | 2% | 8% | 15% | 0% |

### Houses lost, fire started 4+ tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 10 ± 4% | - | 52 ± 10% | - | 30 ± 6% |
| scouts_penalty (n=5) | 6 ± 7% | - | 52 ± 8% | - | 32 ± 16% |
| scouts (n=5) | 6 ± 3% | - | 48 ± 9% | - | 30 ± 5% |
| scouts_threat_penalty (n=5) | 4 ± 2% | - | 43 ± 5% | - | 25 ± 8% |
| scouts_threat (n=5) | 3 ± 4% | - | 42 ± 11% | - | 28 ± 7% |
| threat_reports (n=5) | 7 ± 6% | - | 48 ± 11% | - | 24 ± 4% |
| random (reference) (n=1) | 84% | - | 100% | - | 86% |
| oracle (reference) (n=1) | 2% | - | 12% | - | 2% |
| greedy scout (reference) (n=1) | 0% | - | 10% | - | 2% |
