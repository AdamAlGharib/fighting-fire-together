# Behaviour: 50 episodes per scenario from seed 20000

Studies: 300k/house-clearance. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.

## Scouts

### Idle

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 14 ± 9% | 16 ± 11% | 16 ± 12% | 17 ± 10% | 15 ± 10% |
| scouts_threat (n=5) | 5 ± 2% | 4 ± 2% | 4 ± 2% | 5 ± 2% | 4 ± 2% |
| threat_reports (n=5) | 23 ± 21% | 24 ± 21% | 22 ± 22% | 23 ± 20% | 24 ± 22% |
| random (reference) (n=1) | 21% | 21% | 21% | 21% | 21% |
| oracle (reference) (n=1) | 100% | 100% | 100% | 100% | 100% |
| greedy scout (reference) (n=1) | 36% | 42% | 44% | 46% | 40% |

### Next to the wall

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 23 ± 5% | 23 ± 5% | 25 ± 3% | 25 ± 2% | 22 ± 3% |
| scouts_threat (n=5) | 14 ± 5% | 12 ± 5% | 12 ± 6% | 12 ± 7% | 13 ± 8% |
| threat_reports (n=5) | 29 ± 12% | 31 ± 10% | 30 ± 11% | 32 ± 10% | 28 ± 9% |
| random (reference) (n=1) | 17% | 17% | 17% | 17% | 17% |
| oracle (reference) (n=1) | 28% | 23% | 25% | 24% | 27% |
| greedy scout (reference) (n=1) | 4% | 3% | 3% | 2% | 2% |

### Stale cells re-scanned per scout step

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 1.8 ± 0.3 | 1.4 ± 0.3 | 1.4 ± 0.2 | 1.2 ± 0.2 | 1.4 ± 0.2 |
| scouts_threat (n=5) | 2.3 ± 0.1 | 2.1 ± 0.1 | 1.9 ± 0.1 | 1.8 ± 0.1 | 2.0 ± 0.1 |
| threat_reports (n=5) | 1.6 ± 0.4 | 1.4 ± 0.3 | 1.3 ± 0.3 | 1.2 ± 0.3 | 1.3 ± 0.3 |
| random (reference) (n=1) | 0.8 | 0.7 | 0.7 | 0.7 | 0.7 |
| oracle (reference) (n=1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| greedy scout (reference) (n=1) | 3.8 | 3.2 | 3.1 | 3.0 | 3.3 |

### Stale cells

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 108 ± 8 | 107 ± 14 | 106 ± 11 | 105 ± 14 | 104 ± 12 |
| scouts_threat (n=5) | 72 ± 5 | 60 ± 7 | 59 ± 7 | 57 ± 8 | 61 ± 8 |
| threat_reports (n=5) | 116 ± 23 | 114 ± 20 | 109 ± 20 | 110 ± 19 | 111 ± 23 |
| random (reference) (n=1) | 128 | 128 | 127 | 126 | 128 |
| oracle (reference) (n=1) | 167 | 163 | 161 | 159 | 164 |
| greedy scout (reference) (n=1) | 87 | 79 | 80 | 77 | 76 |

### Burning cells not in memory

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 28 ± 5% | 35 ± 4% | 38 ± 2% | 40 ± 4% | 44 ± 5% |
| scouts_threat (n=5) | 28 ± 2% | 29 ± 2% | 31 ± 2% | 30 ± 2% | 32 ± 3% |
| threat_reports (n=5) | 37 ± 6% | 40 ± 5% | 41 ± 6% | 43 ± 5% | 48 ± 9% |
| random (reference) (n=1) | 41% | 47% | 44% | 45% | 41% |
| oracle (reference) (n=1) | 42% | 40% | 34% | 36% | 42% |
| greedy scout (reference) (n=1) | 17% | 20% | 20% | 23% | 26% |

### Reports of burnt-out fire

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 1 ± 1% | 5 ± 1% | 5 ± 1% | 6 ± 1% | 8 ± 3% |
| scouts_threat (n=5) | 2 ± 1% | 2 ± 1% | 3 ± 1% | 4 ± 1% | 4 ± 1% |
| threat_reports (n=5) | 3 ± 2% | 4 ± 2% | 6 ± 2% | 7 ± 2% | 8 ± 4% |

## Extinguishers

### Fire clusters attended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 31 ± 6% | 32 ± 2% | 32 ± 3% | 30 ± 2% | 28 ± 2% |
| scouts_threat (n=5) | 32 ± 4% | 30 ± 3% | 32 ± 6% | 30 ± 6% | 26 ± 5% |
| threat_reports (n=5) | 29 ± 4% | 30 ± 4% | 30 ± 5% | 28 ± 3% | 26 ± 3% |
| random (reference) (n=1) | 11% | 12% | 13% | 13% | 13% |
| oracle (reference) (n=1) | 36% | 45% | 47% | 50% | 42% |
| greedy scout (reference) (n=1) | 36% | 42% | 47% | 50% | 41% |

### Doubled up while a cluster is unattended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 4 ± 1% | 7 ± 1% | 7 ± 1% | 6 ± 2% | 4 ± 1% |
| scouts_threat (n=5) | 5 ± 2% | 5 ± 1% | 6 ± 2% | 7 ± 2% | 5 ± 2% |
| threat_reports (n=5) | 4 ± 2% | 5 ± 1% | 6 ± 1% | 6 ± 2% | 5 ± 1% |
| random (reference) (n=1) | 2% | 2% | 4% | 4% | 2% |
| oracle (reference) (n=1) | 10% | 12% | 10% | 12% | 10% |
| greedy scout (reference) (n=1) | 10% | 12% | 14% | 13% | 9% |

### Away from every cluster (unattended steps)

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 82 ± 3% | 74 ± 2% | 72 ± 2% | 70 ± 1% | 79 ± 1% |
| scouts_threat (n=5) | 80 ± 1% | 76 ± 2% | 71 ± 1% | 68 ± 3% | 79 ± 2% |
| threat_reports (n=5) | 81 ± 3% | 76 ± 2% | 70 ± 2% | 70 ± 3% | 78 ± 1% |
| random (reference) (n=1) | 87% | 81% | 73% | 71% | 82% |
| oracle (reference) (n=1) | 76% | 69% | 70% | 64% | 71% |
| greedy scout (reference) (n=1) | 76% | 69% | 68% | 63% | 72% |

### Back-and-forth

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 10 ± 2% | 15 ± 2% | 13 ± 2% | 18 ± 1% | 16 ± 3% |
| scouts_threat (n=5) | 16 ± 7% | 19 ± 6% | 19 ± 6% | 21 ± 7% | 19 ± 6% |
| threat_reports (n=5) | 16 ± 8% | 19 ± 12% | 17 ± 10% | 22 ± 11% | 21 ± 10% |
| random (reference) (n=1) | 16% | 16% | 16% | 16% | 16% |
| oracle (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |
| greedy scout (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |

## Houses

### Houses lost, fire started 2-3 tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 7 ± 2% | 14 ± 4% | 21 ± 7% | 33 ± 9% | 19 ± 5% |
| scouts_threat (n=5) | 8 ± 3% | 16 ± 6% | 24 ± 12% | 35 ± 13% | 26 ± 13% |
| threat_reports (n=5) | 10 ± 8% | 16 ± 10% | 26 ± 10% | 38 ± 15% | 22 ± 11% |
| random (reference) (n=1) | 38% | 64% | 82% | 89% | 48% |
| oracle (reference) (n=1) | 0% | 1% | 4% | 5% | 4% |
| greedy scout (reference) (n=1) | 0% | 2% | 6% | 5% | 4% |

### Houses lost, fire started 4+ tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 2 ± 2% | 6 ± 6% | 16 ± 3% | 19 ± 6% | 5 ± 1% |
| scouts_threat (n=5) | 1 ± 1% | 8 ± 3% | 17 ± 7% | 27 ± 12% | 7 ± 4% |
| threat_reports (n=5) | 1 ± 2% | 6 ± 2% | 18 ± 7% | 23 ± 19% | 7 ± 3% |
| random (reference) (n=1) | 27% | 54% | 73% | 76% | 33% |
| oracle (reference) (n=1) | 0% | 2% | 1% | 0% | 0% |
| greedy scout (reference) (n=1) | 0% | 2% | 1% | 0% | 0% |
