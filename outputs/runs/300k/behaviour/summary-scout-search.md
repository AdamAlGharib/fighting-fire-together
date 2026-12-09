# Behaviour: 50 episodes per scenario from seed 20000

Studies: 300k/scout-search. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.

## Scouts

### Idle

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 11 ± 5% | 14 ± 5% | 21 ± 11% | 24 ± 10% | 15 ± 6% |
| scouts_coverage (n=5) | 14 ± 12% | 16 ± 10% | 16 ± 7% | 17 ± 7% | 16 ± 10% |
| scouts_explore_high (n=5) | 8 ± 4% | 9 ± 5% | 9 ± 4% | 8 ± 4% | 9 ± 4% |
| scouts_explore_move_high (n=5) | 4 ± 1% | 4 ± 1% | 4 ± 1% | 4 ± 1% | 4 ± 1% |
| scouts_explore_move_mid (n=5) | 4 ± 1% | 4 ± 2% | 3 ± 1% | 4 ± 1% | 4 ± 1% |
| scouts_explore_move (n=5) | 3 ± 1% | 3 ± 1% | 4 ± 1% | 3 ± 1% | 3 ± 1% |
| scouts_explore (n=5) | 9 ± 3% | 8 ± 3% | 10 ± 4% | 10 ± 3% | 10 ± 2% |
| scouts_move (n=5) | 4 ± 1% | 4 ± 1% | 4 ± 1% | 4 ± 1% | 4 ± 0% |
| random (reference) (n=1) | 21% | 21% | 21% | 21% | 21% |
| oracle (reference) (n=1) | 100% | 100% | 100% | 100% | 100% |
| greedy scout (reference) (n=1) | 36% | 45% | 47% | 50% | 45% |

### Next to the wall

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 31 ± 9% | 33 ± 9% | 35 ± 9% | 36 ± 7% | 31 ± 10% |
| scouts_coverage (n=5) | 15 ± 4% | 17 ± 5% | 23 ± 7% | 29 ± 8% | 19 ± 5% |
| scouts_explore_high (n=5) | 18 ± 8% | 18 ± 7% | 23 ± 8% | 24 ± 7% | 19 ± 8% |
| scouts_explore_move_high (n=5) | 19 ± 8% | 22 ± 8% | 23 ± 8% | 24 ± 8% | 21 ± 9% |
| scouts_explore_move_mid (n=5) | 23 ± 6% | 24 ± 5% | 27 ± 6% | 28 ± 5% | 25 ± 6% |
| scouts_explore_move (n=5) | 23 ± 7% | 28 ± 8% | 31 ± 7% | 34 ± 7% | 30 ± 8% |
| scouts_explore (n=5) | 24 ± 3% | 27 ± 3% | 30 ± 8% | 33 ± 8% | 28 ± 3% |
| scouts_move (n=5) | 22 ± 12% | 26 ± 9% | 30 ± 9% | 35 ± 6% | 28 ± 13% |
| random (reference) (n=1) | 17% | 17% | 17% | 17% | 17% |
| oracle (reference) (n=1) | 25% | 21% | 20% | 21% | 21% |
| greedy scout (reference) (n=1) | 4% | 2% | 2% | 1% | 2% |

### Stale cells re-scanned per scout step

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 1.4 ± 0.2 | 1.3 ± 0.2 | 1.3 ± 0.2 | 1.2 ± 0.2 | 1.2 ± 0.2 |
| scouts_coverage (n=5) | 1.6 ± 0.3 | 1.4 ± 0.3 | 1.3 ± 0.2 | 1.2 ± 0.2 | 1.3 ± 0.2 |
| scouts_explore_high (n=5) | 2.1 ± 0.1 | 1.8 ± 0.2 | 1.7 ± 0.2 | 1.6 ± 0.2 | 1.7 ± 0.2 |
| scouts_explore_move_high (n=5) | 2.3 ± 0.1 | 2.0 ± 0.0 | 1.9 ± 0.0 | 1.8 ± 0.1 | 1.8 ± 0.0 |
| scouts_explore_move_mid (n=5) | 2.0 ± 0.3 | 1.7 ± 0.2 | 1.6 ± 0.2 | 1.5 ± 0.1 | 1.6 ± 0.2 |
| scouts_explore_move (n=5) | 2.1 ± 0.2 | 1.7 ± 0.2 | 1.6 ± 0.1 | 1.5 ± 0.2 | 1.7 ± 0.2 |
| scouts_explore (n=5) | 1.9 ± 0.2 | 1.6 ± 0.1 | 1.6 ± 0.1 | 1.4 ± 0.0 | 1.5 ± 0.1 |
| scouts_move (n=5) | 1.5 ± 0.2 | 1.2 ± 0.1 | 1.2 ± 0.1 | 1.1 ± 0.1 | 1.2 ± 0.1 |
| random (reference) (n=1) | 0.7 | 0.7 | 0.7 | 0.7 | 0.7 |
| oracle (reference) (n=1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| greedy scout (reference) (n=1) | 3.6 | 3.0 | 2.8 | 2.6 | 2.8 |

### Stale cells

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 107 ± 9 | 102 ± 10 | 100 ± 12 | 102 ± 10 | 103 ± 12 |
| scouts_coverage (n=5) | 90 ± 12 | 88 ± 13 | 88 ± 15 | 91 ± 11 | 86 ± 12 |
| scouts_explore_high (n=5) | 69 ± 6 | 61 ± 4 | 64 ± 5 | 63 ± 5 | 60 ± 6 |
| scouts_explore_move_high (n=5) | 71 ± 8 | 63 ± 4 | 60 ± 4 | 61 ± 5 | 59 ± 8 |
| scouts_explore_move_mid (n=5) | 81 ± 10 | 70 ± 11 | 74 ± 11 | 73 ± 10 | 70 ± 12 |
| scouts_explore_move (n=5) | 78 ± 4 | 76 ± 7 | 78 ± 6 | 78 ± 9 | 77 ± 7 |
| scouts_explore (n=5) | 88 ± 5 | 82 ± 2 | 81 ± 5 | 83 ± 2 | 81 ± 1 |
| scouts_move (n=5) | 100 ± 8 | 99 ± 9 | 95 ± 7 | 97 ± 7 | 99 ± 11 |
| random (reference) (n=1) | 130 | 130 | 130 | 130 | 129 |
| oracle (reference) (n=1) | 162 | 162 | 157 | 158 | 159 |
| greedy scout (reference) (n=1) | 82 | 75 | 66 | 66 | 69 |

### Burning cells not in memory

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 34 ± 4% | 35 ± 3% | 36 ± 4% | 35 ± 3% | 39 ± 4% |
| scouts_coverage (n=5) | 28 ± 3% | 31 ± 4% | 33 ± 5% | 33 ± 5% | 36 ± 4% |
| scouts_explore_high (n=5) | 27 ± 2% | 26 ± 2% | 28 ± 3% | 27 ± 2% | 29 ± 2% |
| scouts_explore_move_high (n=5) | 26 ± 4% | 26 ± 2% | 27 ± 1% | 27 ± 2% | 29 ± 2% |
| scouts_explore_move_mid (n=5) | 29 ± 3% | 30 ± 2% | 30 ± 2% | 30 ± 1% | 32 ± 3% |
| scouts_explore_move (n=5) | 27 ± 2% | 30 ± 2% | 32 ± 3% | 31 ± 2% | 34 ± 3% |
| scouts_explore (n=5) | 29 ± 2% | 32 ± 2% | 31 ± 2% | 33 ± 1% | 35 ± 2% |
| scouts_move (n=5) | 33 ± 5% | 36 ± 5% | 35 ± 3% | 37 ± 2% | 40 ± 4% |
| random (reference) (n=1) | 39% | 37% | 38% | 36% | 38% |
| oracle (reference) (n=1) | 40% | 38% | 37% | 39% | 41% |
| greedy scout (reference) (n=1) | 15% | 18% | 17% | 20% | 25% |

### Reports of burnt-out fire

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts_coverage (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts_explore_high (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts_explore_move_high (n=5) | 1 ± 1% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts_explore_move_mid (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts_explore_move (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts_explore (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |
| scouts_move (n=5) | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% | 0 ± 0% |

## Extinguishers

### Fire clusters attended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 40 ± 2% | 37 ± 2% | 36 ± 2% | 32 ± 1% | 32 ± 1% |
| scouts_coverage (n=5) | 42 ± 3% | 37 ± 2% | 35 ± 3% | 31 ± 2% | 33 ± 2% |
| scouts_explore_high (n=5) | 41 ± 4% | 38 ± 2% | 36 ± 2% | 32 ± 2% | 31 ± 0% |
| scouts_explore_move_high (n=5) | 43 ± 2% | 39 ± 3% | 36 ± 1% | 33 ± 2% | 32 ± 2% |
| scouts_explore_move_mid (n=5) | 42 ± 2% | 38 ± 3% | 36 ± 3% | 32 ± 2% | 30 ± 0% |
| scouts_explore_move (n=5) | 40 ± 4% | 38 ± 3% | 36 ± 1% | 33 ± 2% | 31 ± 2% |
| scouts_explore (n=5) | 41 ± 1% | 38 ± 3% | 35 ± 2% | 34 ± 1% | 31 ± 2% |
| scouts_move (n=5) | 41 ± 3% | 38 ± 2% | 36 ± 2% | 32 ± 2% | 31 ± 2% |
| random (reference) (n=1) | 13% | 15% | 15% | 16% | 15% |
| oracle (reference) (n=1) | 43% | 46% | 47% | 49% | 45% |
| greedy scout (reference) (n=1) | 43% | 49% | 49% | 48% | 44% |

### Doubled up while a cluster is unattended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 8 ± 1% | 10 ± 1% | 11 ± 2% | 11 ± 1% | 9 ± 1% |
| scouts_coverage (n=5) | 8 ± 2% | 10 ± 1% | 11 ± 2% | 11 ± 1% | 8 ± 1% |
| scouts_explore_high (n=5) | 8 ± 1% | 10 ± 2% | 11 ± 1% | 11 ± 1% | 8 ± 1% |
| scouts_explore_move_high (n=5) | 10 ± 2% | 10 ± 1% | 10 ± 2% | 11 ± 1% | 8 ± 1% |
| scouts_explore_move_mid (n=5) | 9 ± 2% | 11 ± 1% | 11 ± 2% | 11 ± 1% | 9 ± 1% |
| scouts_explore_move (n=5) | 9 ± 2% | 11 ± 1% | 12 ± 1% | 11 ± 1% | 8 ± 1% |
| scouts_explore (n=5) | 9 ± 1% | 11 ± 1% | 12 ± 2% | 11 ± 1% | 9 ± 1% |
| scouts_move (n=5) | 8 ± 1% | 10 ± 2% | 10 ± 1% | 10 ± 1% | 9 ± 1% |
| random (reference) (n=1) | 5% | 6% | 6% | 6% | 7% |
| oracle (reference) (n=1) | 8% | 12% | 18% | 17% | 11% |
| greedy scout (reference) (n=1) | 9% | 13% | 16% | 19% | 12% |

### Away from every cluster (unattended steps)

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 61 ± 2% | 47 ± 3% | 33 ± 3% | 30 ± 1% | 51 ± 2% |
| scouts_coverage (n=5) | 62 ± 1% | 44 ± 2% | 34 ± 2% | 29 ± 1% | 51 ± 2% |
| scouts_explore_high (n=5) | 66 ± 2% | 47 ± 2% | 35 ± 2% | 29 ± 3% | 50 ± 2% |
| scouts_explore_move_high (n=5) | 64 ± 2% | 44 ± 2% | 32 ± 2% | 29 ± 2% | 52 ± 2% |
| scouts_explore_move_mid (n=5) | 62 ± 5% | 45 ± 3% | 33 ± 4% | 30 ± 1% | 51 ± 2% |
| scouts_explore_move (n=5) | 66 ± 3% | 46 ± 2% | 34 ± 3% | 30 ± 3% | 54 ± 1% |
| scouts_explore (n=5) | 65 ± 4% | 47 ± 2% | 34 ± 2% | 31 ± 2% | 54 ± 3% |
| scouts_move (n=5) | 65 ± 3% | 49 ± 3% | 35 ± 2% | 30 ± 1% | 54 ± 3% |
| random (reference) (n=1) | 61% | 46% | 44% | 38% | 51% |
| oracle (reference) (n=1) | 77% | 60% | 51% | 50% | 67% |
| greedy scout (reference) (n=1) | 77% | 61% | 52% | 47% | 65% |

### Back-and-forth

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 13 ± 4% | 13 ± 4% | 11 ± 3% | 11 ± 2% | 16 ± 4% |
| scouts_coverage (n=5) | 11 ± 2% | 11 ± 2% | 9 ± 2% | 10 ± 2% | 14 ± 2% |
| scouts_explore_high (n=5) | 14 ± 4% | 13 ± 2% | 10 ± 2% | 10 ± 1% | 14 ± 3% |
| scouts_explore_move_high (n=5) | 12 ± 3% | 13 ± 2% | 10 ± 2% | 11 ± 2% | 14 ± 2% |
| scouts_explore_move_mid (n=5) | 10 ± 4% | 11 ± 2% | 9 ± 2% | 9 ± 2% | 13 ± 3% |
| scouts_explore_move (n=5) | 11 ± 2% | 12 ± 2% | 10 ± 2% | 10 ± 2% | 14 ± 4% |
| scouts_explore (n=5) | 10 ± 3% | 11 ± 2% | 9 ± 2% | 9 ± 1% | 13 ± 2% |
| scouts_move (n=5) | 13 ± 4% | 13 ± 3% | 10 ± 2% | 10 ± 2% | 15 ± 3% |
| random (reference) (n=1) | 16% | 16% | 16% | 16% | 16% |
| oracle (reference) (n=1) | 1% | 1% | 1% | 2% | 2% |
| greedy scout (reference) (n=1) | 1% | 1% | 1% | 2% | 2% |

## Houses

### Houses lost, fire started within 1 tile

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 12 ± 4% | 24 ± 8% | 43 ± 6% | 56 ± 6% | 45 ± 11% |
| scouts_coverage (n=5) | 8 ± 6% | 19 ± 5% | 41 ± 8% | 55 ± 7% | 44 ± 19% |
| scouts_explore_high (n=5) | 11 ± 7% | 29 ± 11% | 46 ± 13% | 64 ± 8% | 43 ± 13% |
| scouts_explore_move_high (n=5) | 9 ± 3% | 25 ± 9% | 42 ± 7% | 52 ± 8% | 43 ± 10% |
| scouts_explore_move_mid (n=5) | 9 ± 4% | 24 ± 7% | 39 ± 6% | 52 ± 9% | 51 ± 12% |
| scouts_explore_move (n=5) | 6 ± 3% | 20 ± 7% | 37 ± 8% | 56 ± 11% | 39 ± 3% |
| scouts_explore (n=5) | 9 ± 3% | 23 ± 3% | 36 ± 10% | 55 ± 13% | 32 ± 12% |
| scouts_move (n=5) | 9 ± 7% | 21 ± 15% | 41 ± 7% | 56 ± 7% | 32 ± 13% |
| random (reference) (n=1) | 90% | 96% | 100% | 98% | 87% |
| oracle (reference) (n=1) | 2% | 6% | 12% | 10% | 0% |
| greedy scout (reference) (n=1) | 2% | 2% | 12% | 6% | 0% |

### Houses lost, fire started 2-3 tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 10 ± 8% | 34 ± 10% | 54 ± 11% | 73 ± 9% | 31 ± 7% |
| scouts_coverage (n=5) | 10 ± 10% | 35 ± 14% | 50 ± 13% | 70 ± 10% | 32 ± 8% |
| scouts_explore_high (n=5) | 12 ± 9% | 34 ± 10% | 47 ± 15% | 69 ± 6% | 44 ± 12% |
| scouts_explore_move_high (n=5) | 9 ± 4% | 30 ± 5% | 47 ± 4% | 69 ± 8% | 38 ± 8% |
| scouts_explore_move_mid (n=5) | 8 ± 5% | 37 ± 8% | 48 ± 8% | 67 ± 9% | 40 ± 8% |
| scouts_explore_move (n=5) | 7 ± 2% | 31 ± 8% | 46 ± 10% | 66 ± 9% | 29 ± 6% |
| scouts_explore (n=5) | 7 ± 5% | 28 ± 9% | 46 ± 8% | 67 ± 8% | 31 ± 11% |
| scouts_move (n=5) | 9 ± 5% | 30 ± 9% | 46 ± 8% | 67 ± 8% | 33 ± 5% |
| random (reference) (n=1) | 88% | 97% | 96% | 100% | 94% |
| oracle (reference) (n=1) | 0% | 4% | 12% | 20% | 0% |
| greedy scout (reference) (n=1) | 0% | 2% | 8% | 15% | 0% |

### Houses lost, fire started 4+ tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 10 ± 4% | - | 52 ± 10% | - | 30 ± 6% |
| scouts_coverage (n=5) | 8 ± 7% | - | 51 ± 12% | - | 30 ± 12% |
| scouts_explore_high (n=5) | 4 ± 3% | - | 48 ± 12% | - | 36 ± 11% |
| scouts_explore_move_high (n=5) | 6 ± 3% | - | 48 ± 9% | - | 30 ± 5% |
| scouts_explore_move_mid (n=5) | 8 ± 6% | - | 48 ± 7% | - | 28 ± 8% |
| scouts_explore_move (n=5) | 4 ± 4% | - | 48 ± 9% | - | 21 ± 5% |
| scouts_explore (n=5) | 2 ± 2% | - | 46 ± 13% | - | 24 ± 5% |
| scouts_move (n=5) | 7 ± 5% | - | 44 ± 10% | - | 27 ± 4% |
| random (reference) (n=1) | 84% | - | 100% | - | 86% |
| oracle (reference) (n=1) | 2% | - | 12% | - | 2% |
| greedy scout (reference) (n=1) | 0% | - | 10% | - | 2% |
