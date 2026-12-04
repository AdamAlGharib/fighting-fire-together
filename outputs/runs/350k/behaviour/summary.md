# Behaviour: 50 episodes per scenario from seed 20000

Studies: 350k/message-held-variants, 350k/message-held, 350k/message-vocab, 350k/no-clusters. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.

## Scouts

### Idle

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 33 ± 23% | 33 ± 24% | 30 ± 23% | 32 ± 23% | 34 ± 24% |
| held_pointing (n=5) | 41 ± 26% | 45 ± 25% | 43 ± 27% | 44 ± 25% | 43 ± 25% |
| held_two_symbols (n=5) | 21 ± 16% | 24 ± 16% | 24 ± 16% | 24 ± 16% | 23 ± 16% |
| learned_16_held (n=5) | 25 ± 14% | 27 ± 15% | 26 ± 14% | 27 ± 15% | 26 ± 14% |
| learned_16 (n=5) | 36 ± 14% | 40 ± 13% | 35 ± 14% | 36 ± 15% | 37 ± 12% |
| learned_5 (n=5) | 24 ± 7% | 24 ± 7% | 24 ± 8% | 25 ± 9% | 25 ± 8% |
| memory_critic (n=5) | 20 ± 8% | 25 ± 13% | 23 ± 12% | 27 ± 11% | 25 ± 13% |
| random (reference) (n=1) | 21% | 21% | 21% | 21% | 21% |
| oracle (reference) (n=1) | 100% | 100% | 100% | 100% | 100% |
| greedy scout (reference) (n=1) | 36% | 42% | 44% | 46% | 40% |

### Next to the wall

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 36 ± 11% | 37 ± 13% | 39 ± 10% | 40 ± 10% | 37 ± 12% |
| held_pointing (n=5) | 31 ± 13% | 33 ± 13% | 36 ± 17% | 35 ± 15% | 32 ± 15% |
| held_two_symbols (n=5) | 35 ± 9% | 37 ± 6% | 40 ± 6% | 40 ± 5% | 37 ± 8% |
| learned_16_held (n=5) | 36 ± 15% | 35 ± 14% | 40 ± 14% | 38 ± 17% | 32 ± 14% |
| learned_16 (n=5) | 38 ± 17% | 37 ± 20% | 40 ± 18% | 39 ± 20% | 37 ± 19% |
| learned_5 (n=5) | 41 ± 15% | 42 ± 14% | 41 ± 13% | 42 ± 14% | 41 ± 13% |
| memory_critic (n=5) | 26 ± 8% | 27 ± 10% | 28 ± 12% | 31 ± 11% | 26 ± 12% |
| random (reference) (n=1) | 17% | 17% | 17% | 17% | 17% |
| oracle (reference) (n=1) | 28% | 23% | 25% | 24% | 27% |
| greedy scout (reference) (n=1) | 4% | 3% | 3% | 2% | 2% |

### Stale cells re-scanned per scout step

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 1.1 ± 0.3 | 1.0 ± 0.2 | 1.0 ± 0.2 | 1.0 ± 0.2 | 1.0 ± 0.3 |
| held_pointing (n=5) | 1.1 ± 0.4 | 0.9 ± 0.4 | 0.9 ± 0.4 | 0.9 ± 0.4 | 1.0 ± 0.4 |
| held_two_symbols (n=5) | 1.1 ± 0.4 | 0.9 ± 0.2 | 1.0 ± 0.2 | 0.9 ± 0.2 | 0.9 ± 0.3 |
| learned_16_held (n=5) | 1.2 ± 0.3 | 1.1 ± 0.3 | 1.1 ± 0.2 | 1.0 ± 0.2 | 1.1 ± 0.3 |
| learned_16 (n=5) | 0.9 ± 0.1 | 0.8 ± 0.2 | 0.8 ± 0.1 | 0.8 ± 0.1 | 0.8 ± 0.1 |
| learned_5 (n=5) | 1.2 ± 0.3 | 1.1 ± 0.2 | 1.1 ± 0.3 | 1.0 ± 0.2 | 1.1 ± 0.3 |
| memory_critic (n=5) | 1.9 ± 0.4 | 1.5 ± 0.3 | 1.4 ± 0.3 | 1.2 ± 0.2 | 1.4 ± 0.2 |
| random (reference) (n=1) | 0.8 | 0.7 | 0.7 | 0.7 | 0.7 |
| oracle (reference) (n=1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| greedy scout (reference) (n=1) | 3.8 | 3.2 | 3.1 | 3.0 | 3.3 |

### Stale cells

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 127 ± 23 | 129 ± 20 | 122 ± 21 | 123 ± 18 | 130 ± 25 |
| held_pointing (n=5) | 128 ± 29 | 131 ± 26 | 129 ± 30 | 129 ± 27 | 127 ± 27 |
| held_two_symbols (n=5) | 128 ± 15 | 134 ± 10 | 129 ± 10 | 129 ± 9 | 132 ± 14 |
| learned_16_held (n=5) | 118 ± 20 | 116 ± 18 | 115 ± 17 | 116 ± 18 | 114 ± 19 |
| learned_16 (n=5) | 136 ± 20 | 137 ± 23 | 133 ± 21 | 135 ± 21 | 136 ± 23 |
| learned_5 (n=5) | 128 ± 21 | 126 ± 20 | 122 ± 21 | 124 ± 20 | 129 ± 19 |
| memory_critic (n=5) | 111 ± 10 | 110 ± 11 | 109 ± 11 | 112 ± 8 | 111 ± 10 |
| random (reference) (n=1) | 128 | 128 | 127 | 126 | 128 |
| oracle (reference) (n=1) | 167 | 163 | 161 | 159 | 164 |
| greedy scout (reference) (n=1) | 87 | 79 | 80 | 77 | 76 |

### Burning cells not in memory

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 42 ± 14% | 45 ± 9% | 44 ± 8% | 44 ± 7% | 47 ± 7% |
| held_pointing (n=5) | 41 ± 13% | 48 ± 10% | 48 ± 12% | 47 ± 13% | 48 ± 8% |
| held_two_symbols (n=5) | 37 ± 11% | 45 ± 4% | 47 ± 5% | 48 ± 3% | 47 ± 4% |
| learned_16_held (n=5) | 40 ± 9% | 44 ± 8% | 45 ± 6% | 44 ± 6% | 44 ± 5% |
| learned_16 (n=5) | 42 ± 9% | 44 ± 8% | 45 ± 8% | 48 ± 9% | 48 ± 9% |
| learned_5 (n=5) | 41 ± 8% | 46 ± 5% | 44 ± 7% | 45 ± 7% | 46 ± 8% |
| memory_critic (n=5) | 32 ± 9% | 39 ± 8% | 42 ± 5% | 45 ± 4% | 47 ± 3% |
| random (reference) (n=1) | 41% | 47% | 44% | 45% | 41% |
| oracle (reference) (n=1) | 42% | 40% | 34% | 36% | 42% |
| greedy scout (reference) (n=1) | 17% | 20% | 20% | 23% | 26% |

### Reports of burnt-out fire

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| memory_critic (n=5) | 5 ± 3% | 10 ± 4% | 10 ± 3% | 10 ± 1% | 17 ± 2% |

## Extinguishers

### Fires attended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 23 ± 8% | 24 ± 3% | 28 ± 5% | 28 ± 4% | 23 ± 3% |
| held_pointing (n=5) | 28 ± 4% | 30 ± 5% | 35 ± 5% | 34 ± 3% | 26 ± 4% |
| held_two_symbols (n=5) | 34 ± 5% | 31 ± 4% | 37 ± 3% | 34 ± 3% | 28 ± 5% |
| learned_16_held (n=5) | 25 ± 2% | 28 ± 4% | 34 ± 5% | 32 ± 1% | 25 ± 3% |
| learned_16 (n=5) | 23 ± 3% | 26 ± 2% | 30 ± 3% | 30 ± 3% | 22 ± 4% |
| learned_5 (n=5) | 26 ± 1% | 25 ± 3% | 30 ± 4% | 30 ± 3% | 24 ± 3% |
| memory_critic (n=5) | 45 ± 2% | 47 ± 4% | 48 ± 5% | 44 ± 2% | 38 ± 5% |
| random (reference) (n=1) | 20% | 22% | 24% | 25% | 20% |
| oracle (reference) (n=1) | 44% | 57% | 62% | 63% | 50% |
| greedy scout (reference) (n=1) | 44% | 54% | 62% | 62% | 49% |

### Doubled up while a fire is unattended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 3 ± 1% | 4 ± 1% | 7 ± 1% | 7 ± 2% | 4 ± 1% |
| held_pointing (n=5) | 4 ± 1% | 7 ± 2% | 8 ± 1% | 9 ± 2% | 5 ± 1% |
| held_two_symbols (n=5) | 4 ± 2% | 6 ± 2% | 8 ± 2% | 10 ± 1% | 5 ± 1% |
| learned_16_held (n=5) | 3 ± 1% | 4 ± 1% | 7 ± 2% | 8 ± 0% | 5 ± 1% |
| learned_16 (n=5) | 3 ± 2% | 4 ± 2% | 5 ± 2% | 8 ± 2% | 3 ± 1% |
| learned_5 (n=5) | 3 ± 1% | 4 ± 1% | 5 ± 2% | 7 ± 1% | 4 ± 1% |
| memory_critic (n=5) | 8 ± 2% | 11 ± 2% | 12 ± 2% | 15 ± 2% | 11 ± 2% |
| random (reference) (n=1) | 5% | 7% | 14% | 13% | 5% |
| oracle (reference) (n=1) | 11% | 12% | 12% | 16% | 13% |
| greedy scout (reference) (n=1) | 12% | 13% | 14% | 17% | 13% |

### Away from every fire (unattended steps)

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 83 ± 3% | 77 ± 2% | 67 ± 4% | 64 ± 5% | 78 ± 3% |
| held_pointing (n=5) | 82 ± 2% | 73 ± 4% | 66 ± 4% | 63 ± 3% | 78 ± 3% |
| held_two_symbols (n=5) | 78 ± 4% | 74 ± 2% | 64 ± 3% | 61 ± 1% | 76 ± 4% |
| learned_16_held (n=5) | 83 ± 2% | 76 ± 3% | 66 ± 3% | 65 ± 1% | 78 ± 2% |
| learned_16 (n=5) | 84 ± 2% | 77 ± 2% | 67 ± 3% | 65 ± 3% | 79 ± 3% |
| learned_5 (n=5) | 81 ± 2% | 76 ± 2% | 66 ± 3% | 62 ± 2% | 77 ± 2% |
| memory_critic (n=5) | 74 ± 2% | 65 ± 3% | 59 ± 2% | 52 ± 4% | 68 ± 3% |
| random (reference) (n=1) | 78% | 68% | 55% | 53% | 74% |
| oracle (reference) (n=1) | 72% | 65% | 65% | 57% | 68% |
| greedy scout (reference) (n=1) | 72% | 65% | 63% | 57% | 68% |

### Back-and-forth

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 23 ± 6% | 28 ± 5% | 25 ± 4% | 29 ± 4% | 29 ± 5% |
| held_pointing (n=5) | 17 ± 4% | 23 ± 4% | 22 ± 6% | 24 ± 5% | 22 ± 5% |
| held_two_symbols (n=5) | 17 ± 7% | 24 ± 8% | 23 ± 8% | 29 ± 8% | 26 ± 11% |
| learned_16_held (n=5) | 17 ± 5% | 20 ± 3% | 20 ± 4% | 23 ± 4% | 21 ± 5% |
| learned_16 (n=5) | 24 ± 4% | 29 ± 5% | 29 ± 5% | 32 ± 5% | 30 ± 6% |
| learned_5 (n=5) | 19 ± 6% | 27 ± 9% | 24 ± 8% | 28 ± 8% | 27 ± 9% |
| memory_critic (n=5) | 8 ± 3% | 11 ± 2% | 10 ± 3% | 13 ± 5% | 12 ± 3% |
| random (reference) (n=1) | 16% | 16% | 16% | 16% | 16% |
| oracle (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |
| greedy scout (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |

## Houses

### Houses lost, fire started 2-3 tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 20 ± 10% | 33 ± 7% | 52 ± 10% | 60 ± 13% | 41 ± 7% |
| held_pointing (n=5) | 20 ± 5% | 30 ± 3% | 44 ± 6% | 53 ± 11% | 32 ± 6% |
| held_two_symbols (n=5) | 11 ± 3% | 26 ± 6% | 34 ± 10% | 51 ± 8% | 32 ± 7% |
| learned_16_held (n=5) | 22 ± 6% | 27 ± 3% | 44 ± 12% | 54 ± 5% | 34 ± 8% |
| learned_16 (n=5) | 16 ± 3% | 28 ± 7% | 43 ± 9% | 51 ± 9% | 31 ± 11% |
| learned_5 (n=5) | 20 ± 4% | 34 ± 5% | 50 ± 10% | 60 ± 5% | 41 ± 3% |
| memory_critic (n=5) | 4 ± 3% | 10 ± 5% | 19 ± 9% | 34 ± 11% | 23 ± 4% |
| random (reference) (n=1) | 38% | 64% | 82% | 89% | 48% |
| oracle (reference) (n=1) | 0% | 1% | 4% | 5% | 4% |
| greedy scout (reference) (n=1) | 0% | 2% | 6% | 5% | 4% |

### Houses lost, fire started 4+ tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| held_no_position (n=5) | 9 ± 2% | 27 ± 12% | 49 ± 8% | 49 ± 15% | 19 ± 5% |
| held_pointing (n=5) | 8 ± 3% | 24 ± 8% | 38 ± 7% | 42 ± 10% | 14 ± 2% |
| held_two_symbols (n=5) | 5 ± 3% | 14 ± 6% | 33 ± 8% | 41 ± 5% | 13 ± 4% |
| learned_16_held (n=5) | 8 ± 3% | 24 ± 7% | 41 ± 8% | 50 ± 4% | 12 ± 3% |
| learned_16 (n=5) | 7 ± 4% | 22 ± 8% | 40 ± 5% | 53 ± 9% | 15 ± 5% |
| learned_5 (n=5) | 12 ± 3% | 23 ± 5% | 43 ± 7% | 46 ± 5% | 17 ± 4% |
| memory_critic (n=5) | 1 ± 1% | 6 ± 5% | 18 ± 8% | 33 ± 9% | 5 ± 2% |
| random (reference) (n=1) | 27% | 54% | 73% | 76% | 33% |
| oracle (reference) (n=1) | 0% | 2% | 1% | 0% | 0% |
| greedy scout (reference) (n=1) | 0% | 2% | 1% | 0% | 0% |
