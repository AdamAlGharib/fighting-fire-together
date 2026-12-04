# Behaviour: 50 episodes per scenario from seed 20000

Studies: 350k/communication. Definitions: `studies/behaviour.py`. Mean ± sd over seeds.

## Scouts

### Idle

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 54 ± 22% | 56 ± 24% | 59 ± 23% | 59 ± 22% | 53 ± 24% |
| ippo_learned (n=5) | 53 ± 26% | 55 ± 27% | 54 ± 26% | 53 ± 28% | 54 ± 28% |
| ippo_none (n=5) | 49 ± 17% | 51 ± 18% | 52 ± 19% | 52 ± 20% | 48 ± 17% |
| mappo_hand (n=5) | 20 ± 8% | 25 ± 13% | 23 ± 12% | 27 ± 11% | 25 ± 13% |
| mappo_learned (n=5) | 36 ± 14% | 40 ± 13% | 35 ± 14% | 36 ± 15% | 37 ± 12% |
| mappo_none (n=5) | 32 ± 21% | 33 ± 22% | 32 ± 20% | 33 ± 20% | 32 ± 22% |
| qmix_hand (n=5) | 29 ± 15% | 29 ± 16% | 28 ± 15% | 29 ± 16% | 30 ± 16% |
| qmix_learned (n=5) | 46 ± 23% | 48 ± 20% | 46 ± 21% | 45 ± 22% | 46 ± 21% |
| qmix_none (n=5) | 36 ± 30% | 40 ± 30% | 41 ± 29% | 42 ± 29% | 37 ± 32% |
| random (reference) (n=1) | 21% | 21% | 21% | 21% | 21% |
| oracle (reference) (n=1) | 100% | 100% | 100% | 100% | 100% |
| greedy scout (reference) (n=1) | 36% | 42% | 44% | 46% | 40% |

### Next to the wall

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 44 ± 8% | 41 ± 9% | 45 ± 8% | 44 ± 10% | 41 ± 11% |
| ippo_learned (n=5) | 68 ± 22% | 67 ± 23% | 68 ± 22% | 67 ± 22% | 68 ± 23% |
| ippo_none (n=5) | 52 ± 12% | 52 ± 12% | 53 ± 13% | 53 ± 13% | 52 ± 14% |
| mappo_hand (n=5) | 26 ± 8% | 27 ± 10% | 28 ± 12% | 31 ± 11% | 26 ± 12% |
| mappo_learned (n=5) | 38 ± 17% | 37 ± 20% | 40 ± 18% | 39 ± 20% | 37 ± 19% |
| mappo_none (n=5) | 32 ± 13% | 32 ± 14% | 30 ± 15% | 30 ± 13% | 28 ± 13% |
| qmix_hand (n=5) | 21 ± 17% | 21 ± 20% | 21 ± 19% | 22 ± 20% | 19 ± 18% |
| qmix_learned (n=5) | 46 ± 12% | 49 ± 15% | 53 ± 16% | 53 ± 16% | 48 ± 12% |
| qmix_none (n=5) | 63 ± 16% | 68 ± 13% | 69 ± 11% | 71 ± 10% | 66 ± 16% |
| random (reference) (n=1) | 17% | 17% | 17% | 17% | 17% |
| oracle (reference) (n=1) | 28% | 23% | 25% | 24% | 27% |
| greedy scout (reference) (n=1) | 4% | 3% | 3% | 2% | 2% |

### Stale cells re-scanned per scout step

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 0.7 ± 0.4 | 0.6 ± 0.4 | 0.6 ± 0.4 | 0.6 ± 0.4 | 0.7 ± 0.4 |
| ippo_learned (n=5) | 0.5 ± 0.1 | 0.5 ± 0.2 | 0.5 ± 0.2 | 0.5 ± 0.3 | 0.5 ± 0.2 |
| ippo_none (n=5) | 0.4 ± 0.1 | 0.3 ± 0.1 | 0.4 ± 0.2 | 0.4 ± 0.2 | 0.4 ± 0.1 |
| mappo_hand (n=5) | 1.9 ± 0.4 | 1.5 ± 0.3 | 1.4 ± 0.3 | 1.2 ± 0.2 | 1.4 ± 0.2 |
| mappo_learned (n=5) | 0.9 ± 0.1 | 0.8 ± 0.2 | 0.8 ± 0.1 | 0.8 ± 0.1 | 0.8 ± 0.1 |
| mappo_none (n=5) | 0.8 ± 0.5 | 0.7 ± 0.6 | 0.7 ± 0.4 | 0.6 ± 0.5 | 0.7 ± 0.5 |
| qmix_hand (n=5) | 0.9 ± 0.3 | 0.8 ± 0.1 | 0.7 ± 0.1 | 0.7 ± 0.1 | 0.7 ± 0.1 |
| qmix_learned (n=5) | 0.7 ± 0.2 | 0.6 ± 0.2 | 0.6 ± 0.2 | 0.6 ± 0.2 | 0.6 ± 0.2 |
| qmix_none (n=5) | 0.6 ± 0.2 | 0.5 ± 0.2 | 0.5 ± 0.2 | 0.4 ± 0.1 | 0.5 ± 0.2 |
| random (reference) (n=1) | 0.8 | 0.7 | 0.7 | 0.7 | 0.7 |
| oracle (reference) (n=1) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| greedy scout (reference) (n=1) | 3.8 | 3.2 | 3.1 | 3.0 | 3.3 |

### Stale cells

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 164 ± 30 | 161 ± 31 | 162 ± 31 | 160 ± 28 | 158 ± 34 |
| ippo_learned (n=5) | 185 ± 7 | 182 ± 9 | 179 ± 12 | 177 ± 16 | 185 ± 10 |
| ippo_none (n=5) | 193 ± 21 | 193 ± 16 | 190 ± 13 | 187 ± 10 | 188 ± 13 |
| mappo_hand (n=5) | 111 ± 10 | 110 ± 11 | 109 ± 11 | 112 ± 8 | 111 ± 10 |
| mappo_learned (n=5) | 136 ± 20 | 137 ± 23 | 133 ± 21 | 135 ± 21 | 136 ± 23 |
| mappo_none (n=5) | 147 ± 24 | 148 ± 30 | 144 ± 25 | 146 ± 22 | 148 ± 27 |
| qmix_hand (n=5) | 144 ± 9 | 143 ± 9 | 140 ± 10 | 142 ± 9 | 142 ± 8 |
| qmix_learned (n=5) | 159 ± 14 | 161 ± 13 | 158 ± 18 | 159 ± 18 | 163 ± 14 |
| qmix_none (n=5) | 174 ± 21 | 178 ± 20 | 177 ± 18 | 178 ± 15 | 179 ± 21 |
| random (reference) (n=1) | 128 | 128 | 127 | 126 | 128 |
| oracle (reference) (n=1) | 167 | 163 | 161 | 159 | 164 |
| greedy scout (reference) (n=1) | 87 | 79 | 80 | 77 | 76 |

### Burning cells not in memory

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 57 ± 14% | 55 ± 12% | 57 ± 10% | 57 ± 8% | 54 ± 10% |
| ippo_learned (n=5) | 62 ± 7% | 60 ± 7% | 60 ± 6% | 58 ± 6% | 59 ± 3% |
| ippo_none (n=5) | 64 ± 12% | 62 ± 6% | 62 ± 5% | 61 ± 4% | 57 ± 5% |
| mappo_hand (n=5) | 32 ± 9% | 39 ± 8% | 42 ± 5% | 45 ± 4% | 47 ± 3% |
| mappo_learned (n=5) | 42 ± 9% | 44 ± 8% | 45 ± 8% | 48 ± 9% | 48 ± 9% |
| mappo_none (n=5) | 49 ± 13% | 48 ± 12% | 49 ± 10% | 50 ± 8% | 48 ± 7% |
| qmix_hand (n=5) | 47 ± 9% | 53 ± 6% | 51 ± 6% | 55 ± 5% | 58 ± 5% |
| qmix_learned (n=5) | 55 ± 11% | 58 ± 4% | 61 ± 7% | 60 ± 8% | 64 ± 5% |
| qmix_none (n=5) | 56 ± 9% | 60 ± 8% | 59 ± 7% | 63 ± 5% | 65 ± 7% |
| random (reference) (n=1) | 41% | 47% | 44% | 45% | 41% |
| oracle (reference) (n=1) | 42% | 40% | 34% | 36% | 42% |
| greedy scout (reference) (n=1) | 17% | 20% | 20% | 23% | 26% |

### Reports of burnt-out fire

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 21 ± 6% | 18 ± 4% | 14 ± 3% | 14 ± 3% | 19 ± 3% |
| mappo_hand (n=5) | 5 ± 3% | 10 ± 4% | 10 ± 3% | 10 ± 1% | 17 ± 2% |
| qmix_hand (n=5) | 13 ± 10% | 17 ± 3% | 14 ± 4% | 13 ± 3% | 18 ± 3% |

## Extinguishers

### Fires attended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 26 ± 6% | 28 ± 7% | 30 ± 7% | 29 ± 6% | 27 ± 4% |
| ippo_learned (n=5) | 16 ± 4% | 20 ± 2% | 23 ± 3% | 23 ± 2% | 19 ± 2% |
| ippo_none (n=5) | 16 ± 4% | 19 ± 3% | 22 ± 3% | 23 ± 2% | 19 ± 3% |
| mappo_hand (n=5) | 45 ± 2% | 47 ± 4% | 48 ± 5% | 44 ± 2% | 38 ± 5% |
| mappo_learned (n=5) | 23 ± 3% | 26 ± 2% | 30 ± 3% | 30 ± 3% | 22 ± 4% |
| mappo_none (n=5) | 26 ± 4% | 28 ± 4% | 34 ± 4% | 32 ± 3% | 24 ± 2% |
| qmix_hand (n=5) | 33 ± 9% | 35 ± 6% | 40 ± 7% | 38 ± 4% | 29 ± 3% |
| qmix_learned (n=5) | 23 ± 6% | 30 ± 4% | 33 ± 6% | 30 ± 4% | 22 ± 4% |
| qmix_none (n=5) | 25 ± 4% | 30 ± 4% | 35 ± 5% | 35 ± 2% | 23 ± 4% |
| random (reference) (n=1) | 20% | 22% | 24% | 25% | 20% |
| oracle (reference) (n=1) | 44% | 57% | 62% | 63% | 50% |
| greedy scout (reference) (n=1) | 44% | 54% | 62% | 62% | 49% |

### Doubled up while a fire is unattended

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 6 ± 3% | 6 ± 2% | 8 ± 1% | 9 ± 2% | 7 ± 2% |
| ippo_learned (n=5) | 2 ± 1% | 5 ± 2% | 10 ± 2% | 10 ± 3% | 5 ± 1% |
| ippo_none (n=5) | 2 ± 1% | 5 ± 1% | 10 ± 2% | 10 ± 3% | 5 ± 3% |
| mappo_hand (n=5) | 8 ± 2% | 11 ± 2% | 12 ± 2% | 15 ± 2% | 11 ± 2% |
| mappo_learned (n=5) | 3 ± 2% | 4 ± 2% | 5 ± 2% | 8 ± 2% | 3 ± 1% |
| mappo_none (n=5) | 3 ± 1% | 5 ± 2% | 8 ± 3% | 8 ± 2% | 4 ± 1% |
| qmix_hand (n=5) | 4 ± 2% | 6 ± 1% | 7 ± 3% | 9 ± 1% | 5 ± 2% |
| qmix_learned (n=5) | 3 ± 1% | 5 ± 1% | 7 ± 2% | 8 ± 2% | 4 ± 1% |
| qmix_none (n=5) | 3 ± 2% | 5 ± 1% | 8 ± 2% | 9 ± 1% | 4 ± 1% |
| random (reference) (n=1) | 5% | 7% | 14% | 13% | 5% |
| oracle (reference) (n=1) | 11% | 12% | 12% | 16% | 13% |
| greedy scout (reference) (n=1) | 12% | 13% | 14% | 17% | 13% |

### Away from every fire (unattended steps)

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 80 ± 3% | 75 ± 4% | 66 ± 4% | 61 ± 4% | 75 ± 3% |
| ippo_learned (n=5) | 84 ± 2% | 72 ± 1% | 61 ± 3% | 57 ± 2% | 74 ± 2% |
| ippo_none (n=5) | 84 ± 3% | 72 ± 4% | 61 ± 3% | 57 ± 3% | 73 ± 2% |
| mappo_hand (n=5) | 74 ± 2% | 65 ± 3% | 59 ± 2% | 52 ± 4% | 68 ± 3% |
| mappo_learned (n=5) | 84 ± 2% | 77 ± 2% | 67 ± 3% | 65 ± 3% | 79 ± 3% |
| mappo_none (n=5) | 82 ± 2% | 75 ± 3% | 64 ± 4% | 63 ± 2% | 78 ± 2% |
| qmix_hand (n=5) | 81 ± 3% | 74 ± 2% | 69 ± 3% | 66 ± 2% | 77 ± 3% |
| qmix_learned (n=5) | 85 ± 4% | 77 ± 3% | 70 ± 4% | 70 ± 4% | 81 ± 4% |
| qmix_none (n=5) | 81 ± 4% | 76 ± 2% | 66 ± 3% | 64 ± 2% | 78 ± 2% |
| random (reference) (n=1) | 78% | 68% | 55% | 53% | 74% |
| oracle (reference) (n=1) | 72% | 65% | 65% | 57% | 68% |
| greedy scout (reference) (n=1) | 72% | 65% | 63% | 57% | 68% |

### Back-and-forth

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 30 ± 8% | 35 ± 14% | 33 ± 12% | 36 ± 11% | 33 ± 11% |
| ippo_learned (n=5) | 32 ± 20% | 37 ± 22% | 37 ± 20% | 39 ± 20% | 37 ± 21% |
| ippo_none (n=5) | 31 ± 17% | 34 ± 19% | 32 ± 18% | 35 ± 19% | 37 ± 21% |
| mappo_hand (n=5) | 8 ± 3% | 11 ± 2% | 10 ± 3% | 13 ± 5% | 12 ± 3% |
| mappo_learned (n=5) | 24 ± 4% | 29 ± 5% | 29 ± 5% | 32 ± 5% | 30 ± 6% |
| mappo_none (n=5) | 22 ± 5% | 30 ± 9% | 26 ± 4% | 30 ± 7% | 32 ± 7% |
| qmix_hand (n=5) | 15 ± 8% | 18 ± 6% | 16 ± 6% | 19 ± 6% | 20 ± 6% |
| qmix_learned (n=5) | 19 ± 13% | 23 ± 14% | 20 ± 12% | 23 ± 13% | 25 ± 14% |
| qmix_none (n=5) | 16 ± 5% | 22 ± 6% | 17 ± 5% | 21 ± 7% | 20 ± 5% |
| random (reference) (n=1) | 16% | 16% | 16% | 16% | 16% |
| oracle (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |
| greedy scout (reference) (n=1) | 0% | 1% | 1% | 1% | 2% |

## Houses

### Houses lost, fire started 2-3 tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 17 ± 6% | 32 ± 14% | 46 ± 17% | 59 ± 14% | 29 ± 8% |
| ippo_learned (n=5) | 32 ± 13% | 56 ± 15% | 72 ± 10% | 80 ± 11% | 48 ± 10% |
| ippo_none (n=5) | 30 ± 3% | 57 ± 5% | 64 ± 6% | 81 ± 8% | 61 ± 10% |
| mappo_hand (n=5) | 4 ± 3% | 10 ± 5% | 19 ± 9% | 34 ± 11% | 23 ± 4% |
| mappo_learned (n=5) | 16 ± 3% | 28 ± 7% | 43 ± 9% | 51 ± 9% | 31 ± 11% |
| mappo_none (n=5) | 17 ± 5% | 29 ± 8% | 42 ± 16% | 52 ± 10% | 36 ± 6% |
| qmix_hand (n=5) | 6 ± 5% | 14 ± 4% | 28 ± 8% | 30 ± 5% | 18 ± 4% |
| qmix_learned (n=5) | 13 ± 6% | 19 ± 4% | 25 ± 9% | 34 ± 9% | 26 ± 4% |
| qmix_none (n=5) | 14 ± 3% | 19 ± 4% | 31 ± 8% | 39 ± 4% | 26 ± 5% |
| random (reference) (n=1) | 38% | 64% | 82% | 89% | 48% |
| oracle (reference) (n=1) | 0% | 1% | 4% | 5% | 4% |
| greedy scout (reference) (n=1) | 0% | 2% | 6% | 5% | 4% |

### Houses lost, fire started 4+ tiles away

| study | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|
| ippo_hand (n=5) | 9 ± 3% | 25 ± 14% | 44 ± 13% | 53 ± 22% | 15 ± 4% |
| ippo_learned (n=5) | 18 ± 7% | 45 ± 17% | 65 ± 15% | 72 ± 20% | 35 ± 11% |
| ippo_none (n=5) | 18 ± 3% | 44 ± 6% | 66 ± 6% | 70 ± 7% | 34 ± 4% |
| mappo_hand (n=5) | 1 ± 1% | 6 ± 5% | 18 ± 8% | 33 ± 9% | 5 ± 2% |
| mappo_learned (n=5) | 7 ± 4% | 22 ± 8% | 40 ± 5% | 53 ± 9% | 15 ± 5% |
| mappo_none (n=5) | 7 ± 5% | 21 ± 12% | 39 ± 11% | 44 ± 12% | 13 ± 3% |
| qmix_hand (n=5) | 2 ± 3% | 12 ± 7% | 16 ± 6% | 24 ± 10% | 6 ± 3% |
| qmix_learned (n=5) | 3 ± 3% | 15 ± 12% | 25 ± 8% | 32 ± 18% | 10 ± 4% |
| qmix_none (n=5) | 6 ± 3% | 18 ± 7% | 28 ± 8% | 37 ± 12% | 14 ± 5% |
| random (reference) (n=1) | 27% | 54% | 73% | 76% | 33% |
| oracle (reference) (n=1) | 0% | 2% | 1% | 0% | 0% |
| greedy scout (reference) (n=1) | 0% | 2% | 1% | 0% | 0% |
