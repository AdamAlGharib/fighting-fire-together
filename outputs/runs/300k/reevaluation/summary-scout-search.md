# Re-evaluation: 100 episodes per scenario from seed 20000

Studies: 300k/scout-search. Unseen: spread rates never trained on; random layout: three fires at random tiles (trained only by curricula that include it). '-': not evaluated for that run (re-evaluated before the scenario was added).

## Contained (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 97 ± 2% | 85 ± 3% | 52 ± 11% | 75 ± 9% | 49 ± 7% | 23 ± 7% | 58 ± 8% | 46 ± 6% |
| scouts_coverage (n=5) | 98 ± 1% | 88 ± 7% | 60 ± 9% | 80 ± 4% | 49 ± 7% | 30 ± 9% | 62 ± 4% | 49 ± 9% |
| scouts_explore_high (n=5) | 98 ± 4% | 87 ± 8% | 58 ± 11% | 82 ± 7% | 50 ± 12% | 28 ± 6% | 61 ± 8% | 49 ± 10% |
| scouts_explore_move_high (n=5) | 98 ± 2% | 92 ± 3% | 63 ± 7% | 81 ± 6% | 54 ± 8% | 29 ± 6% | 62 ± 8% | 46 ± 3% |
| scouts_explore_move_mid (n=5) | 98 ± 3% | 88 ± 8% | 58 ± 9% | 76 ± 10% | 50 ± 11% | 29 ± 9% | 58 ± 10% | 46 ± 8% |
| scouts_explore_move (n=5) | 99 ± 2% | 93 ± 4% | 66 ± 8% | 83 ± 8% | 55 ± 8% | 31 ± 9% | 65 ± 10% | 54 ± 8% |
| scouts_explore (n=5) | 98 ± 5% | 90 ± 8% | 65 ± 9% | 80 ± 13% | 53 ± 14% | 30 ± 9% | 62 ± 12% | 51 ± 9% |
| scouts_move (n=5) | 96 ± 8% | 89 ± 10% | 63 ± 12% | 77 ± 13% | 57 ± 11% | 28 ± 9% | 63 ± 10% | 47 ± 11% |
| random (reference) | 25% | 2% | 0% | 11% | 1% | 0% | 7% | 1% |
| oracle (reference) | 100% | 100% | 99% | 99% | 97% | 93% | 99% | 99% |

## Houses saved per episode (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 2.99 ± 0.01 | 2.73 ± 0.09 | 2.09 ± 0.27 | 2.46 ± 0.24 | 1.67 ± 0.17 | 1.03 ± 0.18 | 1.88 ± 0.20 | 2.08 ± 0.12 |
| scouts_coverage (n=5) | 3.00 ± 0.00 | 2.78 ± 0.19 | 2.18 ± 0.32 | 2.66 ± 0.13 | 1.74 ± 0.25 | 1.24 ± 0.28 | 2.04 ± 0.16 | 2.12 ± 0.22 |
| scouts_explore_high (n=5) | 2.99 ± 0.01 | 2.76 ± 0.12 | 2.14 ± 0.37 | 2.60 ± 0.19 | 1.72 ± 0.35 | 1.04 ± 0.19 | 1.93 ± 0.20 | 2.01 ± 0.29 |
| scouts_explore_move_high (n=5) | 3.00 ± 0.00 | 2.79 ± 0.08 | 2.23 ± 0.16 | 2.64 ± 0.14 | 1.80 ± 0.19 | 1.19 ± 0.18 | 2.02 ± 0.19 | 2.08 ± 0.12 |
| scouts_explore_move_mid (n=5) | 2.99 ± 0.01 | 2.77 ± 0.08 | 2.12 ± 0.20 | 2.52 ± 0.13 | 1.71 ± 0.25 | 1.17 ± 0.28 | 1.91 ± 0.30 | 2.03 ± 0.20 |
| scouts_explore_move (n=5) | 2.99 ± 0.01 | 2.87 ± 0.06 | 2.30 ± 0.19 | 2.65 ± 0.15 | 1.87 ± 0.18 | 1.21 ± 0.24 | 2.05 ± 0.24 | 2.22 ± 0.17 |
| scouts_explore (n=5) | 2.99 ± 0.01 | 2.83 ± 0.07 | 2.28 ± 0.14 | 2.66 ± 0.17 | 1.85 ± 0.23 | 1.20 ± 0.14 | 2.03 ± 0.27 | 2.24 ± 0.11 |
| scouts_move (n=5) | 3.00 ± 0.00 | 2.79 ± 0.16 | 2.28 ± 0.24 | 2.55 ± 0.30 | 1.92 ± 0.27 | 1.14 ± 0.25 | 2.04 ± 0.28 | 2.12 ± 0.11 |
| random (reference) | 2.63 | 0.37 | 0.10 | 0.49 | 0.08 | 0.02 | 0.33 | 0.33 |
| oracle (reference) | 3.00 | 2.97 | 2.91 | 3.00 | 2.76 | 2.65 | 3.00 | 2.96 |

## Per seed: contained out of 100

- `memory_critic` (seeds 7/8/9/10/11): 1@0.03 95/99/95/100/96, 2@0.05 87/82/82/89/83, 3@0.06 54/58/42/39/65, random@0.08 84/81/68/63/79, 2@0.08 49/53/39/45/58, 3@0.08 22/31/17/17/30, random@0.1 66/59/52/48/64, random3@0.06 52/49/41/38/49
- `scouts_coverage` (seeds 7/8/9/10/11): 1@0.03 98/99/97/97/100, 2@0.05 84/77/92/92/93, 3@0.06 60/46/69/61/64, random@0.08 76/76/84/83/83, 2@0.08 50/39/56/44/54, 3@0.08 28/21/44/24/34, random@0.1 55/63/64/61/66, random3@0.06 45/45/64/49/42
- `scouts_explore_high` (seeds 7/8/9/10/11): 1@0.03 99/99/90/100/100, 2@0.05 86/93/73/93/88, 3@0.06 55/66/41/59/68, random@0.08 82/93/73/84/80, 2@0.08 47/64/33/56/48, 3@0.08 23/32/24/37/23, random@0.1 59/65/49/69/64, random3@0.06 44/62/37/46/57
- `scouts_explore_move_high` (seeds 7/8/9/10/11): 1@0.03 100/99/98/99/96, 2@0.05 93/95/93/90/87, 3@0.06 70/72/58/61/55, random@0.08 88/83/82/73/78, 2@0.08 64/58/48/57/45, 3@0.08 29/40/27/26/24, random@0.1 67/63/70/56/52, random3@0.06 47/42/47/50/43
- `scouts_explore_move_mid` (seeds 7/8/9/10/11): 1@0.03 100/98/94/100/100, 2@0.05 95/85/77/89/95, 3@0.06 58/53/47/65/69, random@0.08 82/70/62/84/84, 2@0.08 50/46/34/59/60, 3@0.08 23/27/18/42/33, random@0.1 61/48/46/64/69, random3@0.06 47/35/41/51/54
- `scouts_explore_move` (seeds 7/8/9/10/11): 1@0.03 97/99/100/97/100, 2@0.05 93/90/98/94/89, 3@0.06 72/61/73/70/55, random@0.08 86/70/90/86/81, 2@0.08 56/50/67/55/45, 3@0.08 33/25/45/30/20, random@0.1 68/52/79/64/61, random3@0.06 53/48/61/65/45
- `scouts_explore` (seeds 7/8/9/10/11): 1@0.03 88/100/100/100/100, 2@0.05 76/93/94/88/98, 3@0.06 59/70/68/53/75, random@0.08 59/86/90/80/87, 2@0.08 34/56/64/46/67, 3@0.08 18/33/37/24/39, random@0.1 42/67/71/60/69, random3@0.06 36/51/54/55/60
- `scouts_move` (seeds 7/8/9/10/11): 1@0.03 82/99/100/97/100, 2@0.05 75/99/96/82/94, 3@0.06 48/70/69/53/75, random@0.08 61/80/92/67/86, 2@0.08 43/65/68/47/62, 3@0.08 18/35/33/19/34, random@0.1 54/68/73/50/71, random3@0.06 33/51/62/42/48

## Paired differences: contained (points; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `scouts_move` − `memory_critic` | -1 ± 10 (2/2) | +5 ± 19 (3/2) | +11 ± 17 (4/1) | +2 ± 24 (3/2) | +8 ± 19 (4/1) | +4 ± 10 (4/1) | +5 ± 17 (4/1) | +1 ± 20 (3/2) |
| `scouts_explore` − `memory_critic` | +1 ± 7 (3/1) | +5 ± 16 (3/2) | **+13 ± 11** (5/0) | +5 ± 26 (4/1) | +5 ± 21 (4/1) | +7 ± 13 (4/1) | +4 ± 23 (4/1) | +5 ± 19 (4/1) |
| `scouts_explore_move` − `memory_critic` | +2 ± 5 (3/1) | **+8 ± 6** (5/0) | +15 ± 26 (4/1) | +8 ± 21 (4/1) | +6 ± 22 (3/2) | +7 ± 22 (3/2) | +7 ± 20 (3/2) | +9 ± 20 (3/2) |
| `scouts_explore_high` − `memory_critic` | +1 ± 5 (2/1) | +2 ± 11 (3/2) | +6 ± 12 (4/1) | +7 ± 13 (4/1) | +1 ± 14 (2/3) | +4 ± 14 (4/1) | +3 ± 16 (2/2) | +3 ± 13 (3/2) |
| `scouts_coverage` − `memory_critic` | +1 ± 4 (3/1) | +3 ± 10 (3/2) | +8 ± 23 (3/2) | +5 ± 18 (3/2) | -0 ± 16 (2/3) | +7 ± 19 (4/1) | +4 ± 14 (4/1) | +3 ± 19 (2/3) |
| `scouts_explore_move_mid` − `memory_critic` | +1 ± 4 (2/2) | +4 ± 9 (3/1) | +7 ± 16 (4/1) | +1 ± 18 (2/3) | +1 ± 12 (3/2) | +5 ± 16 (4/1) | -0 ± 15 (2/3) | -0 ± 14 (2/2) |
| `scouts_explore_move_high` − `memory_critic` | +1 ± 4 (2/1) | +7 ± 7 (5/0) | +12 ± 18 (4/1) | +6 ± 9 (4/1) | +6 ± 16 (4/1) | +6 ± 10 (4/1) | +4 ± 16 (4/1) | -0 ± 12 (2/3) |

## Paired differences: houses saved per episode (houses; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `scouts_move` − `memory_critic` | +0.00 ± 0.01 (2/0) | +0.06 ± 0.32 (3/2) | +0.19 ± 0.30 (4/1) | +0.08 ± 0.61 (4/1) | +0.25 ± 0.43 (4/1) | +0.11 ± 0.25 (4/1) | +0.16 ± 0.46 (4/1) | +0.05 ± 0.24 (3/2) |
| `scouts_explore` − `memory_critic` | +0.00 ± 0.01 (1/1) | +0.10 ± 0.15 (4/1) | +0.19 ± 0.25 (4/1) | +0.20 ± 0.50 (4/1) | +0.19 ± 0.36 (4/1) | +0.17 ± 0.19 (5/0) | +0.15 ± 0.61 (4/1) | +0.17 ± 0.26 (4/1) |
| `scouts_explore_move` − `memory_critic` | +0.00 ± 0.02 (2/1) | +0.14 ± 0.16 (4/1) | +0.21 ± 0.61 (4/1) | +0.19 ± 0.46 (3/2) | +0.20 ± 0.48 (4/1) | +0.18 ± 0.51 (3/2) | +0.17 ± 0.49 (2/3) | +0.15 ± 0.36 (4/1) |
| `scouts_explore_high` − `memory_critic` | +0.00 ± 0.02 (2/2) | +0.03 ± 0.21 (3/2) | +0.04 ± 0.60 (3/2) | +0.13 ± 0.36 (3/2) | +0.05 ± 0.53 (3/2) | +0.01 ± 0.43 (2/3) | +0.05 ± 0.40 (2/3) | -0.07 ± 0.48 (2/3) |
| `scouts_coverage` − `memory_critic` | +0.01 ± 0.01 (2/0) | +0.05 ± 0.19 (4/1) | +0.08 ± 0.52 (3/2) | +0.20 ± 0.45 (3/2) | +0.07 ± 0.40 (3/2) | +0.21 ± 0.46 (3/1) | +0.16 ± 0.46 (4/1) | +0.04 ± 0.29 (2/3) |
| `scouts_explore_move_mid` − `memory_critic` | -0.00 ± 0.03 (2/2) | +0.04 ± 0.10 (3/2) | +0.02 ± 0.43 (2/3) | +0.05 ± 0.37 (2/3) | +0.05 ± 0.23 (3/1) | +0.14 ± 0.47 (3/2) | +0.03 ± 0.40 (2/3) | -0.05 ± 0.25 (2/3) |
| `scouts_explore_move_high` − `memory_critic` | +0.01 ± 0.01 (2/0) | +0.06 ± 0.22 (3/1) | +0.14 ± 0.46 (3/2) | **+0.17 ± 0.17** (5/0) | +0.13 ± 0.44 (4/1) | +0.16 ± 0.38 (4/1) | +0.14 ± 0.43 (3/2) | +0.00 ± 0.33 (2/3) |

Bold: the 95% confidence interval of the mean paired difference excludes 0.
