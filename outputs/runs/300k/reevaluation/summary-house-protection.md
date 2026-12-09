# Re-evaluation: 100 episodes per scenario from seed 20000

Studies: 300k/house-protection. Unseen: spread rates never trained on; random layout: three fires at random tiles (trained only by curricula that include it). '-': not evaluated for that run (re-evaluated before the scenario was added).

## Contained (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 97 ± 2% | 85 ± 3% | 52 ± 11% | 75 ± 9% | 49 ± 7% | 23 ± 7% | 58 ± 8% | 46 ± 6% |
| scouts_penalty (n=5) | 98 ± 2% | 88 ± 6% | 55 ± 18% | 78 ± 9% | 49 ± 7% | 25 ± 9% | 59 ± 9% | 44 ± 16% |
| scouts (n=5) | 98 ± 2% | 92 ± 3% | 63 ± 7% | 81 ± 6% | 54 ± 8% | 29 ± 6% | 62 ± 8% | 46 ± 3% |
| scouts_threat_penalty (n=5) | 98 ± 2% | 91 ± 3% | 59 ± 10% | 79 ± 6% | 53 ± 5% | 25 ± 4% | 61 ± 7% | 54 ± 8% |
| scouts_threat (n=5) | 100 ± 1% | 93 ± 5% | 64 ± 11% | 83 ± 7% | 56 ± 9% | 31 ± 8% | 61 ± 11% | 51 ± 7% |
| threat_reports (n=5) | 100 ± 1% | 89 ± 7% | 61 ± 12% | 79 ± 6% | 51 ± 12% | 28 ± 7% | 62 ± 8% | 48 ± 6% |
| random (reference) | 25% | 2% | 0% | 11% | 1% | 0% | 7% | 1% |
| oracle (reference) | 100% | 100% | 99% | 99% | 97% | 93% | 99% | 99% |

## Houses saved per episode (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 2.99 ± 0.01 | 2.73 ± 0.09 | 2.09 ± 0.27 | 2.46 ± 0.24 | 1.67 ± 0.17 | 1.03 ± 0.18 | 1.88 ± 0.20 | 2.08 ± 0.12 |
| scouts_penalty (n=5) | 3.00 ± 0.00 | 2.76 ± 0.14 | 1.94 ± 0.53 | 2.50 ± 0.29 | 1.68 ± 0.28 | 0.98 ± 0.38 | 1.95 ± 0.33 | 1.92 ± 0.49 |
| scouts (n=5) | 3.00 ± 0.00 | 2.79 ± 0.08 | 2.23 ± 0.16 | 2.64 ± 0.14 | 1.80 ± 0.19 | 1.19 ± 0.18 | 2.02 ± 0.19 | 2.08 ± 0.12 |
| scouts_threat_penalty (n=5) | 3.00 ± 0.00 | 2.83 ± 0.08 | 2.31 ± 0.13 | 2.63 ± 0.12 | 1.98 ± 0.07 | 1.18 ± 0.05 | 2.02 ± 0.15 | 2.25 ± 0.11 |
| scouts_threat (n=5) | 3.00 ± 0.00 | 2.87 ± 0.06 | 2.34 ± 0.29 | 2.71 ± 0.16 | 1.92 ± 0.23 | 1.26 ± 0.21 | 1.99 ± 0.27 | 2.17 ± 0.22 |
| threat_reports (n=5) | 3.00 ± 0.00 | 2.80 ± 0.14 | 2.27 ± 0.19 | 2.60 ± 0.13 | 1.80 ± 0.28 | 1.11 ± 0.11 | 1.98 ± 0.15 | 2.14 ± 0.17 |
| random (reference) | 2.63 | 0.37 | 0.10 | 0.49 | 0.08 | 0.02 | 0.33 | 0.33 |
| oracle (reference) | 3.00 | 2.97 | 2.91 | 3.00 | 2.76 | 2.65 | 3.00 | 2.96 |

## Per seed: contained out of 100

- `memory_critic` (seeds 7/8/9/10/11): 1@0.03 95/99/95/100/96, 2@0.05 87/82/82/89/83, 3@0.06 54/58/42/39/65, random@0.08 84/81/68/63/79, 2@0.08 49/53/39/45/58, 3@0.08 22/31/17/17/30, random@0.1 66/59/52/48/64, random3@0.06 52/49/41/38/49
- `scouts_penalty` (seeds 7/8/9/10/11): 1@0.03 96/100/98/99/99, 2@0.05 90/80/89/85/96, 3@0.06 67/35/64/37/72, random@0.08 85/71/78/66/88, 2@0.08 49/44/46/43/61, 3@0.08 30/18/25/14/37, random@0.1 64/50/63/50/70, random3@0.06 57/29/57/25/53
- `scouts` (seeds 7/8/9/10/11): 1@0.03 100/99/98/99/96, 2@0.05 93/95/93/90/87, 3@0.06 70/72/58/61/55, random@0.08 88/83/82/73/78, 2@0.08 64/58/48/57/45, 3@0.08 29/40/27/26/24, random@0.1 67/63/70/56/52, random3@0.06 47/42/47/50/43
- `scouts_threat_penalty` (seeds 7/8/9/10/11): 1@0.03 100/99/95/97/98, 2@0.05 92/95/90/88/90, 3@0.06 54/69/59/68/45, random@0.08 85/85/70/79/76, 2@0.08 54/60/54/50/48, 3@0.08 27/30/24/25/19, random@0.1 59/72/53/63/56, random3@0.06 47/68/52/53/50
- `scouts_threat` (seeds 7/8/9/10/11): 1@0.03 99/100/100/100/99, 2@0.05 94/85/99/92/97, 3@0.06 55/60/78/54/73, random@0.08 82/78/92/75/89, 2@0.08 52/45/70/53/59, 3@0.08 22/30/37/25/40, random@0.1 52/54/75/55/71, random3@0.06 44/49/55/45/60
- `threat_reports` (seeds 7/8/9/10/11): 1@0.03 100/100/99/100/99, 2@0.05 92/96/86/77/92, 3@0.06 68/65/41/60/71, random@0.08 85/83/74/72/81, 2@0.08 63/64/38/42/50, 3@0.08 37/30/17/30/28, random@0.1 72/66/54/55/61, random3@0.06 57/51/43/44/47

## Paired differences: contained (points; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `threat_reports` − `memory_critic` | +3 ± 3 (4/0) | +4 ± 14 (4/1) | +9 ± 12 (4/1) | +4 ± 5 (5/0) | +3 ± 13 (2/3) | +5 ± 12 (2/2) | +4 ± 6 (4/1) | +3 ± 4 (4/1) |
| `scouts` − `memory_critic` | +1 ± 4 (2/1) | +7 ± 7 (5/0) | +12 ± 18 (4/1) | +6 ± 9 (4/1) | +6 ± 16 (4/1) | +6 ± 10 (4/1) | +4 ± 16 (4/1) | -0 ± 12 (2/3) |
| `scouts_threat` − `scouts` | +1 ± 2 (4/1) | +2 ± 11 (4/1) | +1 ± 24 (2/3) | +2 ± 11 (3/2) | +1 ± 22 (2/3) | +2 ± 16 (2/3) | -0 ± 19 (2/3) | +5 ± 13 (3/2) |
| `scouts_penalty` − `scouts` | +0 ± 4 (2/1) | -4 ± 12 (1/4) | -8 ± 31 (2/3) | -3 ± 12 (1/4) | -6 ± 19 (1/4) | -4 ± 19 (2/3) | -2 ± 17 (1/4) | -2 ± 23 (3/2) |
| `scouts_threat_penalty` − `scouts` | -1 ± 3 (1/2) | -1 ± 3 (1/3) | -4 ± 13 (2/3) | -2 ± 10 (2/3) | -1 ± 10 (3/2) | -4 ± 5 (0/5) | -1 ± 16 (3/2) | +8 ± 15 (4/0) |
| `scouts_threat` − `memory_critic` | +3 ± 3 (4/0) | +9 ± 9 (5/0) | +12 ± 20 (5/0) | +8 ± 16 (3/2) | +7 ± 21 (4/1) | +7 ± 12 (3/1) | +4 ± 20 (3/2) | +5 ± 13 (3/1) |
| `scouts_threat` − `threat_reports` | +0 ± 1 (1/1) | +5 ± 15 (4/1) | +3 ± 28 (2/3) | +4 ± 13 (3/2) | +4 ± 29 (3/2) | +2 ± 20 (2/2) | -0 ± 23 (2/2) | +2 ± 15 (3/2) |

## Paired differences: houses saved per episode (houses; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `threat_reports` − `memory_critic` | +0.01 ± 0.01 (2/0) | +0.07 ± 0.30 (4/1) | **+0.18 ± 0.16** (5/0) | +0.13 ± 0.18 (4/1) | +0.13 ± 0.42 (3/2) | +0.08 ± 0.24 (3/2) | +0.10 ± 0.15 (4/1) | +0.06 ± 0.12 (4/1) |
| `scouts` − `memory_critic` | +0.01 ± 0.01 (2/0) | +0.06 ± 0.22 (3/1) | +0.14 ± 0.46 (3/2) | **+0.17 ± 0.17** (5/0) | +0.13 ± 0.44 (4/1) | +0.16 ± 0.38 (4/1) | +0.14 ± 0.43 (3/2) | +0.00 ± 0.33 (2/3) |
| `scouts_threat` − `scouts` | -0.00 ± 0.01 (0/1) | +0.09 ± 0.13 (5/0) | +0.11 ± 0.30 (3/2) | +0.07 ± 0.29 (4/1) | +0.12 ± 0.56 (2/3) | +0.07 ± 0.31 (2/3) | -0.02 ± 0.43 (2/3) | +0.09 ± 0.29 (3/2) |
| `scouts_penalty` − `scouts` | +0.00 ± 0.00 (0/0) | -0.03 ± 0.29 (3/2) | -0.29 ± 0.86 (3/2) | -0.14 ± 0.34 (1/4) | -0.12 ± 0.60 (2/3) | -0.21 ± 0.73 (2/2) | -0.07 ± 0.56 (2/3) | -0.15 ± 0.82 (3/2) |
| `scouts_threat_penalty` − `scouts` | -0.00 ± 0.01 (0/1) | +0.05 ± 0.15 (3/1) | +0.08 ± 0.16 (3/2) | -0.01 ± 0.22 (2/3) | +0.18 ± 0.29 (4/0) | -0.01 ± 0.24 (3/1) | +0.01 ± 0.36 (3/2) | **+0.17 ± 0.08** (5/0) |
| `scouts_threat` − `memory_critic` | +0.00 ± 0.02 (2/1) | +0.14 ± 0.20 (5/0) | +0.25 ± 0.49 (4/1) | +0.25 ± 0.38 (4/1) | +0.26 ± 0.42 (5/0) | +0.23 ± 0.28 (4/1) | +0.11 ± 0.53 (4/1) | +0.09 ± 0.42 (4/1) |
| `scouts_threat` − `threat_reports` | -0.00 ± 0.01 (0/1) | +0.07 ± 0.19 (4/1) | +0.07 ± 0.50 (3/2) | +0.11 ± 0.22 (4/1) | +0.13 ± 0.62 (3/2) | +0.14 ± 0.40 (4/1) | +0.01 ± 0.53 (2/3) | +0.03 ± 0.41 (3/2) |

Bold: the 95% confidence interval of the mean paired difference excludes 0.
