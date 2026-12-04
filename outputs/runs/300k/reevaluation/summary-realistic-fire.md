# Re-evaluation: 100 episodes per scenario from seed 20000

Studies: 300k/realistic-fire. Unseen: spread rates never trained on; random layout: three fires at random tiles (trained only by curricula that include it). '-': not evaluated for that run (re-evaluated before the scenario was added).

## Contained (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 100 ± 1% | 98 ± 1% | 92 ± 4% | 96 ± 2% | 82 ± 7% | 70 ± 5% | 87 ± 5% | 90 ± 2% |
| scouts_penalty (n=5) | 100 ± 1% | 97 ± 2% | 88 ± 6% | 93 ± 4% | 78 ± 6% | 65 ± 8% | 81 ± 3% | 84 ± 3% |
| scouts (n=5) | 99 ± 1% | 96 ± 7% | 85 ± 11% | 93 ± 6% | 75 ± 11% | 60 ± 19% | 85 ± 8% | 85 ± 8% |
| scouts_threat_penalty (n=5) | 99 ± 2% | 90 ± 9% | 73 ± 9% | 82 ± 5% | 57 ± 12% | 46 ± 7% | 69 ± 11% | 75 ± 9% |
| scouts_threat (n=5) | 100 ± 0% | 97 ± 4% | 87 ± 10% | 94 ± 4% | 76 ± 9% | 65 ± 7% | 80 ± 4% | 87 ± 5% |
| random (reference) | 87% | 40% | 16% | 41% | 10% | 3% | 22% | 21% |
| oracle (reference) | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

## Houses saved per episode (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 3.00 ± 0.00 | 2.87 ± 0.08 | 2.61 ± 0.10 | 2.87 ± 0.04 | 2.39 ± 0.08 | 2.10 ± 0.09 | 2.61 ± 0.11 | 2.69 ± 0.04 |
| scouts_penalty (n=5) | 3.00 ± 0.00 | 2.81 ± 0.04 | 2.57 ± 0.08 | 2.85 ± 0.06 | 2.34 ± 0.13 | 2.07 ± 0.17 | 2.59 ± 0.13 | 2.66 ± 0.01 |
| scouts (n=5) | 3.00 ± 0.00 | 2.85 ± 0.07 | 2.58 ± 0.19 | 2.84 ± 0.10 | 2.32 ± 0.19 | 1.93 ± 0.35 | 2.62 ± 0.21 | 2.63 ± 0.10 |
| scouts_threat_penalty (n=5) | 3.00 ± 0.00 | 2.75 ± 0.11 | 2.43 ± 0.15 | 2.74 ± 0.04 | 2.09 ± 0.21 | 1.80 ± 0.26 | 2.34 ± 0.20 | 2.60 ± 0.11 |
| scouts_threat (n=5) | 3.00 ± 0.00 | 2.85 ± 0.04 | 2.54 ± 0.14 | 2.87 ± 0.09 | 2.34 ± 0.16 | 2.00 ± 0.24 | 2.50 ± 0.11 | 2.72 ± 0.12 |
| random (reference) | 2.96 | 1.91 | 1.12 | 1.64 | 0.52 | 0.45 | 0.95 | 1.75 |
| oracle (reference) | 3.00 | 2.98 | 2.94 | 3.00 | 2.84 | 2.81 | 2.99 | 2.94 |

## Per seed: contained out of 100

- `memory_critic` (seeds 7/8/9/10/11): 1@0.03 100/100/100/98/100, 2@0.05 100/99/97/98/97, 3@0.06 93/95/87/95/88, random@0.08 98/93/95/97/98, 2@0.08 86/75/88/86/74, 3@0.08 73/65/65/71/76, random@0.1 94/81/89/88/83, random3@0.06 91/88/88/92/90
- `scouts_penalty` (seeds 7/8/9/10/11): 1@0.03 100/99/99/100/100, 2@0.05 95/98/95/96/100, 3@0.06 88/82/93/96/83, random@0.08 89/90/92/98/96, 2@0.08 73/74/79/87/77, 3@0.08 61/60/68/78/59, random@0.1 79/79/78/86/83, random3@0.06 85/80/82/88/86
- `scouts` (seeds 7/8/9/10/11): 1@0.03 100/99/100/100/98, 2@0.05 99/98/99/99/84, 3@0.06 89/84/97/85/68, random@0.08 95/94/100/91/85, 2@0.08 77/70/90/76/61, 3@0.08 52/58/86/70/34, random@0.1 86/83/94/89/73, random3@0.06 92/84/94/81/74
- `scouts_threat_penalty` (seeds 7/8/9/10/11): 1@0.03 100/98/96/100/100, 2@0.05 94/94/73/95/93, 3@0.06 71/79/57/77/80, random@0.08 85/83/76/78/87, 2@0.08 61/66/36/58/64, 3@0.08 47/50/33/51/48, random@0.1 78/76/58/57/77, random3@0.06 82/80/59/78/76
- `scouts_threat` (seeds 7/8/9/10/11): 1@0.03 99/100/100/100/100, 2@0.05 89/99/98/99/99, 3@0.06 70/93/93/93/87, random@0.08 88/98/97/95/92, 2@0.08 60/76/82/79/82, 3@0.08 54/66/72/66/66, random@0.1 77/76/83/82/84, random3@0.06 80/92/85/89/87

## Paired differences: contained (points; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `scouts` − `memory_critic` | -0 ± 2 (1/2) | -2 ± 9 (2/3) | -7 ± 16 (1/4) | -3 ± 10 (2/3) | -7 ± 8 (1/4) | -10 ± 33 (1/4) | -2 ± 9 (3/2) | -5 ± 13 (2/3) |
| `scouts_threat` − `scouts` | +0 ± 2 (2/1) | +1 ± 13 (2/2) | +3 ± 21 (3/2) | +1 ± 8 (3/2) | +1 ± 21 (3/2) | +5 ± 25 (3/2) | -5 ± 13 (1/4) | +2 ± 16 (3/2) |
| `scouts_penalty` − `scouts` | +0 ± 2 (1/1) | +1 ± 12 (1/3) | +4 ± 12 (2/3) | +0 ± 12 (2/3) | +3 ± 16 (3/2) | +5 ± 22 (4/1) | -4 ± 13 (1/4) | -1 ± 14 (2/3) |
| `scouts_threat_penalty` − `scouts` | -1 ± 3 (1/2) | -6 ± 18 (1/4) | -12 ± 27 (1/4) | -11 ± 13 (1/4) | -18 ± 31 (1/4) | -14 ± 35 (1/4) | -16 ± 25 (1/4) | -10 ± 21 (1/4) |
| `scouts_threat` − `memory_critic` | +0 ± 2 (1/1) | -1 ± 8 (3/1) | -4 ± 16 (1/4) | -2 ± 9 (2/3) | -6 ± 18 (2/3) | -5 ± 14 (2/3) | -7 ± 9 (1/4) | -3 ± 8 (1/4) |

## Paired differences: houses saved per episode (houses; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `scouts` − `memory_critic` | +0.00 ± 0.00 (0/0) | -0.02 ± 0.14 (1/3) | -0.04 ± 0.20 (2/3) | -0.03 ± 0.16 (2/3) | -0.07 ± 0.21 (2/2) | -0.17 ± 0.56 (1/4) | +0.01 ± 0.20 (3/2) | -0.06 ± 0.13 (1/3) |
| `scouts_threat` − `scouts` | +0.00 ± 0.00 (0/0) | +0.01 ± 0.11 (1/2) | -0.03 ± 0.25 (3/2) | +0.03 ± 0.18 (4/1) | +0.01 ± 0.33 (3/2) | +0.07 ± 0.50 (4/1) | -0.12 ± 0.38 (1/4) | +0.09 ± 0.15 (4/1) |
| `scouts_penalty` − `scouts` | +0.00 ± 0.00 (0/0) | -0.04 ± 0.09 (1/4) | -0.01 ± 0.22 (1/4) | +0.01 ± 0.20 (2/3) | +0.02 ± 0.26 (2/2) | +0.14 ± 0.37 (4/1) | -0.04 ± 0.36 (2/3) | +0.03 ± 0.12 (2/2) |
| `scouts_threat_penalty` − `scouts` | -0.00 ± 0.01 (0/1) | -0.09 ± 0.22 (1/4) | -0.15 ± 0.47 (1/4) | -0.10 ± 0.19 (1/4) | -0.23 ± 0.54 (1/4) | -0.13 ± 0.86 (2/3) | -0.28 ± 0.56 (1/4) | -0.03 ± 0.27 (1/4) |
| `scouts_threat` − `memory_critic` | +0.00 ± 0.00 (0/0) | -0.02 ± 0.13 (2/3) | -0.07 ± 0.18 (2/3) | -0.00 ± 0.12 (2/3) | -0.05 ± 0.22 (2/2) | -0.09 ± 0.45 (2/3) | -0.11 ± 0.26 (1/4) | +0.03 ± 0.19 (3/2) |

Bold: the 95% confidence interval of the mean paired difference excludes 0.
