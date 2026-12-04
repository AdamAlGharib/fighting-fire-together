# Re-evaluation: 100 episodes per scenario from seed 20000

Studies: 300k/house-clearance. Unseen: spread rates never trained on; random layout: three fires at random tiles (trained only by curricula that include it). '-': not evaluated for that run (re-evaluated before the scenario was added).

## Contained (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 100 ± 0% | 96 ± 2% | 91 ± 4% | 92 ± 6% | 81 ± 5% | 72 ± 8% | 85 ± 5% | 90 ± 3% |
| scouts_threat (n=5) | 100 ± 0% | 96 ± 3% | 86 ± 7% | 92 ± 6% | 78 ± 8% | 64 ± 12% | 81 ± 5% | 89 ± 5% |
| threat_reports (n=5) | 100 ± 1% | 97 ± 2% | 88 ± 6% | 87 ± 4% | 80 ± 8% | 63 ± 13% | 79 ± 10% | 86 ± 7% |
| random (reference) | 82% | 46% | 15% | 32% | 12% | 6% | 26% | 25% |
| oracle (reference) | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

## Houses saved per episode (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 3.00 ± 0.00 | 2.92 ± 0.03 | 2.72 ± 0.04 | 2.82 ± 0.06 | 2.53 ± 0.05 | 2.24 ± 0.16 | 2.57 ± 0.09 | 2.79 ± 0.02 |
| scouts_threat (n=5) | 3.00 ± 0.00 | 2.91 ± 0.03 | 2.64 ± 0.15 | 2.78 ± 0.11 | 2.44 ± 0.19 | 2.14 ± 0.31 | 2.51 ± 0.17 | 2.73 ± 0.09 |
| threat_reports (n=5) | 3.00 ± 0.00 | 2.90 ± 0.06 | 2.68 ± 0.16 | 2.72 ± 0.11 | 2.47 ± 0.20 | 2.07 ± 0.41 | 2.45 ± 0.21 | 2.73 ± 0.09 |
| random (reference) | 2.99 | 2.24 | 1.41 | 1.65 | 0.70 | 0.54 | 1.15 | 2.01 |
| oracle (reference) | 3.00 | 3.00 | 2.98 | 2.98 | 2.97 | 2.93 | 2.93 | 2.97 |

## Per seed: contained out of 100

- `memory_critic` (seeds 7/8/9/10/11): 1@0.03 99/100/100/100/100, 2@0.05 96/98/96/98/92, 3@0.06 93/95/95/88/86, random@0.08 94/95/94/96/82, 2@0.08 88/79/82/81/74, 3@0.08 79/68/70/81/62, random@0.1 90/81/89/86/78, random3@0.06 89/89/92/94/86
- `scouts_threat` (seeds 7/8/9/10/11): 1@0.03 99/100/100/100/100, 2@0.05 96/99/92/100/95, 3@0.06 84/82/79/96/88, random@0.08 85/92/88/99/97, 2@0.08 74/73/70/90/83, 3@0.08 55/59/52/81/73, random@0.1 76/82/77/89/83, random3@0.06 85/88/87/97/89
- `threat_reports` (seeds 7/8/9/10/11): 1@0.03 99/100/100/100/99, 2@0.05 97/98/99/95/94, 3@0.06 89/94/93/81/84, random@0.08 87/91/91/84/82, 2@0.08 77/90/88/75/72, 3@0.08 73/73/72/47/51, random@0.1 80/89/88/68/69, random3@0.06 89/93/90/82/76

## Paired differences: contained (points; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `threat_reports` − `memory_critic` | -0 ± 1 (0/1) | +1 ± 3 (3/1) | -3 ± 3 (0/5) | -5 ± 6 (0/4) | -0 ± 13 (2/3) | -9 ± 22 (2/3) | -6 ± 14 (1/4) | -4 ± 10 (1/3) |
| `scouts_threat` − `memory_critic` | +0 ± 0 (0/0) | +0 ± 4 (3/1) | -6 ± 15 (2/3) | +0 ± 13 (2/3) | -3 ± 16 (2/3) | -8 ± 20 (1/3) | -3 ± 13 (3/2) | -1 ± 5 (2/3) |
| `scouts_threat` − `threat_reports` | +0 ± 1 (1/0) | -0 ± 6 (3/2) | -2 ± 17 (2/3) | +5 ± 13 (3/2) | -2 ± 22 (2/3) | +1 ± 36 (2/3) | +3 ± 20 (2/3) | +3 ± 14 (2/3) |

## Paired differences: houses saved per episode (houses; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `threat_reports` − `memory_critic` | +0.00 ± 0.00 (0/0) | -0.02 ± 0.09 (2/3) | -0.04 ± 0.21 (2/3) | -0.10 ± 0.12 (1/4) | -0.07 ± 0.29 (2/3) | -0.17 ± 0.68 (1/3) | -0.12 ± 0.19 (1/4) | -0.06 ± 0.13 (2/3) |
| `scouts_threat` − `memory_critic` | +0.00 ± 0.00 (0/0) | -0.01 ± 0.05 (2/3) | -0.07 ± 0.23 (2/3) | -0.04 ± 0.22 (2/3) | -0.09 ± 0.27 (2/3) | -0.10 ± 0.44 (2/3) | -0.06 ± 0.35 (2/3) | -0.06 ± 0.13 (2/3) |
| `scouts_threat` − `threat_reports` | +0.00 ± 0.00 (0/0) | +0.01 ± 0.11 (3/2) | -0.04 ± 0.43 (2/3) | +0.05 ± 0.30 (2/3) | -0.03 ± 0.51 (2/3) | +0.07 ± 1.00 (2/3) | +0.06 ± 0.50 (2/3) | +0.00 ± 0.26 (2/3) |

Bold: the 95% confidence interval of the mean paired difference excludes 0.
