# Re-evaluation: 100 episodes per scenario from seed 20000

Studies: 450k/qmix-longer. Unseen: spread rates never trained on; random layout: three fires at random tiles (trained only by curricula that include it). '-': not evaluated for that run (re-evaluated before the scenario was added).

## Contained (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 99 ± 2% | 97 ± 1% | 86 ± 6% | 93 ± 4% | 78 ± 9% | 65 ± 15% | 83 ± 8% | 88 ± 4% |
| qmix (n=5) | 95 ± 3% | 86 ± 9% | 74 ± 9% | 85 ± 3% | 73 ± 11% | 61 ± 7% | 76 ± 2% | 78 ± 8% |
| random (reference) | 82% | 46% | 15% | 32% | 12% | 6% | 26% | 25% |
| oracle (reference) | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

## Houses saved per episode (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 3.00 ± 0.00 | 2.92 ± 0.02 | 2.65 ± 0.09 | 2.82 ± 0.07 | 2.42 ± 0.21 | 2.08 ± 0.21 | 2.55 ± 0.15 | 2.76 ± 0.06 |
| qmix (n=5) | 3.00 ± 0.00 | 2.79 ± 0.14 | 2.51 ± 0.24 | 2.69 ± 0.13 | 2.35 ± 0.33 | 2.10 ± 0.34 | 2.46 ± 0.17 | 2.66 ± 0.16 |
| random (reference) | 2.99 | 2.24 | 1.41 | 1.65 | 0.70 | 0.54 | 1.15 | 2.01 |
| oracle (reference) | 3.00 | 3.00 | 2.98 | 2.98 | 2.97 | 2.93 | 2.93 | 2.97 |

## Per seed: contained out of 100

- `memory_critic` (seeds 7/8/9/10/11): 1@0.03 100/98/100/100/96, 2@0.05 97/98/98/97/97, 3@0.06 89/76/91/86/90, random@0.08 95/88/99/93/91, 2@0.08 79/63/84/87/77, 3@0.08 70/40/79/65/71, random@0.1 81/71/90/90/85, random3@0.06 89/82/93/87/90
- `qmix` (seeds 7/8/9/10/11): 1@0.03 96/95/98/95/91, 2@0.05 92/93/91/73/82, 3@0.06 68/85/81/63/71, random@0.08 82/85/90/82/87, 2@0.08 80/83/71/56/73, 3@0.08 53/69/62/56/65, random@0.1 74/77/78/75/75, random3@0.06 69/90/82/72/75

## Paired differences: contained (points; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `memory_critic` − `qmix` | **+4 ± 2** (5/0) | +11 ± 12 (5/0) | +13 ± 19 (4/1) | **+8 ± 6** (5/0) | +5 ± 27 (3/2) | +4 ± 27 (4/1) | +8 ± 12 (4/1) | +11 ± 15 (4/1) |

## Paired differences: houses saved per episode (houses; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `memory_critic` − `qmix` | +0.00 ± 0.01 (1/0) | +0.12 ± 0.19 (4/1) | +0.14 ± 0.41 (4/1) | +0.13 ± 0.24 (4/1) | +0.08 ± 0.69 (4/1) | -0.02 ± 0.70 (3/2) | +0.09 ± 0.40 (4/1) | +0.10 ± 0.28 (4/1) |

Bold: the 95% confidence interval of the mean paired difference excludes 0.
