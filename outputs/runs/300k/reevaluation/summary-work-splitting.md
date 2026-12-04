# Re-evaluation: 100 episodes per scenario from seed 20000

Studies: 300k/work-splitting. Unseen: spread rates never trained on; random layout: three fires at random tiles (trained only by curricula that include it). '-': not evaluated for that run (re-evaluated before the scenario was added).

## Contained (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 98 ± 1% | 92 ± 2% | 67 ± 4% | 78 ± 3% | 60 ± 6% | 36 ± 6% | 61 ± 5% | 50 ± 4% |
| rebalanced (n=5) | 98 ± 2% | 88 ± 9% | 64 ± 9% | 78 ± 9% | 51 ± 14% | 30 ± 7% | 61 ± 9% | 46 ± 6% |
| random (reference) | 30% | 3% | 1% | 14% | 2% | 0% | 10% | 0% |
| oracle (reference) | 100% | 100% | 99% | 100% | 95% | 95% | 97% | 100% |

## Houses saved per episode (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 3.00 ± 0.00 | 2.92 ± 0.01 | 2.60 ± 0.08 | 2.69 ± 0.07 | 2.22 ± 0.12 | 1.77 ± 0.01 | 2.20 ± 0.09 | 2.50 ± 0.06 |
| rebalanced (n=5) | 3.00 ± 0.00 | 2.89 ± 0.07 | 2.54 ± 0.09 | 2.67 ± 0.14 | 2.09 ± 0.23 | 1.63 ± 0.09 | 2.20 ± 0.20 | 2.40 ± 0.06 |
| random (reference) | 2.70 | 0.63 | 0.44 | 0.75 | 0.39 | 0.28 | 0.58 | 0.49 |
| oracle (reference) | 3.00 | 3.00 | 2.96 | 3.00 | 2.88 | 2.87 | 2.95 | 2.99 |

## Per seed: contained out of 100

- `memory_critic` (seeds 7/8/9/10/11): 1@0.03 99/97/99/99/98, 2@0.05 92/90/95/93/89, 3@0.06 64/66/75/67/65, random@0.08 73/77/80/82/77, 2@0.08 54/56/69/61/60, 3@0.08 29/31/43/36/40, random@0.1 59/58/64/68/56, random3@0.06 50/47/53/56/46
- `rebalanced` (seeds 7/8/9/10/11): 1@0.03 99/99/95/100/96, 2@0.05 93/94/73/91/88, 3@0.06 67/76/53/64/58, random@0.08 86/83/63/83/74, 2@0.08 61/66/32/55/43, 3@0.08 36/36/21/32/26, random@0.1 72/65/52/64/50, random3@0.06 42/54/38/46/48

## Paired differences: contained (points; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `rebalanced` − `memory_critic` | -1 ± 3 (2/2) | -4 ± 15 (2/3) | -4 ± 17 (2/3) | -0 ± 16 (3/2) | -9 ± 27 (2/3) | -6 ± 18 (2/3) | -0 ± 14 (2/3) | -5 ± 13 (2/3) |

## Paired differences: houses saved per episode (houses; 95% CI over seeds; seeds better/worse)

| comparison | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| `rebalanced` − `memory_critic` | +0.00 ± 0.01 (1/1) | -0.03 ± 0.10 (2/3) | -0.06 ± 0.21 (2/3) | -0.03 ± 0.20 (2/3) | -0.13 ± 0.48 (2/3) | **-0.14 ± 0.14** (0/5) | -0.00 ± 0.26 (3/2) | **-0.10 ± 0.08** (0/5) |

Bold: the 95% confidence interval of the mean paired difference excludes 0.
