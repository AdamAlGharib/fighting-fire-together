# Re-evaluation: 100 episodes per scenario from seed 20000

Studies: 350k/no-clusters. Unseen: spread rates never trained on; random layout: three fires at random tiles (trained only by curricula that include it). '-': not evaluated for that run (re-evaluated before the scenario was added).

## Contained (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 99 ± 1% | 98 ± 2% | 91 ± 5% | 92 ± 5% | 81 ± 9% | 65 ± 8% | 84 ± 8% | 89 ± 4% |
| random (reference) | 82% | 46% | 15% | 32% | 12% | 6% | 26% | 25% |
| oracle (reference) | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

## Houses saved per episode (mean ± sd over seeds)

| study | 1 fire, spread 0.03 (trained) | 2 fires, spread 0.05 (trained) | 3 fires, spread 0.06 (trained) | 1 fire at a random tile, spread 0.08 (trained) | 2 fires, spread 0.08 (unseen) | 3 fires, spread 0.08 (unseen) | 1 fire at a random tile, spread 0.1 (unseen) | 3 fires at random tiles, spread 0.06 (random layout) |
|---|---|---|---|---|---|---|---|---|
| memory_critic (n=5) | 3.00 ± 0.00 | 2.96 ± 0.04 | 2.73 ± 0.09 | 2.80 ± 0.12 | 2.48 ± 0.21 | 2.06 ± 0.18 | 2.56 ± 0.18 | 2.74 ± 0.07 |
| random (reference) | 2.99 | 2.24 | 1.41 | 1.65 | 0.70 | 0.54 | 1.15 | 2.01 |
| oracle (reference) | 3.00 | 3.00 | 2.98 | 2.98 | 2.97 | 2.93 | 2.93 | 2.97 |

## Per seed: contained out of 100

- `memory_critic` (seeds 7/8/9/10/11): 1@0.03 100/99/99/99/100, 2@0.05 97/95/99/100/100, 3@0.06 91/82/92/91/97, random@0.08 92/83/92/95/97, 2@0.08 79/66/83/91/86, 3@0.08 65/52/67/68/74, random@0.1 80/74/92/83/92, random3@0.06 91/83/91/91/91

Bold: the 95% confidence interval of the mean paired difference excludes 0.
