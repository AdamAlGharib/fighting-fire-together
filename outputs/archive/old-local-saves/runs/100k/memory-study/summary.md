# Memory study: final evaluation

MAPPO, curriculum `1@0.03:25000,2@0.05:25000,3@0.06:25000,random@0.08:25000`, 20 evaluation episodes per scenario (seeds 10000+).

### Cost

| arm | parameters per actor | training time | vs control |
|---|---|---|---|
| feedforward | 181,701 (+0%) | 49 min | 1.00x |
| previous_move | 182,021 (+0%) | 49 min | 1.00x |
| recurrent | 202,501 (+11%) | 62 min | 1.28x |

### Contained

| | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| feedforward (mean of seeds 7, 8) | 50% | 22% | 2% | 18% |
| previous_move (mean of seeds 7, 8) | 57% | 30% | 5% | 30% |
| recurrent (mean of seeds 7, 8) | 70% | 32% | 5% | 38% |
| random (reference) | 35% | 5% | 0% | 20% |
| oracle (reference) | 100% | 100% | 100% | 100% |

### Task reward

| | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| feedforward (mean of seeds 7, 8) | -24.6 | -80.7 | -163.0 | -146.8 |
| previous_move (mean of seeds 7, 8) | -18.2 | -77.0 | -148.4 | -113.2 |
| recurrent (mean of seeds 7, 8) | -17.0 | -66.8 | -152.1 | -110.9 |
| random (reference) | -23.9 | -123.2 | -196.9 | -148.6 |
| oracle (reference) | 0.9 | 1.7 | 1.9 | 0.6 |

### Scout back-and-forth

| | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| feedforward (mean of seeds 7, 8) | 16% | 13% | 23% | 16% |
| previous_move (mean of seeds 7, 8) | 12% | 19% | 32% | 20% |
| recurrent (mean of seeds 7, 8) | 11% | 13% | 14% | 9% |
| random (reference) | 14% | 16% | 17% | 15% |
| oracle (reference) | 0% | 0% | 0% | 0% |

### Ext. back-and-forth

| | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| feedforward (mean of seeds 7, 8) | 16% | 21% | 30% | 22% |
| previous_move (mean of seeds 7, 8) | 30% | 36% | 35% | 33% |
| recurrent (mean of seeds 7, 8) | 23% | 31% | 31% | 25% |
| random (reference) | 13% | 15% | 16% | 14% |
| oracle (reference) | 0% | 0% | 1% | 0% |

## Per training seed

Compare with the means above: a difference between arms smaller than the spread between seeds is not evidence of an effect.

### Contained

| | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| feedforward seed 7 | 30% | 5% | 0% | 15% |
| feedforward seed 8 | 70% | 40% | 5% | 20% |
| previous_move seed 7 | 80% | 40% | 5% | 45% |
| previous_move seed 8 | 35% | 20% | 5% | 15% |
| recurrent seed 7 | 65% | 30% | 0% | 30% |
| recurrent seed 8 | 75% | 35% | 10% | 45% |

### Task reward

| | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| feedforward seed 7 | -35.1 | -105.4 | -173.4 | -157.8 |
| feedforward seed 8 | -14.2 | -56.0 | -152.6 | -135.8 |
| previous_move seed 7 | -4.7 | -64.8 | -147.2 | -92.5 |
| previous_move seed 8 | -31.6 | -89.2 | -149.7 | -134.0 |
| recurrent seed 7 | -15.8 | -72.7 | -158.8 | -125.8 |
| recurrent seed 8 | -18.2 | -60.8 | -145.4 | -96.0 |

### Scout back-and-forth

| | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| feedforward seed 7 | 22% | 16% | 18% | 12% |
| feedforward seed 8 | 9% | 10% | 28% | 19% |
| previous_move seed 7 | 7% | 8% | 12% | 8% |
| previous_move seed 8 | 18% | 29% | 52% | 32% |
| recurrent seed 7 | 7% | 11% | 13% | 12% |
| recurrent seed 8 | 14% | 15% | 15% | 7% |

### Ext. back-and-forth

| | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| feedforward seed 7 | 13% | 16% | 25% | 15% |
| feedforward seed 8 | 19% | 26% | 35% | 29% |
| previous_move seed 7 | 21% | 26% | 19% | 21% |
| previous_move seed 8 | 40% | 46% | 51% | 45% |
| recurrent seed 7 | 34% | 43% | 47% | 40% |
| recurrent seed 8 | 12% | 19% | 15% | 11% |
