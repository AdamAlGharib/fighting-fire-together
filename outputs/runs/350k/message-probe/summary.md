# Message probe

100 episodes per scenario from seed 20000; mean ± sd over seeds. Definitions: `studies/message_probe.py`.

## Listener: extinguishers given another episode's messages

| arm | scenario | contained | contained, shuffled | houses | houses, shuffled | moves changed |
|---|---|---|---|---|---|---|
| learned_16 (n=5) | 3@0.06 | 54 ± 7% | 54 ± 10% | 2.30 ± 0.18 | 2.30 ± 0.20 | 30 ± 10% |
| learned_16 (n=5) | random3@0.06 | 56 ± 6% | 55 ± 6% | 2.53 ± 0.13 | 2.51 ± 0.12 | 31 ± 9% |
| memory_critic (n=5) | 3@0.06 | 91 ± 5% | 67 ± 13% | 2.73 ± 0.09 | 2.53 ± 0.11 | 44 ± 6% |
| memory_critic (n=5) | random3@0.06 | 89 ± 4% | 63 ± 7% | 2.74 ± 0.07 | 2.49 ± 0.10 | 49 ± 7% |
| learned_16_held (n=5) | 3@0.06 | 68 ± 4% | 65 ± 5% | 2.32 ± 0.08 | 2.31 ± 0.04 | 36 ± 3% |
| learned_16_held (n=5) | random3@0.06 | 69 ± 5% | 64 ± 2% | 2.57 ± 0.06 | 2.50 ± 0.03 | 38 ± 2% |
| held_no_position (n=5) | 3@0.06 | 46 ± 13% | 47 ± 11% | 2.14 ± 0.17 | 2.14 ± 0.11 | 27 ± 6% |
| held_no_position (n=5) | random3@0.06 | 51 ± 8% | 52 ± 6% | 2.35 ± 0.13 | 2.35 ± 0.11 | 28 ± 5% |
| held_two_symbols (n=5) | 3@0.06 | 62 ± 5% | 66 ± 8% | 2.38 ± 0.09 | 2.41 ± 0.11 | 22 ± 4% |
| held_two_symbols (n=5) | random3@0.06 | 66 ± 4% | 68 ± 10% | 2.54 ± 0.08 | 2.56 ± 0.06 | 24 ± 4% |
| held_pointing (n=5) | 3@0.06 | 64 ± 8% | 64 ± 7% | 2.28 ± 0.10 | 2.29 ± 0.19 | 38 ± 4% |
| held_pointing (n=5) | random3@0.06 | 67 ± 6% | 68 ± 3% | 2.53 ± 0.09 | 2.54 ± 0.03 | 40 ± 4% |

## Speaker: what a scout's symbol tells about what it knows

Mutual information in bits, then as a share of the feature's entropy; chance: the same with symbols shuffled across steps.

| arm | scenario | symbols used | symbol entropy | team_knows_fire | fire_in_view | nearest_fire_region | own_region |
|---|---|---|---|---|---|---|---|
| learned_16 (n=5) | 3@0.06 | 13 ± 2 | 2.65 ± 0.42 | 0.006 ± 0.004 (3 ± 2%; chance 0.1 ± 0.1%) | 0.034 ± 0.026 (3 ± 3%; chance 0.0 ± 0.0%) | 0.158 ± 0.055 (5 ± 2%; chance 0.2 ± 0.0%) | 0.551 ± 0.199 (16 ± 5%; chance 0.2 ± 0.1%) |
| learned_16 (n=5) | random3@0.06 | 13 ± 2 | 2.64 ± 0.40 | 0.007 ± 0.004 (2 ± 1%; chance 0.1 ± 0.1%) | 0.053 ± 0.065 (5 ± 7%; chance 0.0 ± 0.0%) | 0.142 ± 0.056 (4 ± 1%; chance 0.2 ± 0.0%) | 0.570 ± 0.201 (17 ± 5%; chance 0.2 ± 0.0%) |
| learned_16_held (n=5) | 3@0.06 | 14 ± 1 | 2.78 ± 0.28 | 0.008 ± 0.004 (3 ± 2%; chance 0.2 ± 0.1%) | 0.044 ± 0.018 (5 ± 2%; chance 0.0 ± 0.0%) | 0.147 ± 0.057 (4 ± 2%; chance 0.2 ± 0.0%) | 0.679 ± 0.221 (20 ± 8%; chance 0.2 ± 0.0%) |
| learned_16_held (n=5) | random3@0.06 | 14 ± 1 | 2.73 ± 0.30 | 0.007 ± 0.004 (2 ± 1%; chance 0.2 ± 0.1%) | 0.024 ± 0.008 (3 ± 1%; chance 0.0 ± 0.0%) | 0.120 ± 0.037 (3 ± 1%; chance 0.2 ± 0.0%) | 0.655 ± 0.220 (19 ± 8%; chance 0.2 ± 0.0%) |
| held_no_position (n=5) | 3@0.06 | 14 ± 2 | 2.57 ± 0.35 | 0.003 ± 0.001 (2 ± 1%; chance 0.2 ± 0.1%) | 0.059 ± 0.048 (6 ± 5%; chance 0.0 ± 0.0%) | 0.192 ± 0.036 (6 ± 1%; chance 0.2 ± 0.0%) | 0.753 ± 0.192 (21 ± 6%; chance 0.2 ± 0.0%) |
| held_no_position (n=5) | random3@0.06 | 14 ± 2 | 2.58 ± 0.37 | 0.005 ± 0.002 (1 ± 1%; chance 0.2 ± 0.1%) | 0.051 ± 0.039 (5 ± 4%; chance 0.0 ± 0.0%) | 0.151 ± 0.028 (4 ± 1%; chance 0.2 ± 0.0%) | 0.712 ± 0.235 (20 ± 7%; chance 0.2 ± 0.0%) |
| held_two_symbols (n=5) | 3@0.06 | 2 ± 0 | 0.84 ± 0.13 | 0.001 ± 0.002 (0 ± 1%; chance 0.0 ± 0.0%) | 0.013 ± 0.008 (1 ± 1%; chance 0.0 ± 0.0%) | 0.025 ± 0.006 (1 ± 0%; chance 0.0 ± 0.0%) | 0.102 ± 0.082 (3 ± 3%; chance 0.0 ± 0.0%) |
| held_two_symbols (n=5) | random3@0.06 | 2 ± 0 | 0.83 ± 0.12 | 0.001 ± 0.001 (0 ± 0%; chance 0.0 ± 0.0%) | 0.007 ± 0.006 (1 ± 1%; chance 0.0 ± 0.0%) | 0.020 ± 0.004 (1 ± 0%; chance 0.0 ± 0.0%) | 0.122 ± 0.102 (4 ± 3%; chance 0.0 ± 0.0%) |
| held_pointing (n=5) | 3@0.06 | 10 ± 1 | 2.43 ± 0.29 | 0.006 ± 0.004 (2 ± 1%; chance 0.2 ± 0.1%) | 0.020 ± 0.011 (2 ± 1%; chance 0.0 ± 0.0%) | 0.149 ± 0.059 (4 ± 2%; chance 0.2 ± 0.0%) | 0.567 ± 0.237 (16 ± 7%; chance 0.1 ± 0.0%) |
| held_pointing (n=5) | random3@0.06 | 10 ± 1 | 2.44 ± 0.24 | 0.008 ± 0.010 (2 ± 3%; chance 0.1 ± 0.0%) | 0.018 ± 0.007 (2 ± 1%; chance 0.0 ± 0.0%) | 0.102 ± 0.035 (3 ± 1%; chance 0.1 ± 0.0%) | 0.590 ± 0.215 (16 ± 6%; chance 0.1 ± 0.0%) |
