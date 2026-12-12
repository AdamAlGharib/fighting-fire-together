# ippo-study (IPPO)

Curriculum `1@0.03:25000,2@0.05:25000,3@0.06:25000,random@0.08:25000`, settings {"rollout_steps": 256, "replay": 0.3, "eval_episodes": 20, "eval_seed": 10000, "env_config": {"size": 17, "max_steps": 100, "scout_count": 2, "extinguisher_count": 3, "communication_enabled": true, "random_spawn": true, "explore_weight": 0.02, "spot_weight": 0.5, "scout_coverage_weight": 0.01}}

### contained_fraction

| arm (mean of seeds 7, 8) | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| mask_cw0.5 | 90% | 82% | 62% | 78% |
| coord_cw0.5 | 98% | 92% | 82% | 70% |

### task_reward

| arm (mean of seeds 7, 8) | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| mask_cw0.5 | -2.1 | -8.1 | -24.3 | -20.1 |
| coord_cw0.5 | 0.1 | -3.4 | -10.3 | -19.4 |

### extinguisher_backtrack

| arm (mean of seeds 7, 8) | 1@0.03 | 2@0.05 | 3@0.06 | random@0.08 |
|---|---|---|---|---|
| mask_cw0.5 | 17% | 21% | 20% | 14% |
| coord_cw0.5 | 11% | 14% | 15% | 14% |
